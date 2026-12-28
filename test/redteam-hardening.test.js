// Regression tests for parser, archive, featuriser, shader-rewrite, and numerical hardening (CJ-1..CJ-14).
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";
import { gzipSync } from "node:zlib";
import { gunzip, inflateRaw } from "../shared/input/inflate.js";
import { readZip, writeZip } from "../fold/output/zip.js";
import { parseSafetensors } from "../shared/rfd4p/safetensors.js";
import { parseCIFAtoms, parseCIFPolySeq } from "../shared/input/mmcif-atoms.js";
import { residuesFromCif } from "../fold/input/template-source.js";
import { parseSmiles } from "../shared/chem/smiles.js";
import { rdkitViewOfGraph } from "../shared/chem/rdkit-view.js";
import { parseOperationExpression } from "../shared/rfd4p/pipeline/prepare.js";
import { genericLengthSource, lengthPlan, lengthSkeleton } from "../webgpu/runtime/pipeline-cache.js";
import { withSmallWorkgroupArrays, withUnrolledLoops } from "../webgpu/runtime/wgsl-compat.js";
import { createSwaAttendShader, createSwaPrepareShader } from "../webgpu/esmfold2/atom-transformer.js";
import { createPrepareShader } from "../webgpu/esmc/block.js";
import { createTokenAttentionShader } from "../webgpu/esmfold2/diffusion.js";
import { mergeJobAlignments } from "../shared/input/chains.js";
import { af3BatchFromA3m } from "../shared/af3/featurise/batch.js";
import { jobFromJson } from "../fold/input/job-json.js";
import { layerNorm } from "../cpu/af3/trunk/pairformer.js";

function packBits(bitString) {
  const bytes = new Uint8Array(Math.ceil(bitString.length / 8));
  for (let i = 0; i < bitString.length; i += 1) {
    if (bitString[i] === "1") bytes[i >> 3] |= 1 << (i & 7);
  }
  return bytes;
}

function makeSafetensors(headerObj, payloadBytes) {
  const headerBytes = new TextEncoder().encode(JSON.stringify(headerObj));
  const out = new Uint8Array(8 + headerBytes.length + payloadBytes.length);
  new DataView(out.buffer).setBigUint64(0, BigInt(headerBytes.length), true);
  out.set(headerBytes, 8);
  out.set(payloadBytes, 8 + headerBytes.length);
  return out.buffer;
}

describe("CJ-1: inflate and gunzip validation", () => {
  it("rejects non-gzip bytes, unterminated header strings, and corrupt trailers", () => {
    assert.throws(() => gunzip(new TextEncoder().encode("<html>not gzip</html>")), /gzip/);
    // FNAME (flag 8) and FCOMMENT (flag 16) without NUL terminator must throw instead of hanging.
    for (const flag of [8, 16]) {
      const bad = new Uint8Array([0x1f, 0x8b, 8, flag, 0, 0, 0, 0, 0, 0, 0x41, 0x42]);
      assert.throws(() => gunzip(bad), /gzip/);
    }
    const valid = new Uint8Array(gzipSync(Buffer.from("hello world")));
    const badCrc = valid.slice();
    badCrc[badCrc.length - 8] ^= 0xff;
    assert.throws(() => gunzip(badCrc), /CRC32/);
    const badSize = valid.slice();
    badSize[badSize.length - 4] ^= 0x01;
    assert.throws(() => gunzip(badSize), /size/);
  });

  it("rejects corrupt stored NLEN, invalid length/distance symbols, empty repeat, and oversubscribed codes", () => {
    // Stored block with NLEN=0x0000 instead of ~3 (0xFFFC)
    const badStored = new Uint8Array([0x01, 0x03, 0x00, 0x00, 0x00, 0x41, 0x42, 0x43]);
    assert.throws(() => inflateRaw(badStored), /stored/);

    // Fixed block emitting reserved length symbol 286 (7-bit code 11000110 -> 0xC6, reversed 01100011? RFC 1951: 286 is 8-bit 11000110)
    // Fixed Huffman: symbols 280..287 are 8-bit codes 11000000..11000111 MSB-first => 286 = 11000110
    const badSym286 = packBits("1" + "10" + "11000110" + "0000000");
    assert.throws(() => inflateRaw(badSym286), /length symbol/);

    // Dynamic block with hdist=31 (encoded as 30 -> LSB-first "01111")
    const badHdist = packBits("1" + "01" + "00000" + "01111" + "0000" + "000".repeat(4));
    assert.throws(() => inflateRaw(badHdist), /Huffman table size/);

    // Dynamic block starting code-length stream with repeat-previous symbol 16 (codeLengths[16] = 1 -> LSB-first "100")
    const repeatEmpty = packBits(
      "1" + "01"
      + "00000" + "00000" + "0000"
      + "100" + "000" + "000" + "000"
      + "0" + "00"
    );
    assert.throws(() => inflateRaw(repeatEmpty), /repeat/);
  });
});

describe("CJ-2: zip archive hardening", () => {
  it("rejects truncated central directories and corrupted stored payloads", async () => {
    // EOCD pointing to OOB central directory offset
    const oob = new Uint8Array(22);
    const dv = new DataView(oob.buffer);
    dv.setUint32(0, 0x06054b50, true);
    dv.setUint16(10, 1, true);
    dv.setUint32(12, 46, true);
    dv.setUint32(16, 99999, true);
    await assert.rejects(() => readZip(oob), /not a zip archive|damaged/);

    // Corrupt a byte inside a stored ZIP member and verify CRC check rejects it
    const archive = await writeZip([["a.txt", "hello world"]], { compress: false });
    const corrupted = archive.slice();
    const textAt = new TextDecoder().decode(corrupted).indexOf("hello world");
    assert.ok(textAt > 0);
    corrupted[textAt] ^= 0xff;
    await assert.rejects(() => readZip(corrupted), /checksum/);
  });

  it("reads a valid archive whose comment contains a spoofed EOCD signature", async () => {
    const archive = await writeZip([["a.txt", "payload"]], { compress: false });
    const fake = new Uint8Array(22);
    new DataView(fake.buffer).setUint32(0, 0x06054b50, true);
    const withComment = new Uint8Array(archive.length + fake.length);
    withComment.set(archive, 0);
    withComment.set(fake, archive.length);
    new DataView(withComment.buffer).setUint16(archive.length - 2, fake.length, true);
    const files = await readZip(withComment);
    assert.equal(files.get("a.txt"), "payload");
  });
});

describe("CJ-3: safetensors bounds validation", () => {
  const cases = [
    ["short buffer", new ArrayBuffer(4)],
    ["huge header length", (() => {
      const b = new ArrayBuffer(16);
      new DataView(b).setBigUint64(0, 1000n, true);
      return b;
    })()],
    ["negative data_offsets", makeSafetensors({ x: { dtype: "U8", shape: [8], data_offsets: [-8, 0] } }, new Uint8Array(8))],
    ["reversed data_offsets", makeSafetensors({ x: { dtype: "U8", shape: [0], data_offsets: [8, 4] } }, new Uint8Array(8))],
    ["out-of-bounds unaligned offsets", makeSafetensors({ x: { dtype: "F32", shape: [10], data_offsets: [1, 41] } }, new Uint8Array(8))],
    ["shape/byte mismatch", makeSafetensors({ x: { dtype: "F32", shape: [10], data_offsets: [0, 8] } }, new Uint8Array(8))],
  ];
  for (const [label, buf] of cases) {
    it(`rejects ${label}`, () => {
      assert.throws(() => parseSafetensors(buf), /safetensors/);
    });
  }
});

describe("CJ-4: mmCIF case-insensitivity, auth->label fallback, and finite coords", () => {
  it("falls back from ?/. in auth_* to label_* and accepts uppercase _ATOM_SITE/_ENTITY_POLY_SEQ", () => {
    const cif = `data_t
loop_
_ENTITY_POLY_SEQ.entity_id
_ENTITY_POLY_SEQ.num
_ENTITY_POLY_SEQ.mon_id
1 1 ALA
1 2 GLY
loop_
_ATOM_SITE.group_PDB
_ATOM_SITE.label_atom_id
_ATOM_SITE.auth_atom_id
_ATOM_SITE.label_comp_id
_ATOM_SITE.auth_comp_id
_ATOM_SITE.label_asym_id
_ATOM_SITE.auth_asym_id
_ATOM_SITE.label_seq_id
_ATOM_SITE.auth_seq_id
_ATOM_SITE.Cartn_x
_ATOM_SITE.Cartn_y
_ATOM_SITE.Cartn_z
_ATOM_SITE.occupancy
_ATOM_SITE.type_symbol
ATOM N ? ALA . A ? 1 ? 1.0 2.0 3.0 1.0 N
ATOM CA ? ALA . A ? 1 ? 1.5 ? 3.5 1.0 C
ATOM CA ? GLY . A ? 2 ? 4.0 5.0 6.0 1.0 C
`;
    const poly = parseCIFPolySeq(cif);
    assert.deepEqual(poly.get("1"), [[1, "ALA"], [2, "GLY"]]);
    const atoms = parseCIFAtoms(cif);
    assert.equal(atoms.length, 3);
    assert.equal(atoms[0].name, "N");
    assert.equal(atoms[0].resName, "ALA");
    assert.equal(atoms[0].chain, "A");
    assert.equal(atoms[0].resSeq, 1);

    const { residues } = residuesFromCif(cif, "A");
    const firstAtoms = [...residues[0].atoms.values()];
    assert.equal(firstAtoms.length, 1);
    assert.deepEqual(firstAtoms[0], [1, 2, 3]);
  });
});

describe("CJ-5: SMILES and RDKit-view hydrogen bounds", () => {
  it("rejects excessive hydrogen counts while keeping valid atoms", () => {
    assert.throws(() => parseSmiles("[CH999999]"), /hydrogen count/);
    assert.throws(() => parseSmiles("[CH10]"), /hydrogen count/);
    assert.equal(parseSmiles("[CH4]").atoms[0].element, 6);
    const graph = parseSmiles("[CH4]");
    graph.atoms[0].hydrogens = 100000;
    assert.throws(() => rdkitViewOfGraph(graph), /invalid hydrogen count/);
  });
});

describe("CJ-6: assembly operation expression expansion cap", () => {
  it("rejects huge ranges and Cartesian blowups while expanding valid expressions", () => {
    assert.throws(() => parseOperationExpression("(1-100000000)"), /exceeds|invalid/);
    assert.throws(() => parseOperationExpression("(1-100)(1-100)(1-100)(1-100)"), /expands past/);
    assert.throws(() => parseOperationExpression("(5-2)"), /invalid/);
    assert.deepEqual(parseOperationExpression("(1,2)(3-4)"), [["3", "1"], ["3", "2"], ["4", "1"], ["4", "2"]]);
  });
});

describe("CJ-7: pipeline-cache comment handling and field shadowing", () => {
  it("strips trailing // comments on const lines before hoisting", () => {
    const wgsl = `const TOKENS: u32 = 64u; // sequence length
const DOUBLE: u32 = TOKENS * 2u; // derived
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1)
fn main() { out[0] = DOUBLE; }`;
    const plan = lengthPlan(wgsl);
    assert.deepEqual(plan.generic, ["TOKENS"]);
    const skel = lengthSkeleton(wgsl, plan);
    assert.equal(skel.values.get("TOKENS"), "64");
    const gen = genericLengthSource(wgsl, plan);
    assert.ok(!gen.includes("// derived"));
    assert.ok(!gen.includes("// sequence length"));
    assert.ok(gen.includes("localfold_lengths[0].x"));
  });

  it("refuses to hoist constants shadowed by struct fields, member access, or local bindings", () => {
    const wgsl = `const N: u32 = 64u;
struct P { N: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1)
fn main() { out[0] = p.N + N; }`;
    assert.deepEqual(lengthPlan(wgsl).generic, []);
  });
});

describe("CJ-8 & CJ-9: wgsl-compat compound assignment and loop unroll safety", () => {
  it("handles bitwise/shift/modulo compound assignments and bails on ++/-- in small workgroup arrays", () => {
    const withBitwise = `var<workgroup> flags: array<u32, 4096>;
fn f(i: u32) {
  flags[i] |= 1u;
  flags[i] &= 3u;
  flags[i] ^= 2u;
  flags[i] <<= 1u;
  flags[i] >>= 1u;
  flags[i] %= 5u;
}`;
    const out = withSmallWorkgroupArrays(withBitwise);
    assert.ok(!/flags_get\([^)]*\)\s*[|&^%<>]+=/.test(out));
    assert.ok(out.includes("flags_set(u32(i), flags_get(u32(i)) | (1u))"));

    const withInc = `var<workgroup> counts: array<u32, 4096>;
fn f(i: u32) { counts[i]++; }`;
    assert.equal(withSmallWorkgroupArrays(withInc), withInc);
  });

  it("does not unroll loops that mutate the induction variable via shift, bitwise, div, or mod", () => {
    for (const op of ["<<=", ">>=", "/=", "%=", "&=", "|=", "^="]) {
      const src = `fn f() { for (var i = 1u; i < 8u; i += 1u) { i ${op} 1u; } }`;
      assert.equal(withUnrolledLoops(src), src, `expected bail-out for ${op}`);
    }
  });
});

describe("CJ-10 & CJ-11: ESMFold2 / ESMC shader reduction and dimension guards", () => {
  it("folds non-power-of-2 tail elements in createSwaPrepareShader", () => {
    const s12 = createSwaPrepareShader({ atoms: 16, channels: 24, heads: 2 });
    assert.ok(s12.includes("if (d + 8u < 12u) { squaresQ[d] += squaresQ[d + 8u]; squaresK[d] += squaresK[d + 8u]; }"));
    const s6 = createSwaPrepareShader({ atoms: 16, channels: 12, heads: 2 });
    assert.ok(s6.includes("if (d + 4u < 6u) { squaresQ[d] += squaresQ[d + 4u]; squaresK[d] += squaresK[d + 4u]; }"));
    const s16 = createSwaPrepareShader({ atoms: 16, channels: 32, heads: 2 });
    assert.ok(!s16.includes("d + 16u < 16u"));
    assert.ok(s16.includes("if (d < 8u)"));
  });

  it("throws RangeError on invalid channel/head dimensions", () => {
    assert.throws(() => createSwaPrepareShader({ atoms: 16, channels: 7, heads: 2 }), RangeError);
    assert.throws(() => createSwaPrepareShader({ atoms: 16, channels: 6, heads: 2 }), RangeError);
    assert.throws(() => createSwaAttendShader({ atoms: 16, channels: 7, heads: 2, window: 8 }), RangeError);
    assert.throws(() => createPrepareShader({ rows: 8, model: 6, heads: 2 }, 1e-5, 10000), RangeError);
    assert.throws(() => createPrepareShader({ rows: 8, model: 7, heads: 2 }, 1e-5, 10000), RangeError);
    assert.throws(() => createTokenAttentionShader({ tokens: 8, channels: 7, heads: 2 }), RangeError);
  });
});

describe("CJ-12: A3M query sequence parity check", () => {
  it("refuses mismatched MSA queries in mergeJobAlignments and af3BatchFromA3m", () => {
    assert.throws(
      () => mergeJobAlignments({ unpaired: [">q\nAAAAAA\n>h1\nACDEFG\n"], paired: [null] }, ["ACDEFG"], ["protein"]),
      /MSA query is not its sequence/,
    );
    assert.throws(
      () => af3BatchFromA3m("ACDEFG", ">q\nAAAAAA\n>h1\nACDEFG\n"),
      /MSA query is not its sequence/,
    );
    assert.throws(
      () => mergeJobAlignments({ unpaired: [">q\nACD\n"], paired: [null] }, ["ACDEFG"], ["protein"]),
      /wrong aligned length/,
    );
    // Insertions and AF3 ambiguity equivalences (B=D, Z=E, U=C, O/J=X) remain valid.
    const ok = mergeJobAlignments({ unpaired: [">q\naaaDECXbbb\n"], paired: [null] }, ["BZUO"], ["protein"]);
    assert.equal(ok.msaColumnKinds.length, 4);
  });
});

describe("CJ-13: jobFromJson malformed input guards", () => {
  const base = (protein) => ({ name: "t", modelSeeds: [1], dialect: "alphafold3", version: 2, sequences: [{ protein }] });
  const cases = [
    ["null modification", base({ id: "A", sequence: "ACDE", modifications: [null] }), /modification/],
    ["non-array modifications", base({ id: "A", sequence: "ACDE", modifications: "MSE" }), /modifications/],
    ["null template", base({ id: "A", sequence: "ACDE", templates: [null] }), /template/],
    ["huge count", { name: "t", modelSeeds: [1], sequences: [{ proteinChain: { sequence: "ACDE", count: 1e9 } }] }, /count/],
  ];
  for (const [label, spec, pattern] of cases) {
    it(`refuses ${label} with an Error (not TypeError/RangeError)`, () => {
      assert.throws(
        () => jobFromJson(JSON.stringify(spec)),
        (err) => err instanceof Error && !(err instanceof TypeError) && !(err instanceof RangeError) && pattern.test(err.message),
      );
    });
  }
});

describe("CJ-14: fast-variance LayerNorm cancellation clamp", () => {
  it("produces finite CPU layerNorm output on large constant float32 inputs", () => {
    const channels = 128;
    const input = new Float32Array(channels).fill(314159270);
    const scale = new Float32Array(channels).fill(1);
    const offset = new Float32Array(channels).fill(0);
    const out = layerNorm(input, 1, channels, scale, offset);
    assert.ok(out.every((v) => Number.isFinite(v)));
  });

  it("clamps every fast-variance subtraction across cpu/, webgl/, and webgpu/", () => {
    const unclamped = [];
    const walk = (dir) => {
      for (const name of readdirSync(dir)) {
        const path = join(dir, name);
        if (statSync(path).isDirectory()) walk(path);
        else if (name.endsWith(".js")) {
          const lines = readFileSync(path, "utf8").split("\n");
          lines.forEach((line, idx) => {
            if (/-\s*mean\s*\*\s*mean/.test(line) && !/(Math\.max|max)\s*\(/.test(line)) {
              unclamped.push(`${path}:${idx + 1}: ${line.trim()}`);
            }
          });
        }
      }
    };
    for (const root of ["../cpu", "../webgl", "../webgpu"]) {
      walk(new URL(root, import.meta.url).pathname);
    }
    assert.deepEqual(unclamped, []);
  });
});
