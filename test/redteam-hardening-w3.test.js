// Regression tests for Wave 3F-js red-team and parity findings (CJW3-1..CJW3-19).
import { describe, it } from "node:test";
import assert from "node:assert/strict";

import { neighborGraph } from "../cpu/design/mpnn/features.js";
import { steeringEnergy, steerDenoised } from "../cpu/af3/diffusion/steering.js";
import { weightedRigidAlign } from "../cpu/af3/diffusion/rigid-align.js";
import { a3mRows, featuriseBioemu2, bioemu2JobFromAf3Json } from "../shared/bioemu2/featurise.js";
import { splitA3mByChains } from "../shared/bioemu2/inputs.js";
import { energy, exponential, linear, piecewise, potentialSpecs } from "../shared/bioemu2/potentials.js";
import { parseSimpleYaml } from "../shared/bioemu2/potentials-yaml.js";
import { schedule, groupedSoftmax, steeredSample } from "../shared/bioemu2/sampler.js";
import { bioemu2Pdb } from "../shared/bioemu2/structure.js";
import { af3BatchFromA3m } from "../shared/af3/featurise/batch.js";
import { dialectFor, featuriserDialect } from "../shared/af3/dialect.js";
import { smilesComponent } from "../shared/chem/component.js";
import { superposePdbOnto } from "../fold/output/pdb-superpose.js";
import { coordinateAtoms } from "../shared/heads/superpose-pdb.js";
import { jobFromJson } from "../fold/input/job-json.js";
import { cleanSequenceMap } from "../fold/input/sequence.js";
import { parseCifBlock, parseCifToAtomArray } from "../shared/rfd4p/pipeline/cif.js";
import { toCifString, toPdbString, parseAtomSiteCif } from "../shared/rfd4p/output.js";
import { parseCIFAtoms } from "../shared/input/mmcif-atoms.js";

describe("CJW3-1: MPNN neighborGraph grid bounds and NaN fallback", () => {
  it("handles distant coplanar atoms without OOM and never leaks sentinel EIdx on NaN coords", () => {
    const L = 12;
    const K = 4;
    const caCoplanar = new Float32Array(L * 3);
    const mask = new Float32Array(L).fill(1);
    for (let i = 0; i < L; i += 1) {
      caCoplanar[i * 3] = i === L - 1 ? 1e7 : i * 3.8;
      caCoplanar[i * 3 + 1] = i === L - 2 ? 1e7 : i % 2;
      caCoplanar[i * 3 + 2] = 0; // coplanar -> zero Z span
    }
    const g1 = neighborGraph(caCoplanar, mask, L, K);
    assert.equal(g1.EIdx.length, L * K);
    assert.ok(g1.EIdx.every((idx) => idx >= 0 && idx < L));

    const caNaN = new Float32Array(L * 3);
    for (let i = 0; i < L; i += 1) caNaN[i * 3] = i * 3.8;
    caNaN[3 * 3] = NaN;
    const g2 = neighborGraph(caNaN, mask, L, K);
    for (let i = 0; i < g2.EIdx.length; i += 1) {
      assert.ok(g2.EIdx[i] >= 0 && g2.EIdx[i] < L, `invalid EIdx ${g2.EIdx[i]}`);
    }
  });
});

describe("CJW3-2: BioEmu2 MSA wrapped FASTA and row length validation", () => {
  it("joins wrapped FASTA records and skips comments in a3mRows", () => {
    const wrapped = "#comment\n>q\nACD\nEFG\n>hit1\nACD\n-FG\n";
    assert.deepEqual(a3mRows(wrapped), ["ACDEFG", "ACD-FG"]);
    const { features } = featuriseBioemu2({
      chains: [{ id: "A", kind: "protein", sequence: "ACDEFG", unpairedMsa: wrapped }],
    });
    assert.equal(features.msa.length, 2 * 6);
  });

  it("rejects short and long MSA rows instead of padding ALA or truncating", () => {
    for (const [label, row] of [["short", "ACD"], ["long", "ACDEFGHIK"]]) {
      assert.throws(
        () => featuriseBioemu2({
          chains: [{ id: "A", kind: "protein", sequence: "ACDEFG", unpairedMsa: `>q\nACDEFG\n>bad\n${row}\n` }],
        }),
        /has aligned length/,
        `expected ${label} row to throw`,
      );
    }
  });
});

describe("CJW3-3: AF3 queryOnce deduplication with ligand and nucleic chains", () => {
  it("deduplicates query-only A3M for boltz2 and rf3 on protein+ligand and protein+DNA", async () => {
    const ligand = await smilesComponent("CCO");
    const a3m = ">q\nACDE\n";
    for (const family of ["boltz2", "rf3"]) {
      const d = featuriserDialect(dialectFor(family));
      const withLig = af3BatchFromA3m("ACDE", a3m, { chainKinds: ["protein"], ligands: [ligand], ...d }).batch;
      assert.equal(withLig.sequences, 1, `${family} protein+ligand`);

      const withDna = af3BatchFromA3m("ACDE:ACGT", a3m, { chainKinds: ["protein", "dna"], ...d }).batch;
      assert.equal(withDna.sequences, 1, `${family} protein+dna`);
    }
  });
});

describe("CJW3-4: BioEmu2 dihedral singularity handling and NaN propagation", () => {
  const table = {
    atom_pad_mask: new Uint8Array([1, 1, 1, 1]),
    atom_vdw_radius: new Float32Array([1.7, 1.7, 1.7, 1.7]),
    atom_chain_id: new Int32Array([0, 0, 0, 0]),
    chiral_atom_index: [new Int32Array([0]), new Int32Array([1]), new Int32Array([2]), new Int32Array([3])],
    chiral_atom_orientations: new Uint8Array([1]),
  };
  const params = { buffer: 0.5236 };

  it("returns finite energy and zero singular gradient on finite collinear and coincident atoms", () => {
    const cases = [
      ["collinear", new Float64Array([0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 1, 0])],
      ["coincident j==k", new Float64Array([0, 0, 0, 1, 0, 0, 1, 0, 0, 2, 1, 0])],
    ];
    for (const [label, coords] of cases) {
      const grad = new Float64Array(12);
      const e = energy("ChiralAtomPotential", 0, coords, table, params, grad, 1);
      assert.ok(Number.isFinite(e), `${label} energy finite`);
      assert.ok(Math.abs(e - 0.5236) < 1e-6, `${label} energy invokes gFn(0.0)`);
      assert.ok([...grad].every((v) => v === 0), `${label} gradient zero`);
    }
  });

  it("propagates NaN on non-finite coordinates even when central atoms coincide", () => {
    const coords = new Float64Array([NaN, 0, 0, 1, 0, 0, 1, 0, 0, 2, 1, 0]);
    const grad = new Float64Array(12);
    const e = energy("ChiralAtomPotential", 0, coords, table, params, grad, 1);
    assert.ok(Number.isNaN(e));
  });
});

describe("CJW3-5: splitA3mByChains wrapped FASTA and '.' padding", () => {
  it("joins wrapped records and skips '.' insertion padding without shifting chains", () => {
    const wrapped = ">q\nACDE\nFGHI\n>hit1\nAC..DEabc\nFGHI\n";
    const [c0, c1] = splitA3mByChains(wrapped, [4, 4]);
    assert.equal(c0, ">q\nACDE\n>hit1\nACDEabc\n");
    assert.equal(c1, ">q\nFGHI\n>hit1\nFGHI\n");
  });
});

describe("CJW3-6: fold/output/pdb-superpose.js truncated ATOM guard", () => {
  it("leaves PDB unchanged instead of poisoning every atom to NaN on truncated ATOM lines", () => {
    const mk = (i, x, y, z) =>
      `ATOM  ${String(i).padStart(5)}  CA  ALA A${String(i).padStart(4)}    ${x.toFixed(3).padStart(8)}${y.toFixed(3).padStart(8)}${z.toFixed(3).padStart(8)}  1.00  0.00           C`;
    const ref = [mk(1, 0, 0, 0), mk(2, 3, 0, 0), mk(3, 0, 4, 0)].join("\n");
    const bad = [mk(1, 0, 0, 0), "ATOM      2  CA  ALA A   2", mk(3, 0, 4, 0)].join("\n");
    const out = superposePdbOnto(bad, ref);
    assert.equal(out, bad);
    assert.ok(!out.includes("NaN"));
  });
});

describe("CJW3-7: shared/heads/superpose-pdb.js blank/truncated PDB columns", () => {
  it("skips truncated/blank coordinate lines and defaults blank occupancy to 1", () => {
    const pdb = [
      "ATOM      1  CA  ALA A   1",
      "ATOM      2  CA  ALA A   2                                  15.00           C",
      "ATOM      3  CA  ALA A   3      10.000  20.000  30.000        15.00           C",
    ].join("\n");
    const parsed = coordinateAtoms(pdb);
    assert.equal(parsed.points.length, 1);
    assert.deepEqual(parsed.points[0], [10, 20, 30]);
    assert.equal(parsed.occupancies[0], 1);
    assert.equal(parsed.bFactors[0], 15);
  });
});

describe("CJW3-8: BioEmu2 sampler schedule, groupedSoftmax, and centreAndRotate", () => {
  it("rejects non-integer and non-number numSteps in schedule", () => {
    for (const bad of [NaN, 2.5, "3", Infinity, 1, 0, -5]) {
      assert.throws(() => schedule(bad), /at least 2 integer steps/);
    }
    assert.equal(schedule(3).length, 4);
  });

  it("returns uniform weights on all--Infinity group and finite coords on all-zero mask", async () => {
    assert.deepEqual([...groupedSoftmax(new Float64Array([-Infinity, -Infinity]), 2)], [0.5, 0.5]);
    const res = await steeredSample({
      denoise: async (noisy) => noisy,
      tables: {},
      mask: new Uint8Array([0, 0]),
      particles: 1,
      numSteps: 2,
      numGdSteps: 0,
      resamplingInterval: null,
      specs: [],
      align: (x) => x,
      draws: {
        x0: () => [new Float64Array([1, 2, 3, 4, 5, 6])],
        step: () => ({ rot: [[1, 0, 0, 0, 1, 0, 0, 0, 1]], trans: [[0, 0, 0]], eps: [new Float64Array(6)] }),
        uniform: () => [0.5],
      },
    });
    assert.ok([...res[0]].every(Number.isFinite));
  });
});

describe("CJW3-9: BioEmu2 potential schedules and potentialSpecs validation", () => {
  it("avoids NaN/overflow in linear and exponential schedules and validates piecewise lengths", () => {
    assert.equal(linear(0.5, 0.5, 1, 2)(0.5), 1);
    assert.equal(exponential(1, 5, 800)(1), 5);
    assert.ok(Number.isFinite(exponential(1, 5, 800)(0.999)));
    assert.equal(exponential(1, 5, 1e-20)(0.5), 3);
    assert.equal(exponential(1, 5, 1e-320)(0.5), 3);
    assert.throws(() => piecewise([0.4], [1]), /values\.length === thresholds\.length \+ 1/);
  });

  it("throws descriptive Errors instead of TypeErrors on malformed potentialSpecs", () => {
    const badInputs = [
      { potentials: null },
      { potentials: "abc" },
      { potentials: [null] },
      { potentials: [{}] },
      { potentials: [{ _target_: "x.ChiralAtomPotential", parameters: { buffer: {} } }] },
      { potentials: [{ _target_: "x.ChiralAtomPotential", parameters: { buffer: [0.5] } }] },
      { potentials: [{ _target_: "x.ChiralAtomPotential", parameters: { buffer: { _target_: "x.toString" } } }] },
      { potentials: [{ _target_: "x.ChiralAtomPotential", parameters: { buffer: "0.5" } }] },
      { potentials: [{ _target_: "x.ChiralAtomPotential", parameters: { buffer: NaN } }] },
    ];
    for (const raw of badInputs) {
      assert.throws(
        () => potentialSpecs(raw),
        (err) => err instanceof Error && !(err instanceof TypeError),
      );
    }
  });
});

describe("CJW3-10: parseSimpleYaml flow mappings, nested flow lists, prototype keys, escaped quotes", () => {
  it("parses flow-mapping list items, nested flow lists, quoted colons/escapes, Object.prototype keys, and '' escapes", () => {
    assert.deepEqual(parseSimpleYaml("items:\n  - {a: 1, b: 2}\n"), { items: [{ a: 1, b: 2 }] });
    assert.deepEqual(parseSimpleYaml("x: [1, [2, 3]]\n"), { x: [1, [2, 3]] });
    assert.deepEqual(parseSimpleYaml('m: {"a:b": 1, "c,\\"d": "e\\"f"}\n'), { m: { "a:b": 1, 'c,"d': 'e"f' } });
    const proto = parseSimpleYaml("toString: 1\nconstructor: 2\n");
    assert.equal(proto.toString, 1);
    assert.equal(proto.constructor, 2);
    assert.deepEqual(parseSimpleYaml("a: 'it''s'\n"), { a: "it's" });
  });
});

describe("CJW3-11: bioemu2Pdb fixed-width columns, chain disambiguation, and NaN rejection", () => {
  const keys = [["AA", 9999, "CA"], ["AA", 10000, "C1234"], ["AB", 1, "CA"], ["", 1, "CA"]];
  const topo = { labels: ["ALA", "LIG", "ALA", "ALA"], molType: [0, 3, 0, 0], element: [6, 6, 6, 6] };

  it("keeps strict 78-col ATOM/HETATM alignment, distinct chain letters, and rejects NaN coords", () => {
    const coords = new Float32Array([1, 2, 3, 12345.678, -1234.567, 50, 4, 5, 6, 7, 8, 9]);
    const pdb = bioemu2Pdb(keys, topo, coords, { links: [[["AA", 10000, "C1234"], ["AB", 1, "CA"]]] });
    const atomLines = pdb.split("\n").filter((l) => l.startsWith("ATOM  ") || l.startsWith("HETATM"));
    assert.equal(atomLines.length, 4);
    for (const line of atomLines) assert.equal(line.length, 78, `bad length: |${line}|`);
    assert.notEqual(atomLines[0][21], atomLines[2][21]); // AA vs AB disambiguated
    assert.equal(atomLines[3][21], " "); // empty chain padded
    assert.ok(pdb.startsWith("LINK        C123 LIG A10000                CA  ALA B   1 "));

    const nanCoords = new Float32Array([1, 2, 3, 0, 0, NaN, 4, 5, 6, 7, 8, 9]);
    assert.throws(() => bioemu2Pdb(keys, topo, nanCoords), RangeError);
  });
});

describe("CJW3-12: jobFromJson validation for id, modelSeeds, ccdCodes, and modelResidueNumbering", () => {
  it("refuses empty id arrays, coerced modelSeeds, non-string ccdCodes, and invalid numbering", () => {
    const badJobs = [
      { sequences: [{ protein: { id: [], sequence: "ACDE" } }] },
      { modelSeeds: [""], sequences: [{ protein: { id: "A", sequence: "ACDE" } }] },
      { modelSeeds: [null], sequences: [{ protein: { id: "A", sequence: "ACDE" } }] },
      { modelSeeds: [false], sequences: [{ protein: { id: "A", sequence: "ACDE" } }] },
      { modelSeeds: [1.9], sequences: [{ protein: { id: "A", sequence: "ACDE" } }] },
      { sequences: [{ protein: { id: "A", sequence: "ACDE" } }, { ligand: { id: "B", ccdCodes: [null] } }] },
      { sequences: [{ protein: { id: "A", sequence: "ACDE" } }, { ligand: { id: "B", ccdCodes: [123] } }] },
      { sequences: [{ protein: { id: "A", sequence: "ACDE" } }, { ligand: { id: "B", ccdCodes: [""] } }] },
      { modelResidueNumbering: { A: ["1", "2", "3", "4"] }, sequences: [{ protein: { id: "A", sequence: "ACDE" } }] },
      { modelResidueNumbering: { A: [1, 2] }, sequences: [{ protein: { id: "A", sequence: "ACDE" } }] },
      { modelResidueNumbering: { A: [0, 1, 2, 3] }, sequences: [{ protein: { id: "A", sequence: "ACDE" } }] },
    ];
    for (const job of badJobs) {
      assert.throws(() => jobFromJson(JSON.stringify(job)), /./);
    }
  });
});

describe("CJW3-13: cleanSequenceMap CRLF offset accuracy", () => {
  it("maps every cleaned residue back to its exact index across CRLF lines", () => {
    const text = ">seq\r\nACDE\r\nFGHI\r\n";
    const { cleaned, offsets } = cleanSequenceMap(text);
    assert.equal(cleaned, "ACDEFGHI");
    for (let i = 0; i < cleaned.length; i += 1) {
      assert.equal(text[offsets[i]], cleaned[i], `mismatch at ${i}`);
    }
  });
});

describe("CJW3-14: AF3 steering empty binder and non-positive beta", () => {
  it("returns zero energy on empty binder/pocket and throws RangeError on non-positive beta", () => {
    const pos = new Float32Array([0, 0, 0, 10, 0, 0]);
    const mask = new Uint8Array([1, 1]);
    assert.deepEqual(steeringEnergy(pos, mask, 1, { binder: [], pocket: [1] }), {
      energy: 0,
      push: [0, 0, 0],
      largest: 0,
    });
    for (const beta of [0, -1, NaN, Infinity]) {
      assert.throws(() => steeringEnergy(pos, mask, 1, { binder: [0], pocket: [1], beta }), RangeError);
      assert.throws(() => steerDenoised(pos, mask, 1, { binder: [0], pocket: [1], beta, weight: 1 }, 0), RangeError);
    }
  });
});

describe("CJW3-15: weightedRigidAlign overflow prevention on large coordinates", () => {
  it("aligns large Float64 coordinates and large weights without centre / H / H^T H overflow", () => {
    const x64 = new Float64Array([0, 0, 0, 1e160, 0, 0, 0, 1e160, 0]);
    const t64 = new Float64Array([0, 0, 0, 0, 1e160, 0, -1e160, 0, 0]);
    const a64 = weightedRigidAlign(x64, t64, new Float64Array([1, 1, 1]), 3);
    assert.ok(a64.every(Number.isFinite));
    for (let i = 0; i < 9; i += 1) {
      assert.ok(Math.abs(a64[i] - t64[i]) <= 1e-12 * 1e160);
    }

    const xBig = new Float64Array([0, 0, 0, 1e200, 0, 0, 0, 1e200, 0]);
    const tBig = new Float64Array([0, 0, 0, 0, 1e200, 0, -1e200, 0, 0]);
    const aBig = weightedRigidAlign(xBig, tBig, new Float64Array([1e200, 1e200, 1e200]), 3);
    assert.ok(aBig.every(Number.isFinite));
    for (let i = 0; i < 9; i += 1) {
      assert.ok(Math.abs(aBig[i] - tBig[i]) <= 1e-12 * 1e200);
    }
  });
});

describe("CJW3-16: rfd4p CIF tokenizer, multi-block stop, and _struct_conn '?' symmetry", () => {
  it("keeps mid-token '#' intact and stops at lowercase or uppercase second data_ blocks after loops", () => {
    const block = parseCifBlock("data_a\n_chem.name foo#bar\n_cell.length_a 10.0\ndata_b\n_cell.length_a 20.0\n");
    assert.deepEqual(block.chem.name, ["foo#bar"]);
    assert.deepEqual(block.cell.length_a, ["10.0"]);

    const upper = parseCifBlock("DATA_FIRST\nLOOP_\n_item.k\n_item.v\na 1\nDATA_SECOND\n_item.k\nb\n");
    assert.deepEqual(upper.item.k, ["a"]);
    assert.deepEqual(upper.item.v, ["1"]);
  });

  it("extracts covalent _struct_conn bonds with '?' symmetry and '.' seq_id", () => {
    const cif = [
      "data_conn",
      "loop_",
      "_atom_site.group_PDB",
      "_atom_site.id",
      "_atom_site.type_symbol",
      "_atom_site.label_atom_id",
      "_atom_site.label_alt_id",
      "_atom_site.label_comp_id",
      "_atom_site.label_asym_id",
      "_atom_site.label_entity_id",
      "_atom_site.label_seq_id",
      "_atom_site.pdbx_PDB_ins_code",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "_atom_site.occupancy",
      "_atom_site.B_iso_or_equiv",
      "_atom_site.auth_seq_id",
      "_atom_site.auth_comp_id",
      "_atom_site.auth_asym_id",
      "_atom_site.auth_atom_id",
      "_atom_site.pdbx_PDB_model_num",
      "HETATM 1 C C1 . LIG B 2 . ? 0.0 0.0 0.0 1.0 10.0 1 LIG B C1 1",
      "HETATM 2 C C2 . LIG C 3 . ? 1.5 0.0 0.0 1.0 10.0 1 LIG C C2 1",
      "loop_",
      "_struct_conn.conn_type_id",
      "_struct_conn.ptnr1_label_asym_id",
      "_struct_conn.ptnr1_label_comp_id",
      "_struct_conn.ptnr1_label_seq_id",
      "_struct_conn.ptnr1_label_atom_id",
      "_struct_conn.ptnr1_symmetry",
      "_struct_conn.ptnr2_label_asym_id",
      "_struct_conn.ptnr2_label_comp_id",
      "_struct_conn.ptnr2_label_seq_id",
      "_struct_conn.ptnr2_label_atom_id",
      "_struct_conn.ptnr2_symmetry",
      "covale B LIG . C1 ? C LIG . C2 ?",
    ].join("\n");
    const aa = parseCifToAtomArray(cif);
    assert.ok(aa.bonds.some(([a, b]) => (a === 0 && b === 1) || (a === 1 && b === 0)));
  });
});

describe("CJW3-17: rfd4p output.js PDB/CIF formatting and multi-model parsing", () => {
  it("preserves negative resId sign, rejects NaN PDB coords, emits '?' in CIF, and isolates first model", () => {
    const pdb = toPdbString([
      { atomName: "CA", resName: "ALA", chainId: "A", resId: -1000, x: 10000.5, y: -1000.5, z: 1.5, element: "C" },
    ]);
    const atomLine = pdb.split("\n").find((l) => l.startsWith("ATOM  "));
    assert.equal(atomLine.slice(22, 26), "-999");
    assert.equal(atomLine.slice(30, 38), "9999.999");
    assert.equal(atomLine.slice(38, 46), "-999.999");
    assert.throws(
      () => toPdbString([{ atomName: "CA", resName: "ALA", chainId: "A", resId: 1, x: NaN, y: 0, z: 0, element: "C" }]),
      RangeError,
    );

    const cif = toCifString([
      { atomName: "CA", resName: "ALA", chainId: "A", resId: 1, x: NaN, y: Infinity, z: -Infinity, bFactor: NaN, element: "C" },
    ]);
    const cifLine = cif.split("\n").find((l) => l.startsWith("ATOM "));
    assert.ok(!/\b(nan|NaN|Infinity)\b/.test(cifLine), `invalid CIF numeric tokens: ${cifLine}`);

    const multi = [
      "data_m",
      "loop_",
      "_atom_site.group_PDB",
      "_atom_site.id",
      "_atom_site.type_symbol",
      "_atom_site.label_atom_id",
      "_atom_site.label_comp_id",
      "_atom_site.label_asym_id",
      "_atom_site.label_seq_id",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "_atom_site.pdbx_PDB_model_num",
      "ATOM 1 C CA ALA A 1 1 2 3 1",
      "ATOM 2 C CA ALA A 1 4 5 6 2",
    ].join("\n");
    assert.equal(parseAtomSiteCif(multi).length, 1);
    assert.equal(parseAtomSiteCif(multi, { modelNum: 2 })[0].x, 4);
  });
});

describe("CJW3-18: parseCIFAtoms skips non-finite coords, returns NaN for '?' resSeq, reads semicolon fields", () => {
  it("handles missing coords, missing seq_id, inline '#' comments, and trailing fields after closing ';'", () => {
    const cif = [
      "data_t",
      "loop_",
      "_atom_site.group_PDB",
      "_atom_site.auth_atom_id",
      "_atom_site.auth_comp_id",
      "_atom_site.auth_asym_id",
      "_atom_site.auth_seq_id",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "ATOM CA ALA A 1 . ? 3.0",
      "ATOM CB ALA A ? 1.0 2.0 3.0 # inline comment must not shift next row",
      "ATOM",
      ";N",
      "; ALA A 2 4.0 5.0 6.0 # trailing fields and comment after semicolon",
      "ATOM C#1 ALA A 3 7.0 8.0 9.0",
    ].join("\n");
    const atoms = parseCIFAtoms(cif);
    assert.equal(atoms.length, 3);
    assert.equal(atoms[0].name, "CB");
    assert.ok(Number.isNaN(atoms[0].resSeq));
    assert.equal(atoms[1].name, "N");
    assert.equal(atoms[1].resSeq, 2);
    assert.equal(atoms[2].name, "C#1");
    assert.equal(atoms[2].resSeq, 3);
  });
});

describe("CJW3-19: bioemu2JobFromAf3Json rejects fractional ptmPosition / basePosition", () => {
  it("throws on non-integer modification positions instead of truncating", () => {
    assert.throws(
      () => bioemu2JobFromAf3Json({
        sequences: [{
          protein: {
            id: "A",
            sequence: "ACDEF",
            modifications: [{ ptmType: "SEP", ptmPosition: 1.9 }],
          },
        }],
      }),
      /integer/,
    );
    assert.throws(
      () => bioemu2JobFromAf3Json({
        sequences: [{
          rna: {
            id: "B",
            sequence: "ACGU",
            modifications: [{ modificationType: "PSU", basePosition: 2.5 }],
          },
        }],
      }),
      /integer/,
    );
  });
});
