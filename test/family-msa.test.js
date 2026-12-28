// Boltz-2's and RoseTTAFold3's own MSA construction and its per-cell species-pairing flag (shared/af3/featurise/
// family-msa.js), on a two-chain toy. The whole construction is held to colabfold-cuda's boltz_pool.h / rf3_pool.h
// on CASP17 9oeg (every msa, deletion, paired, profile and deletion-mean value identical); this pins the rules that
// decide the flag.
import test from "node:test";
import assert from "node:assert/strict";
import { applyBoltzMsa, applyProtenixMsa, applyRf3Msa, boltzChainMsa, splitMerged } from "../shared/af3/featurise/family-msa.js";
import { mergeJobAlignments } from "../shared/input/chains.js";
import { dialectFor, featuriserDialect } from "../shared/af3/dialect.js";
import { af3BatchFromA3m } from "../shared/af3/featurise/batch.js";

const toyBatch = (lengths) => {
  const T = lengths.reduce((a, b) => a + b, 0), asymId = [], residueIndex = [];
  lengths.forEach((n, c) => { for (let r = 0; r < n; r += 1) { asymId.push(c + 1); residueIndex.push(r + 1); } });
  return { tokens: T, asymId: Int32Array.from(asymId), residueIndex: Int32Array.from(residueIndex),
           seqMask: new Float32Array(T).fill(1), isLigand: new Int32Array(T), aatype: new Int32Array(T),
           msa: new Int8Array(T), profile: new Float32Array(T * 31), deletionMean: new Float32Array(T) };
};

test("Boltz-2: a paired row is flagged on the chains that share its key, and only those", () => {
  // chain 1 has hits at paired rows 1 and 2; chain 2 only at row 1 (row 2 is its no-hit gap row)
  const m1 = boltzChainMsa(">q\nAC\n>p1\nAD\n>p2\nGC\n", ">q\nAC\n>u1\nCC\n");
  const m2 = boltzChainMsa(">q\nKL\n>p1\nKM\n>p2\n--\n", ">q\nKL\n");
  assert.deepEqual(m1.map((s) => s.key), [0, 1, 2, -1]);
  assert.deepEqual(m2.map((s) => s.key), [0, 1]);
  const b = toyBatch([2, 2]);
  assert.equal(applyBoltzMsa(b, [m1, m2]), true);
  const row = (r) => Array.from(b.msaPaired.subarray(r * 4, r * 4 + 4));
  assert.deepEqual(row(0), [1, 1, 1, 1]);       // the query, every chain
  // key 0 is the query's own paired row, which both chains carry: Boltz-2 lays it down again, paired
  assert.deepEqual(row(1), [1, 1, 1, 1]);
  assert.deepEqual(Array.from(b.msa.subarray(4, 8)), [0, 4, 11, 10]);   // AC | KL
  assert.deepEqual(row(2), [1, 1, 1, 1]);       // key 1: both chains
  assert.deepEqual(Array.from(b.msa.subarray(8, 12)), [0, 3, 11, 12]);  // p1: AD | KM
  // ...and Boltz-2's never-matching `visited`: the same p1 rows come round again, unpaired
  assert.deepEqual(Array.from(b.msa.subarray(12, 16)), [0, 3, 11, 12]);
  // key 2 is chain 1's alone (chain 2's p2 is all gaps, so not in its CSV): not a pairing, so unpaired
  for (let r = 3; r < b.sequences; r += 1) assert.deepEqual(row(r), [0, 0, 0, 0]);
  assert.ok(b.deletionMatrix.every((d) => d === 0), "Boltz-2 keeps no deletion");
});

test("IntelliFold-2 keeps deletions and carries no flag", () => {
  const m = boltzChainMsa(">q\nAC\n", ">q\nAC\n>u\nAggC\n", 16384);
  const b = toyBatch([2]);
  applyBoltzMsa(b, [m], true);
  assert.equal(b.msaPaired, undefined);
  assert.equal(b.deletionMatrix[1 * 2 + 1], 2);
});

test("RoseTTAFold3: ColabFold's paired rows pair row for row, and a header's TaxID pairs nothing", () => {
  // paired row 1 of each chain is one organism (ColabFold's pairing) though their headers name different TaxIDs;
  // the unpaired rows share TaxID 7 and must stay unpaired
  const pa = ">q\nAC\n>p1 TaxID=5\nAD\n", pb = ">q\nKL\n>p1 TaxID=6\nKM\n";
  const ua = ">q\nAC\n>x TaxID=7\nGC\n", ub = ">q\nKL\n>z TaxID=7\nKK\n";
  const batch = toyBatch([2, 2]);
  assert.equal(applyRf3Msa(batch, ["AC", "KL"], ["protein", "protein"], [pa, pb], [ua, ub]), true);
  const T = 4, rows = batch.sequences, flags = [], cells = [];
  for (let r = 1; r < rows; r += 1) {
    flags.push(Array.from(batch.msaPaired.subarray(r * T, r * T + T)).join(""));
    cells.push(Array.from(batch.msa.subarray(r * T, r * T + T)).join(","));
  }
  assert.deepEqual(Array.from(batch.msaPaired.subarray(0, T)), [1, 1, 1, 1]);
  assert.equal(flags.filter((f) => f === "1111").length, 1);
  assert.equal(cells[flags.indexOf("1111")], "0,3,11,12");             // AD | KM, side by side
  assert.ok(!cells.some((c, r) => flags[r] === "1111" && c.startsWith("7,")), "GC is not paired on its TaxID");
});

test("Protenix-2 (and Mol-1, OpenDDE): ColabFold's paired rows row for row, not re-paired by species", () => {
  // row 1 of each chain is one organism by ColabFold's pairing, though their UniRef taxa differ (9606 / 10090); species
  // pairing would put chain 1's row 1 beside chain 2's row 2 (both 9606). (Protenix reads no chain of 4 residues or fewer.)
  const pa = ">101\nACDEF\n>UniRef100_A_9606/\nADDEF\n>UniRef100_B_10090/\nGCDEF\n";
  const pb = ">102\nKLMNP\n>UniRef100_C_10090/\nKMMNP\n>UniRef100_D_9606/\nKKMNP\n";
  const batch = () => {
    const b = toyBatch([5, 5]);
    b.residueOfToken = Int32Array.from({ length: 10 }, (_, t) => t);
    b.msa = new Int8Array(10);
    return b;
  };
  const b = batch();
  assert.equal(applyProtenixMsa(b, [{ sequence: "ACDEF", kind: "protein", paired: pa, unpaired: ">101\nACDEF\n" },
                                    { sequence: "KLMNP", kind: "protein", paired: pb, unpaired: ">102\nKLMNP\n" }]), true);
  const row = (r) => Array.from(b.msa.subarray(r * 10, r * 10 + 10)).join(",");
  assert.equal(row(1), "0,3,3,6,13,11,12,12,2,14");    // ADDEF | KMMNP
  assert.equal(row(2), "7,4,3,6,13,11,11,12,2,14");    // GCDEF | KKMNP
  assert.throws(() => applyProtenixMsa(batch(), [
    { sequence: "ACDEF", kind: "protein", paired: pa, unpaired: "" },
    { sequence: "KLMNP", kind: "protein", paired: ">102\nKLMNP\n>UniRef100_C_10090/\nKMMNP\n", unpaired: "" }]),
  /row-aligned/);
});

test("Protenix-2: an RNA chain's alignment is pooled when it is the only one (colabfold-cpp #131)", () => {
  const b = toyBatch([5, 5]);
  b.residueOfToken = Int32Array.from({ length: 10 }, (_, t) => t);
  b.msa = new Int8Array(10);
  assert.equal(applyProtenixMsa(b, [{ sequence: "ACDEF", kind: "protein", paired: "", unpaired: "" },
                                    { sequence: "ACGUA", kind: "rna", paired: "", unpaired: ">q\nACGUA\n>r\nACGUU\n" }]), true);
  assert.ok(b.msa.length > 10, "the RNA rows reach the MSA");
  assert.equal(applyProtenixMsa(toyBatch([5, 5]), [{ sequence: "ACDEF", kind: "protein", paired: "", unpaired: "" },
                                                   { sequence: "ACGUA", kind: "rna", paired: "", unpaired: ">q\nACGUA\n" }]), false);
});

test("a merged paired block splits back per chain with every row kept (its row index is the key)", () => {
  const [one, two] = splitMerged(">1:q 2:q\nACKL\n>1:a 2:b\nAD--\n", [2, 2], [1, 2], true);
  assert.equal(one, ">q\nAC\n>a\nAD\n");
  assert.equal(two, ">q\nKL\n>b\n--\n");
});

test("query-only paired and duplicate-self MSAs preserve each family's real homologs", () => {
  const q = ">q\nACDEF\n", u = q + ">hit\nACDEG\n", dup = q + ">dup\nACDEF\n", k = ">q\nKKKKK\n";
  const rows = (family, chains, unpaired, paired) => {
    const chainKinds = chains.map(() => "protein");
    const { alignment, msaColumnKinds } = mergeJobAlignments({ unpaired, paired }, chains, chainKinds);
    const dialect = dialectFor(family === "openfold3" ? "openbind0" : family);
    const { batch: b } = af3BatchFromA3m(chains.join(":"), alignment, { ...featuriserDialect(dialect), chainKinds,
      msaColumnKinds, mainMsaKeepRepeats: family === "openfold3" });
    assert.ok(b.msaMask.every((cell) => cell === 1));
    assert.ok(b.deletionMatrix.every((cell) => cell === 0));
    return Array.from({ length: b.sequences }, (_, r) => Array.from(b.msa.slice(r * b.tokens, (r + 1) * b.tokens),
      (code) => "ARNDCQEGHILKMFPSTWYVX-"[code]).join(""));
  };
  for (const family of ["boltz2", "intellifold2"]) {
    assert.deepEqual(rows(family, ["ACDEF", "ACDEF"], [u, u], [q, q]), ["ACDEFACDEF", "ACDEGACDEG"]);
  }
  assert.deepEqual(rows("opendde", ["ACDEF", "ACDEF"], [dup, dup], ["", ""]), ["ACDEFACDEF"]);
  assert.ok(rows("opendde", ["ACDEF", "ACDEF"], [u, u], ["", ""]).includes("ACDEGACDEG"));
  const repeated = [u + ">again\nACDEG\n", k + ">hit\nKKKKA\n"];
  const expected = ["ACDEFKKKKK", "ACDEGKKKKA"];
  assert.deepEqual(rows("openbind0", ["ACDEF", "KKKKK"], repeated, ["", k]), expected);
  assert.deepEqual(rows("openfold3", ["ACDEF", "KKKKK"], repeated, ["", k]), [...expected, "ACDEG-----"]);
});

test("OpenDDE RNA duplicate-self MSAs keep deletionMean zero and emit no spurious protein-gap row", () => {
  const dialect = dialectFor("opendde");
  const run = (chains, chainKinds, unpaired, paired) => {
    const { alignment, msaColumnKinds } = mergeJobAlignments({ unpaired, paired }, chains, chainKinds);
    return af3BatchFromA3m(chains.join(":"), alignment, { ...featuriserDialect(dialect), chainKinds, msaColumnKinds }).batch;
  };
  const b1 = run(["ACGUA"], ["rna"], [">q\nACGUA\n>dup\nAaaCGUA\n"], [""]);
  assert.equal(b1.sequences, 1);
  assert.deepEqual(Array.from(b1.deletionMatrix), [0, 0, 0, 0, 0]);
  assert.deepEqual(Array.from(b1.deletionMean), [0, 0, 0, 0, 0]);

  const b2 = run(["ACDEF", "ACGUA"], ["protein", "rna"],
    [">q\nACDEF\n", ">q\nACGUA\n>dup\nAaaCGUA\n"], ["", ""]);
  assert.equal(b2.sequences, 1);
  assert.ok(Array.from(b2.deletionMean).every((v) => v === 0));
});

test("Boltz-2 preserves 3-chain partial pairing and query-only boltzChainMsa without unpaired", () => {
  assert.equal(boltzChainMsa(">q\nACDEF\n", "").length, 1);
  const b = af3BatchFromA3m("AA:KK:DD", "").batch;
  const msas = [
    boltzChainMsa(">q\nAA\n>p1\nAD\n", ">q\nAA\n>u1\nAC\n"),
    boltzChainMsa(">q\nKK\n>p1\nKL\n", ">q\nKK\n>u2\nKM\n"),
    boltzChainMsa(">q\nDD\n>p1\n--\n", ">q\nDD\n>u3\nDE\n"),
  ];
  assert.equal(applyBoltzMsa(b, msas, false), true);
  const rows = Array.from({ length: b.sequences }, (_, r) => Array.from(b.msa.slice(r * b.tokens, (r + 1) * b.tokens),
    (code) => "ARNDCQEGHILKMFPSTWYVX-"[code]).join(""));
  const flags = Array.from({ length: b.sequences }, (_, r) => Array.from(b.msaPaired.slice(r * b.tokens, (r + 1) * b.tokens)).join(""));
  assert.deepEqual(rows, ["AAKKDD", "AAKKDD", "ADKLDE", "ADKL--", "ACKM--"]);
  assert.deepEqual(flags, ["111111", "111111", "111100", "000000", "000000"]);
});
