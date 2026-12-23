import assert from "node:assert/strict";
import test from "node:test";
import { DIALECTS, featuriserDialect } from "../shared/af3/dialect.js";
import { featuriseProtein } from "../shared/af3/featurise/featurise.js";
import { motifSlots } from "../cpu/af3/diffusion/inpaint.js";
import { featuriseForEsmfold2 } from "../shared/esmfold2/featurise.js";
import { representativeAtoms } from "../shared/esmfold2/representative-atoms.js";
import { MODELS_WITHOUT_CONFIDENCE } from "../shared/bundles/manifests/index.js";
import { summaryConfidencesJson } from "../fold/output/fold-archive.js";
import { familyTmScores } from "../shared/af3/family-tm.js";

for (const [model, headless] of [["ef2-fast-300m", false], ["ef2-fast-600m", false], ["bioemu2", true]]) {
  test(`${model} confidence capability`, () => assert.equal(MODELS_WITHOUT_CONFIDENCE.includes(model), headless));
}
for (const [kind, sequence, expected] of [["dna", "NAG", ["C1'", "C4", "C4"]], ["rna", "NCU", ["C1'", "C2", "C2"]], ["protein", "XGA", ["CA", "CA", "CB"]]]) {
  test(`ESMFold2 ${kind} representatives`, () => {
    const f = featuriseForEsmfold2({ sequence, chainKinds: [kind] });
    assert.deepEqual(Array.from(representativeAtoms(f, f.tokens), (a) =>
      String.fromCharCode(...f.refAtomNameChars.subarray(4*a,4*a+4).filter(Boolean).map((v) => v+32))), expected);
  });
}
for (const [model, hiddenNames] of [["alphafold3", false], ["rosettafold3", true]]) test(`${model} motif addresses output identifiers`, () => {
  const b = featuriseProtein("G:A", { ...featuriserDialect(DIALECTS[model]), chainIds: ["B", "A"] });
  const entries = ["N", "CA", "C"].map((atom) => ({ atom, token: -1, xyz: [0,0,0] }));
  if (hiddenNames) { b.displayAtomNameChars ??= b.refAtomNameChars; b.refAtomNameChars = new Int32Array(b.refAtomNameChars.length); }
  assert.deepEqual([...motifSlots(b, entries).slots], [0,1,2]);
});
for (const model of ["alphafold3", "rosettafold3", "opendde", "protenix2"]) test(`${model} interface selection and monomer contract`, () => {
  const score = (modelIds, outputIds) => familyTmScores(DIALECTS[model], modelIds, {
    tmAdjusted: [0,0.5,0,0.875,0.75,0,0,0,1], tmInterface: Array(9).fill(0.25),
    tokens: 3, seqMask: [1,1,0], frame: [1,0,0], asymId: outputIds,
  });
  const mono = score([1,1,2], [1,1,2]);
  if (model === "alphafold3") assert.ok(Number.isNaN(mono.iptm)); else assert.equal(mono.iptm,0);
  const split = score([1,2,3], [1,1,2]);
  if (model === "rosettafold3") {
    assert.equal(split.iptm,0.875); assert.equal(split.ptm,0.8125);
  }
  assert.deepEqual(Object.keys(split.chainPtm), ["1"]);
});
for (const model of ["protenix2", "mol1", "rosettafold3", "opendde"]) {
  test(`${model} preserves invalid scores on a nonempty interface`, () => {
    const { iptm } = familyTmScores(DIALECTS[model], [0, 1], {
      tmAdjusted: [1, NaN, NaN, 1], tmInterface: [1, NaN, NaN, 1],
      tokens: 2, asymId: [0, 1], seqMask: [1, 1], frame: [1, 1],
    });
    assert.equal(Number.isFinite(iptm), false);
  });
}
test("AF3 archive distinguishes a scored monomer from absent interfaces", () => {
  const summary = JSON.parse(summaryConfidencesJson({ confidence: { af3Summary: true, ptm:0.7, iptm:NaN, chainPtm:{1:0.7},chainIptm:{},chainPairIptm:{} }, chainLengths:[1],tokenChainIds:["AA"] }));
  assert.deepEqual([summary.chain_ids,summary.chain_pair_iptm,summary.chain_iptm,summary.iptm,summary.ranking_score], [["AA"],[[0.7]],[null],null,0.7]);
});
