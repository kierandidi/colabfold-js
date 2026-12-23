import assert from "node:assert/strict";
import test from "node:test";
import { expandEntities } from "../fold/input/entities.js";
import { jobFromJson } from "../fold/input/job-json.js";
import { DIALECTS, featuriserDialect } from "../shared/af3/dialect.js";
import { af3BatchFromA3m } from "../shared/af3/featurise/batch.js";
import { mergeJobAlignments } from "../shared/input/chains.js";
import { smilesComponent } from "../shared/chem/component.js";

const msa = (query, ...hits) => [`>q\n${query}`, ...hits.map((hit) => `>sp|P12345|TEST_HUMAN\n${hit}`)].join("\n");
const batchOf = async (sequences, model = "alphafold3") => {
  const job = jobFromJson(JSON.stringify({ name: "test", dialect: "alphafold3", version: 2, modelSeeds: [7], sequences }));
  const { sequence, chains, chainKinds, ligandCodes } = expandEntities(job.entities);
  const { alignment, msaColumnKinds } = job.alignments ? mergeJobAlignments(job.alignments, chains, chainKinds) : {};
  const ligands = await Promise.all(ligandCodes.map(({ smiles, code }) => smilesComponent(smiles, { code })));
  return af3BatchFromA3m(sequence, alignment, { ...featuriserDialect(DIALECTS[model]), chainKinds, msaColumnKinds, ligands }).batch;
};
for (const [kind, sequence, hit, depth] of [["protein", "ACDE", "ACaDA", 2], ["rna", "ACGU", "ACaGA", 2], ["rna", "ACGUA", "ACaGAA", 3]]) {
  test(`AF3 alignment on ${kind} ${sequence}`, async () => {
    const b = await batchOf([{ [kind]: { id: "A", sequence, unpairedMsa: msa(sequence, hit) } }]);
    assert.equal(b.sequences, depth);
    assert.equal(b.deletionMean[2], depth === 2 ? 0 : 0.5);
  });
}
for (const [a, b, ownQuery, depth] of [["ACDEA", "ACDEA", false, 2], ["ACDEA", "-----", true, 2], ["-----", "-----", true, 1]]) {
  test(`AF3 paired rows ${a}/${b}, explicit unpaired query ${ownQuery}`, async () => {
    const batch = await batchOf(["ACDEF", "ACDEG"].map((sequence, i) => ({ protein: {
      id: "AB"[i], sequence, pairedMsa: msa(sequence, [a,b][i]), unpairedMsa: ownQuery ? msa(sequence) : "",
    } })));
    assert.equal(batch.sequences, depth);
    if (depth === 2) assert.deepEqual([...batch.msa.subarray(10)], [0,4,3,6,0, ...(b === "-----" ? Array(5).fill(21) : [0,4,3,6,0])]);
    assert.equal(batch.profile[0], 1);
    assert.equal(batch.profile[4 * 31 + 13], 1);
  });
}
for (const [other, trailing, depth] of [[false,true,4], [true,true,3], [true,false,2]]) {
  test(`AF3 trailing gap record ${trailing}, heteromer ${other}`, async () => {
    const hit = msa("ACDEF", "ACDaEA", ...(trailing ? ["-----"] : []));
    const batch = await batchOf([{ protein: { id: "A", sequence: "ACDEF", unpairedMsa: hit } },
      ...(other ? [{ protein: { id: "B", sequence: "ACDEG", unpairedMsa: msa("ACDEG") } }] : [])]);
    assert.equal(batch.sequences, depth);
    assert.equal(batch.deletionMean[3], Math.fround(trailing ? 1/3 : 1/2));
    assert.equal(batch.profile[21], Math.fround(trailing ? 1/3 : 0));
    if (other) assert.equal(batch.profile[5 * 31], 1);
  });
}
for (const [model, separate] of [["alphafold3", true], ["protenix2", false]]) {
  test(`${model} repeated SMILES chain identity`, async () => {
    const b = await batchOf([{ protein: { id: "A", sequence: "ACDEF" } }, { ligand: { id: ["B", "C"], smiles: "CCO" } }], model);
    assert.deepEqual([b.tokens, b.entityId[5], b.symId[5], b.entityId[8], b.symId[8]], [11, 2, 1, separate ? 3 : 2, separate ? 1 : 2]);
  });
}
