import assert from "node:assert/strict";
import test from "node:test";
import { bioemu2Features, x0FromPdb } from "../fold/bioemu2/model.js";
import { parseSimpleYaml } from "../shared/bioemu2/potentials-yaml.js";
import { potentialSpecs } from "../shared/bioemu2/potentials.js";
import { fkcSample, groupedSoftmax, steeredSample, systematicResample } from "../shared/bioemu2/sampler.js";

for (const group of [2, 3, 5, 8]) test(`resampling five equal particles in groups of ${group}`, () => {
  const w = groupedSoftmax(new Float64Array(5), group);
  assert.deepEqual([...w], Array.from(w, (_, i) => 1 / Math.min(group, 5 - i + i % group)));
  assert.deepEqual([...systematicResample(w, group, new Float64Array(Math.ceil(5 / group)).fill(0.9))], [0, 1, 2, 3, 4]);
});
for (const spaces of [1, 3, 6]) test(`YAML mapping ${spaces} spaces after dash`, () => {
  const pad = " ".repeat(spaces);
  assert.deepEqual(parseSimpleYaml(`list:\n  -${pad}a: 1\n   ${pad}b: 2`), { list: [{ a: 1, b: 2 }] });
});
for (const kind of ["BondAnglePotential", "BondLengthPotential"]) test(`${kind} validates sigma tolerance`, () => {
  const specs = (sigma_tolerance) => potentialSpecs({ potentials: [{ _target_: kind, sigma_tolerance }] });
  for (const v of [0, 1.5]) assert.equal(specs(v)[0][2].sigma_tolerance, v);
  for (const v of [-1, NaN, Infinity, "1", true]) assert.throws(() => specs(v), /sigma_tolerance/);
});
for (const prefix of ["label", "auth"]) test(`propagation from mmCIF with ${prefix} IDs`, () => {
  const cols = [`${prefix}_asym_id`, `${prefix}_seq_id`, "label_atom_id", "label_alt_id", "Cartn_x", "Cartn_y", "Cartn_z"];
  const cif = `data_test\nloop_\n${cols.map((c) => `_atom_site.${c}`).join("\n")}\nAA 21 CA B 8 8 8\nAA 21 CA A 1 2 3\nA 21 CA . 4 5 6`;
  assert.deepEqual([...x0FromPdb(cif, [["A", 21, "CA"], ["AA", 21, "CA"]])], [4, 5, 6, 1, 2, 3]);
  assert.throws(() => x0FromPdb(cif, [["AA", 22, "CA"]]), /AA22:CA/);
});
for (const row of ["ACDF----", "----ACDF"]) test(`homomer retains populated slice of ${row}`, async () => {
  const sequences = [{ protein: { id: ["A", "B"], sequence: "ACDE" } }];
  const { job } = await bioemu2Features({ sequences }, { proteinChains: ["ACDE", "ACDE"], alignment: `>q\nACDEACDE\n>h\n${row}\n` });
  for (const chain of job.chains) assert.match(chain.unpairedMsa, /\nACDF\n/);
});
for (const field of ["unpairedMsa", "pairedMsa"]) test(`${field} rejects swapped heteromer queries`, async () => {
  const sequences = ["ACDE", "GGGG"].map((sequence, i) => ({ protein: { id: ["A", "B"][i], sequence, [field]: ">q\nGGGG\n" } }));
  await assert.rejects(bioemu2Features({ sequences }), /MSA query of chain A/);
});

for (const groupSize of [2, 3, 8]) test(`samplers request one uniform per actual group of ${groupSize}`, async () => {
  const particles = 5, numSteps = 3;
  const rows = (v) => Array.from({ length: particles }, () => Float64Array.from(v));
  const calls = [];
  const draws = {
    x0: () => rows([0, 0, 0]),
    step: () => ({ rot: rows([1,0,0,0,1,0,0,0,1]), trans: rows([0,0,0]), eps: rows([0,0,0]) }),
    uniform: (step, n) => { calls.push([step, n]); return new Float64Array(n).fill(0.75); },
  };
  const opts = { particles, groupSize, draws, numSteps, mask: [1], specs: [] };
  const n = Math.ceil(particles / groupSize);
  const fk = await steeredSample({ ...opts, denoise: (x) => x, align: (x) => x, numGdSteps: 0, resamplingInterval: 1 });
  assert.deepEqual(calls, [[0,n], [1,n], [2,n]]);
  calls.length = 0;
  const fkc = await fkcSample({ ...opts, denoiseWithGrad: (x) => ({ den: x, gx: x, gs: new Float64Array(particles), u: 0 }) });
  assert.deepEqual(calls, [[2,n]], "equal weights have relative ESS one even in the partial group");
  assert.equal(fkc.nonFiniteStep, -1);
  assert.deepEqual(fkc.x, fk);
});
