// Offline BioEmu2 JS parity regression tests (Bugs #1 and #3b).
import assert from "node:assert/strict";
import { featuriseBioemu2, bioemu2JobFromAf3Json, GAP, NUM_TOKENS } from "./featurise.js";
import { BioEmu2Graph } from "./graph.js";
import { checkPhysicality } from "./physicality.js";

let failures = 0;

// 1. Bug #1: Heteromer with empty pairedMsa retains unpaired rows up to MAX_SEQS with GAP padding.
try {
  const job = bioemu2JobFromAf3Json({
    name: "heteromer_unpaired",
    modelSeeds: [1],
    sequences: [
      {
        protein: {
          id: "A",
          sequence: "ACDEF",
          unpairedMsa: ">q\nACDEF\n>h1\nACDEG\n>h2\nACDEH\n>h3\nACDEI\n>h4\nACDEK\n",
          pairedMsa: "",
          templates: [],
        },
      },
      {
        protein: {
          id: "B",
          sequence: "GHP",
          unpairedMsa: "",
          pairedMsa: "",
          templates: [],
        },
      },
    ],
  });
  const { features } = featuriseBioemu2(job, { ccd: () => { throw new Error("unexpected CCD lookup"); } });
  assert.equal(features.msa.length, 5 * 8, `expected 5 MSA rows, got ${features.msa.length / 8}`);
  for (let t = 0; t < 8; t += 1) assert.equal(features.msa_paired[t], 1);
  for (let s = 1; s < 5; s += 1) {
    for (let t = 0; t < 8; t += 1) {
      assert.equal(features.msa_paired[s * 8 + t], 0);
      const isGap = features.msa[s * 8 + t] === GAP;
      assert.equal(isGap, t >= 5);
    }
  }
  console.log("PASS Bug #1 (JS heteromer unpaired MSA)");
} catch (err) {
  console.error("FAIL Bug #1:", err.message);
  failures += 1;
}

// 2. Bug #3b: BioEmu2Graph and physicality.check respect modelResidueIdx gaps.
try {
  const job = bioemu2JobFromAf3Json({
    name: "gapped_protein",
    modelSeeds: [1],
    sequences: [
      { protein: { id: "A", sequence: "GGG", unpairedMsa: ">q\nGGG\n", pairedMsa: "", templates: [] } },
    ],
  });
  const { topology } = featuriseBioemu2(job, { ccd: () => { throw new Error("unexpected CCD lookup"); } });
  // Simulate modelResidueNumbering = [1, 2, 10] -> modelResidueIdx = 0 (res 1), 1 (res 2), 9 (res 3)
  topology.modelResidueIdx = topology.residueIdx.map((r) => (r === 2 ? 9 : r));
  const g = new BioEmu2Graph(topology);
  const res2C = topology.names.findIndex((n, i) => topology.residueIdx[i] === 1 && n === "C");
  const res3N = topology.names.findIndex((n, i) => topology.residueIdx[i] === 2 && n === "N");
  const hasPhantom = g.bonds.some(([a, b]) => (a === res2C && b === res3N) || (a === res3N && b === res2C));
  assert.equal(hasPhantom, false, `phantom peptide bond (${res2C},${res3N}) present across gap`);

  const geom = [
    { N: [0.0, 0.0, 0.0], CA: [1.45, 0.0, 0.0], C: [2.80, 0.50, 0.0], O: [3.00, 1.70, 0.0] },
    { N: [3.85, -0.10, 0.0], CA: [5.20, 0.30, 0.0], C: [6.60, 0.0, 0.0], O: [7.00, 1.20, 0.0] },
    { N: [25.0, 0.0, 0.0], CA: [26.45, 0.0, 0.0], C: [27.80, 0.50, 0.0], O: [28.00, 1.70, 0.0] },
  ];
  const coords = new Float32Array(topology.names.length * 3);
  for (let i = 0; i < topology.names.length; i += 1) {
    const xyz = geom[topology.residueIdx[i]][topology.names[i]];
    coords[i * 3] = xyz[0];
    coords[i * 3 + 1] = xyz[1];
    coords[i * 3 + 2] = xyz[2];
  }
  const [rep] = checkPhysicality(topology, g.bonds, [coords], "no_violations");
  assert.equal(rep.stats.bonds_mismatch, 0, `bonds_mismatch=${rep.stats.bonds_mismatch}`);
  assert.equal(rep.stats.bad_bonds_backbone, 0, `bad_bonds_backbone=${rep.stats.bad_bonds_backbone}`);
  assert.equal(rep.ok, true, `physicality rejected: ${rep.reason}`);
  console.log("PASS Bug #3b (JS Graph + physicality gapped backbone)");
} catch (err) {
  console.error("FAIL Bug #3b:", err.message);
  failures += 1;
}

if (failures) process.exit(1);
