import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { DIALECTS, featuriserDialect, templatePolicyFor } from "../shared/af3/dialect.js";
import { af3BatchFromA3m } from "../shared/af3/featurise/batch.js";
import { componentStereoCentres, featuriseProtein } from "../shared/af3/featurise/featurise.js";
import { parseCcdComponent } from "../shared/af3/featurise/ccd-component.js";
import { STANDARD_COMPONENTS } from "../shared/af3/featurise/standard-components.js";
import { applyProtenixMsa } from "../shared/af3/featurise/family-msa.js";
import { smilesComponent } from "../shared/chem/component.js";
import { steerTokens } from "../fold/af3/model.js";
import { af3TmScores, chainTmInfo, tmPerBinFor, tmScoreD0, tmTermsFromLogits, tokenFrameMask } from "../shared/heads/tm-score.js";
import { boltzTemplateMap, buildTemplate, gemmiMatchString, pdbSeqres, residuesFromCif } from "../fold/input/template-source.js";
import { parseCIFPolySeq } from "../shared/input/mmcif-atoms.js";
import { blankChainColumns } from "../shared/input/a3m.js";
import { planA3mRecycles } from "../shared/input/a3m-features.js";
import { jobFromJson } from "../fold/input/job-json.js";
import { featuriseForEsmfold2 } from "../shared/esmfold2/featurise.js";
import { noiseSchedule } from "../cpu/esmfold2/sampler.js";
import { bioemu2JobFromAf3Json, featuriseBioemu2 } from "../shared/bioemu2/featurise.js";
import { BioEmu2Graph } from "../shared/bioemu2/graph.js";

const DIALECT_NAMES = Object.keys(DIALECTS);
const ALA = parseCcdComponent(STANDARD_COMPONENTS.ALA);
const SMILES_LIG = await smilesComponent("CCO", { code: "ETH" });
const NH2_CAP = {
  code: "NH2", parent: null, glycan: false, oneLetter: null,
  atoms: [{ name: "N", element: 7, charge: 0, leaving: false, stereo: false, x: 0, y: 0, z: 0 }],
  bonds: [], graph: { names: ["N"], elements: [7], leaving: [false], bonds: [] },
};
const CA_ION = {
  code: "CA", parent: null, glycan: false, oneLetter: null,
  atoms: [{ name: "CA", element: 20, charge: 2, leaving: false, stereo: false, x: 2, y: 0, z: 0 }],
  bonds: [], graph: { names: ["CA"], elements: [20], leaving: [false], bonds: [] },
};
const mergeLig = (a, b) => ({
  code: `${a.code}+${b.code}`, parent: null, glycan: false, oneLetter: null,
  atoms: [...a.atoms, ...b.atoms], bonds: [...a.bonds],
  residues: [{ from: 0, count: a.atoms.length }, { from: a.atoms.length, count: b.atoms.length }],
  graph: { names: [], elements: [], leaving: [], bonds: [] },
});
const mkLig = (code) => ({ ...ALA, code });
const mkCif = (polySeq, atomRows) => [
  "data_t", "loop_", "_entity_poly_seq.entity_id", "_entity_poly_seq.num", "_entity_poly_seq.mon_id",
  ...polySeq.map(([e, n, m]) => `${e} ${n} ${m}`),
  "loop_", "_atom_site.group_PDB", "_atom_site.id", "_atom_site.label_atom_id", "_atom_site.label_alt_id",
  "_atom_site.label_comp_id", "_atom_site.label_asym_id", "_atom_site.label_entity_id", "_atom_site.label_seq_id",
  "_atom_site.pdbx_PDB_ins_code", "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z",
  "_atom_site.occupancy", "_atom_site.auth_seq_id", "_atom_site.auth_comp_id", "_atom_site.auth_asym_id",
  "_atom_site.auth_atom_id", ...atomRows,
].join("\n");
const bbRows = (id0, grp, comp, ent, seq, x0) => [
  `${grp} ${id0} N . ${comp} A ${ent} ${seq} ? ${x0} 0 0 1 ${seq} ${comp} A N`,
  `${grp} ${id0 + 1} CA . ${comp} A ${ent} ${seq} ? ${x0 + 1.4} 0 0 1 ${seq} ${comp} A CA`,
  `${grp} ${id0 + 2} C . ${comp} A ${ent} ${seq} ? ${x0 + 2.5} 1 0 1 ${seq} ${comp} A C`,
];

describe("Round-4 redteam matrix across all 9 AF3 dialects", () => {
  it("sweeps all 9 DIALECTS with protein+RNA+SMILES+CCD+bond+modification+MSA+constraints", () => {
    assert.equal(DIALECT_NAMES.length, 9);
    const a3m = ">q\nACDEACGU\n>h1\nACDFACGU\n";
    for (const name of DIALECT_NAMES) {
      const dialect = DIALECTS[name];
      const opts = {
        ...featuriserDialect(dialect),
        chainKinds: ["protein", "rna"],
        ligands: [SMILES_LIG, mkLig("LG1")],
        modifications: [{ chain: 0, position: 2, ...ALA, code: "SEP" }],
        bonds: [{ from: { asym: 0, residue: 1, atom: "CA" }, to: { asym: 3, residue: 1, atom: "N" } }],
        maxSequences: 8, seed: 7,
      };
      const { batch } = af3BatchFromA3m("ACDE:ACGU", a3m, opts);
      assert.ok(batch.tokens > 8 && batch.aatype.length === batch.tokens, `${name} token shape`);
      assert.equal(batch.refPos.length, batch.tokens * 24 * 3, `${name} DENSE=24 layout`);
      assert.ok(batch.refPos.every(Number.isFinite), `${name} finite refPos`);
      // Constraints: Boltz-2 / Chai-1 keep first-token [0] contact indexing, others refuse unsupported families
      const pocket = [{ kind: "contact", token1: { asym: 0, residue: 1 }, token2: { asym: 1, residue: 1 }, maxDistance: 6 }];
      if (dialect.constraintFamily) {
        const c = af3BatchFromA3m("ACDE:FGHI", null, { ...featuriserDialect(dialect), constraints: pocket, modelName: name });
        assert.ok(c.batch.tokens === 8, `${name} constraints`);
      } else {
        assert.throws(() => af3BatchFromA3m("ACDE:FGHI", null, { ...featuriserDialect(dialect), constraints: pocket, modelName: name }));
      }
    }
    // DENSE = 24 refusal stays intact for >24-atom single-token modifications (Boltz-2 modifiedAsOneToken)
    const bigMod = { code: "BIG", parent: null, glycan: false, oneLetter: null,
      atoms: Array.from({ length: 25 }, (_, i) => ({ name: `C${i}`, element: 6, charge: 0, leaving: false, stereo: false, x: i, y: 0, z: 0 })),
      bonds: [], graph: { names: [], elements: [], leaving: [], bonds: [] } };
    assert.throws(() => featuriseProtein("ACD", { ...featuriserDialect(DIALECTS.boltz2), refuseDroppedAtoms: true,
      modifications: [{ chain: 0, position: 2, ...bigMod }] }), /24 slots/);
  });

  it("canonicalizes RF3 merged-ligand entityId, outputAsymId TM/steering, and WebGL scoreAsym", () => {
    const rf3 = featuriserDialect(DIALECTS.rosettafold3);
    const l1 = mkLig("LA1"), l2 = mkLig("LB1"), l3 = mkLig("LA1"), l4 = mkLig("LB1");
    const rev = featuriseProtein("ACDE", { ...rf3, ligands: [l1, l2, l4, l3],
      bonds: [{ from: { asym: 1, residue: 1, atom: "C" }, to: { asym: 2, residue: 1, atom: "N" } },
              { from: { asym: 4, residue: 1, atom: "C" }, to: { asym: 3, residue: 1, atom: "N" } }] });
    const s1 = 4, s3 = 4 + l1.atoms.length + l2.atoms.length;
    assert.equal(rev.entityId[s1], rev.entityId[s3]);
    assert.notEqual(rev.symId[s1], rev.symId[s3]);
    const topo = featuriseProtein("ACDE", { ...rf3, ligands: [l1, l2, l3, l4],
      bonds: [{ from: { asym: 1, residue: 1, atom: "C" }, to: { asym: 2, residue: 1, atom: "N" } },
              { from: { asym: 3, residue: 1, atom: "CB" }, to: { asym: 4, residue: 1, atom: "O" } }] });
    assert.notEqual(topo.entityId[s1], topo.entityId[s3]);
    // steerTokens and TM scores read outputAsymId when ligands merged into one asymId
    const steered = steerTokens(rev, { binder: 2, contacts: [{ asym: 0, residue: 1 }] });
    assert.equal(steered.binder.length, l2.atoms.length);
    const scoreAsym = rev.outputAsymId ?? rev.asymId;
    const centres = Float32Array.from({ length: 64 }, (_, i) => (i + 0.5) * 0.5);
    const seqMask = new Uint8Array(rev.tokens).fill(1);
    const logits = new Float32Array(rev.tokens * rev.tokens * 64);
    const { adjusted, interface: tmI } = tmTermsFromLogits(logits, rev.tokens, tmPerBinFor(centres, tmScoreD0(rev.tokens)), chainTmInfo(scoreAsym, seqMask, centres));
    const frame = tokenFrameMask({ tokens: rev.tokens, dense: 24, isLigand: rev.isLigand, asymId: rev.asymId, residueIndex: rev.residueIndex, refPos: rev.refPos, refMask: rev.refMask });
    const scores = af3TmScores({ tmAdjusted: adjusted, tmInterface: tmI, tokens: rev.tokens, asymId: scoreAsym, seqMask, frame });
    assert.equal(Object.keys(scores.chainPtm).length, 5);
    const webglSrc = readFileSync(new URL("../webgl/af3/model/fold.js", import.meta.url), "utf8");
    assert.match(webglSrc, /const scoreAsym = batch\.outputAsymId \?\? batch\.asymId/);
  });

  it("fixes stereo centres (D and heavy-only C+), OpenBind-0 nonMetal, adjacent bonds, NH2 cap, Protenix RNA MSA", () => {
    // D counts as explicit hydrogen (not heavyOnly); heavy-only carbocation C+ (3 distinct bonds, +1) is not a stereocentre
    const dGraph = { names: ["C1", "C2", "F1", "CL1", "D1"], elements: ["C", "C", "F", "Cl", "D"], charges: [0, 0, 0, 0, 0],
      conformer: null, leaving: [false, false, false, false, false],
      bonds: [["C1", "C2", "SING"], ["C1", "F1", "SING"], ["C1", "CL1", "SING"], ["C2", "D1", "SING"]] };
    assert.equal(componentStereoCentres(dGraph, dGraph.names.map((name) => ({ name })), 0, 5)[0], false);
    const cPlus = { names: ["C1", "F1", "CL1", "BR1"], elements: ["C", "F", "Cl", "Br"], charges: [1, 0, 0, 0],
      conformer: null, leaving: [false, false, false, false],
      bonds: [["C1", "F1", "SING"], ["C1", "CL1", "SING"], ["C1", "BR1", "SING"]] };
    assert.equal(componentStereoCentres(cPlus, cPlus.names.map((name) => ({ name })), 0, 4)[0], false);
    // OpenBind-0 nonMetal respects end.residue on multi-residue ligand [ALA, CA(2+)]
    const ob0 = featuriserDialect(DIALECTS.openbind0), multi = mergeLig(ALA, CA_ION);
    const toMetal = featuriseProtein("ACD", { ...ob0, ligands: [multi],
      bonds: [{ from: { asym: 0, residue: 2, atom: "SG" }, to: { asym: 1, residue: 2, atom: "CA" } }] });
    const toCarbon = featuriseProtein("ACD", { ...ob0, ligands: [multi],
      bonds: [{ from: { asym: 0, residue: 2, atom: "SG" }, to: { asym: 1, residue: 1, atom: "CA" } }] });
    assert.equal(toMetal.tokens, 3 + multi.atoms.length);
    assert.ok(toCarbon.tokens > toMetal.tokens);
    // Protenix/Mol1/OpenDDE refuse explicit non-backbone adjacent polymer bond AND auto-bond C-terminal NH2 cap
    for (const d of ["protenix2", "mol1", "opendde"]) {
      const f = featuriserDialect(DIALECTS[d]);
      assert.throws(() => featuriseProtein("ACDE", { ...f,
        bonds: [{ from: { asym: 0, residue: 1, atom: "CA" }, to: { asym: 0, residue: 2, atom: "CB" } }] }), /adjacent polymer/);
      const nh2 = featuriseProtein("ACX", { ...f, modifications: [{ chain: 0, position: 3, ...NH2_CAP }] });
      assert.equal(nh2.bondMatrix[1 * nh2.tokens + 2], 1);
    }
    // Protenix RNA-only MSA applies without protein MSA (length > 4)
    const rnaBatch = featuriseProtein("ACGUA", { ...featuriserDialect(DIALECTS.protenix2), chainKinds: ["rna"] });
    const applied = applyProtenixMsa(rnaBatch, [{ kind: "rna", sequence: "ACGUA", unpaired: ">q\nACGUA\n>h1\nACGAA\n", paired: null }]);
    assert.equal(applied, true);
    assert.equal(rnaBatch.msa.length / rnaBatch.tokens, 3);
  });
});

describe("Templates, AF2, ESMFold2, and BioEmu-2 hardening", () => {
  it("hardens PDB SEQRES, mmCIF poly_seq sorting, free HETATM filtering, Chai-1 drop_hit, gemmi >255, Boltz unresolved", () => {
    const seqres = "SEQRES   1    3    ALA GLY VAL                                          1ABC  1 \r\n";
    assert.deepEqual(pdbSeqres(seqres, " "), ["ALA", "GLY", "VAL"]);
    assert.deepEqual(pdbSeqres(seqres, ""), ["ALA", "GLY", "VAL"]);
    const unsorted = mkCif([[1, 3, "VAL"], [1, 1, "ALA"], [1, 2, "GLY"]], [
      "HETATM 1 CA . MSE A 2 . ? 9 9 9 1 101 MSE A CA",
      ...bbRows(2, "ATOM", "ALA", 1, 1, 0), ...bbRows(5, "ATOM", "GLY", 1, 2, 4), ...bbRows(8, "ATOM", "VAL", 1, 3, 8),
    ]);
    assert.deepEqual(parseCIFPolySeq(unsorted).get("1"), [[1, "ALA"], [2, "GLY"], [3, "VAL"]]);
    assert.deepEqual(parseCIFPolySeq("data_s\n_entity_poly_seq.entity_id 1\n_entity_poly_seq.num 1\n_entity_poly_seq.mon_id ALA\n").get("1"), [[1, "ALA"]]);
    const res = residuesFromCif(unsorted, "A", templatePolicyFor(DIALECTS.boltz2));
    assert.deepEqual(res.fullSequence, ["ALA", "GLY", "VAL"]);
    assert.deepEqual(res.residues.map((r) => r.resName), ["ALA", "GLY", "VAL"]);
    // Chai-1 drop_hit drops unknown polymer HETATM X99, keeps free ligand on same auth_asym_id
    const x99Cif = mkCif([[1, 1, "ALA"], [1, 2, "X99"], [1, 3, "VAL"]], [
      ...bbRows(1, "ATOM", "ALA", 1, 1, 0), ...bbRows(4, "HETATM", "X99", 1, 2, 4), ...bbRows(7, "ATOM", "VAL", 1, 3, 8),
    ]);
    assert.equal(buildTemplate({ text: x99Cif, chain: "A", query: "AXV", tokens: 3, policy: templatePolicyFor(DIALECTS.chai1) }), null);
    assert.notEqual(buildTemplate({ text: unsorted, chain: "A", query: "AGV", tokens: 3, policy: templatePolicyFor(DIALECTS.chai1) }), null);
    // gemmiMatchString supports >255 unique residue names; boltzTemplateMap returns null on unresolved-only hits
    const full260 = Array.from({ length: 260 }, (_, i) => `R${i}`);
    assert.equal(gemmiMatchString(full260, full260.slice(0, 4).map((resName) => ({ resName, atoms: new Map() }))).length, 260);
    const unresCif = mkCif([[1, 1, "TRP"], [1, 2, "TRP"], [1, 3, "TRP"], [1, 4, "ALA"]], bbRows(1, "ATOM", "ALA", 1, 4, 0));
    assert.equal(boltzTemplateMap(residuesFromCif(unresCif, "A", templatePolicyFor(DIALECTS.boltz2)), "WWW"), null);
    assert.equal(buildTemplate({ text: unresCif, chain: "A", query: "WWW", tokens: 3, policy: templatePolicyFor(DIALECTS.boltz2) }), null);
  });

  it("hardens AF2 blankChainColumns and makeA3mFeatures option validation", () => {
    const wrapped = ["#10,4\t1,1", ">q", "AAAA", "CCCC", ">h1", "AAaAA", "GGGG"].join("\r\n");
    const out = blankChainColumns(wrapped, ["AAAA", "CCCC"], [false, true]).split("\r\n");
    assert.equal(out[0], "#10,4\t1,1");
    assert.equal(out[2], "AAAA");
    assert.equal(out[3], "CCCC");
    assert.equal(out[5], "AAaAA");
    assert.equal(out[6], "----");
    const a3m = ">q\nACDE\n>h1\nACDF\n";
    const tables = { atom37ToAtom14: new Int32Array(21 * 37), atom37Mask: new Float32Array(21 * 37) };
    for (const bad of [{ recycles: -1 }, { recycles: 1.5 }, { maxMsaSequences: 0 }, { maxExtraSequences: -1 }, { maskFraction: -0.1 }, { maskFraction: 1.1 }, { maskFraction: NaN }]) {
      assert.throws(() => planA3mRecycles(a3m, tables, bad), RangeError);
    }
    assert.equal(planA3mRecycles(a3m, tables, { recycles: 0, maxMsaSequences: 2, maxExtraSequences: 0, maskFraction: 0 }).plans.length, 1);
  });

  it("hardens ESMFold2 protein UNK/missing-N-C/declared-bond backbone links and noiseSchedule steps", () => {
    const axa = featuriseProtein("AXA", { atomizedBackboneBonds: "protein", terminalAtoms: false });
    assert.ok(axa.bondMatrix && axa.bondMatrix[0 * 3 + 1] === 1 && axa.bondMatrix[1 * 3 + 2] === 1);
    const noNC = { code: "NO1", parent: null, glycan: false, oneLetter: null,
      atoms: [{ name: "CA", element: 6, charge: 0, leaving: false, stereo: false, x: 0, y: 0, z: 0 }],
      bonds: [], graph: { names: ["CA"], elements: [6], leaving: [false], bonds: [] } };
    const fellBack = featuriseProtein("AXA", { atomizedBackboneBonds: "protein", terminalAtoms: false,
      modifications: [{ chain: 0, position: 2, ...noNC }] });
    assert.equal(fellBack.bondMatrix[0 * 3 + 1], 1);
    assert.equal(fellBack.bondMatrix[1 * 3 + 2], 1);
    const explicit = featuriseProtein("AXA", { atomizedBackboneBonds: "protein", terminalAtoms: false,
      modifications: [{ chain: 0, position: 2, ...ALA, code: "MOD" }],
      bonds: [{ from: { asym: 0, residue: 1, atom: "CA" }, to: { asym: 0, residue: 2, atom: "CB" } }] });
    const nSlot = ALA.atoms.findIndex((a) => a.name === "N");
    assert.equal(explicit.bondMatrix[0 * explicit.tokens + (1 + nSlot)], 0);
    assert.ok(featuriseForEsmfold2("AXA").tokens === 3);
    for (const steps of [0, -1, 1.5, NaN]) {
      assert.throws(() => noiseSchedule({ steps, sMax: 160, sMin: 0.0004, p: 7, sigmaData: 16, maxSigma: 160 }), RangeError);
    }
    for (const schedule of ["karras", "geometric"]) {
      assert.ok(noiseSchedule({ steps: 5, sMax: 160, sMin: 0.0004, p: 7, sigmaData: 16, maxSigma: 160, schedule }).length > 0);
    }
  });

  it("hardens BioEmu-2 crop/bond validation, jobFromJson refuseCrop, and BioEmu2Graph modelPos edges", () => {
    const base = { name: "t", modelSeeds: [1], sequences: [{ protein: { id: "A", sequence: "ACDE" } }, { ligand: { id: "B", ccdCodes: ["ZN"] } }] };
    assert.ok(jobFromJson(JSON.stringify({ ...base, modelResidueNumbering: { A: [5, 6, 7, 8] } })).entities.length === 2);
    for (const bad of [{ Z: [1, 2, 3, 4] }, { B: [1] }, { A: [1, 2, 3] }, { A: [1, 2.5, 3, 4] }, { A: [0, 1, 2, 3] }, { A: [99997, 99998, 99999, 100000] }, { A: [1, 3, 2, 4] }, { A: [1, 2, 5, 6] }]) {
      assert.throws(() => jobFromJson(JSON.stringify({ ...base, modelResidueNumbering: bad })));
    }
    for (const bad of [{ Z: [1, 2, 3, 4] }, { B: [1] }]) {
      assert.throws(() => bioemu2JobFromAf3Json({ ...base, modelResidueNumbering: bad }));
    }
    for (const badRes of [0, -1, 1.5]) {
      assert.throws(() => bioemu2JobFromAf3Json({ ...base, bondedAtomPairs: [[["A", 2, "SG"], ["B", badRes, "ZN"]]] }));
    }
    // Cropped chain with gap in modelResidueNumbering has no peptide edge across gap in BioEmu2Graph
    const cropped = featuriseBioemu2(bioemu2JobFromAf3Json({
      sequences: [{ protein: { id: "A", sequence: "ACDE" } }],
      modelResidueNumbering: { A: [1, 2, 10, 11] },
    }));
    const g = new BioEmu2Graph(cropped.topology);
    assert.equal(g.peptideEdges.size, 2); // 1-2 and 10-11 only, never 2-10
    const rnaCropped = featuriseBioemu2(bioemu2JobFromAf3Json({
      sequences: [{ rna: { id: "A", sequence: "ACGU" } }],
      modelResidueNumbering: { A: [1, 2, 10, 11] },
    }));
    const rg = new BioEmu2Graph(rnaCropped.topology);
    const { names: rn, residueIdx: rr } = rnaCropped.topology;
    const o3Idx = rn.findIndex((nm, i) => nm === "O3'" && rr[i] === 1);
    const pIdx = rn.findIndex((nm, i) => nm === "P" && rr[i] === 2);
    assert.ok(o3Idx >= 0 && pIdx >= 0);
    assert.equal(rg.isNaLinkBond(o3Idx, pIdx), false);
  });
});
