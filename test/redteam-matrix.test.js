import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { DIALECTS, featuriserDialect, templatePolicyFor } from "../shared/af3/dialect.js";
import { af3BatchFromA3m } from "../shared/af3/featurise/batch.js";
import { componentStereoCentres, featuriseProtein } from "../shared/af3/featurise/featurise.js";
import { parseCcdComponent } from "../shared/af3/featurise/ccd-component.js";
import { STANDARD_COMPONENTS } from "../shared/af3/featurise/standard-components.js";
import { applyProtenixMsa, boltzChainMsa, protenixSpecies } from "../shared/af3/featurise/family-msa.js";
import { CONTACT_CLASSES } from "../shared/af3/featurise/constraints.js";
import { smilesComponent } from "../shared/chem/component.js";
import { steerTokens } from "../fold/af3/model.js";
import { buildFoldArchive, summaryConfidencesJson } from "../fold/output/fold-archive.js";
import { af3HasClashFromBatch, mol1RebuildCterminalOxygens, protenixHasClashFromBatch } from "../shared/af3/structure/postprocess.js";
import { af3ContactBins, af3ContactClasses } from "../shared/af3/featurise/contact-classes.js";
import { buildTargetFeat } from "../webgpu/af3/fold.js";
import { attentionSource } from "../webgl/esmc/tower.js";
import { ATOM_FEATURES } from "../webgl/esmfold2/atom-transformer.js";
import { foldEsmfold2 } from "../webgl/esmfold2/model/fold.js";
import { tokenBondSource } from "../webgl/esmfold2/pair-features.js";
import { af3TmScores, chainTmInfo, tmPerBinFor, tmScoreD0, tmTermsFromLogits, tokenFrameMask } from "../shared/heads/tm-score.js";
import { boltzTemplateMap, buildTemplate, gemmiMatchString, pdbSeqres, residuesFromCif } from "../fold/input/template-source.js";
import { parseCIFAtoms, parseCIFPolySeq } from "../shared/input/mmcif-atoms.js";
import { blankChainColumns, parseA3m } from "../shared/input/a3m.js";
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

for (const model of ["protenix1", "protenix2", "mol1", "opendde"]) {
  it(`${model} batch preserves stock amide-cap policy (no auto NH2 bond, honors explicit)`, () => {
    for (const explicit of [false, true]) {
      const { batch } = af3BatchFromA3m("ACX", null, {
        ...featuriserDialect(DIALECTS[model]), modifications: [{ ...NH2_CAP, chain: 0, position: 3 }],
        bonds: explicit ? [{ from: { asym: 0, residue: 2, atom: "C" }, to: { asym: 0, residue: 3, atom: "N" } }] : [],
      });
      for (const cell of [batch.tokens + 2, 2 * batch.tokens + 1]) {
        assert.equal(batch.bondMatrix?.[cell] ?? 0, explicit ? 1 : 0);
      }
    }
  });
}

describe("Round-4 redteam matrix across all 10 AF3 dialects", () => {
  it("sweeps all 10 DIALECTS with protein+RNA+SMILES+CCD+bond+modification+MSA+constraints", () => {
    assert.equal(DIALECT_NAMES.length, 10);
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
      // Constraints: Boltz-2 / Chai-1 keep exact contact indexing & thresholds, others refuse unsupported families
      const pocket = [{ kind: "contact", token1: { asym: 0, residue: 1 }, token2: { asym: 1, residue: 1 }, maxDistance: 6 }];
      if (dialect.constraintFamily === "boltz2") {
        const c = af3BatchFromA3m("ACDE:FGHI", null, { ...featuriserDialect(dialect), constraints: pocket, modelName: name });
        const n = c.batch.tokens;
        assert.equal(n, 8);
        assert.equal(c.batch.contactConditioning[0 * n + 4], CONTACT_CLASSES.CONTACT);
        assert.equal(c.batch.contactConditioning[4 * n + 0], CONTACT_CLASSES.CONTACT);
        assert.equal(c.batch.contactConditioning[1 * n + 4], CONTACT_CLASSES.UNSELECTED);
        assert.equal(c.batch.contactThreshold[0 * n + 4], 6);
        assert.equal(c.batch.contactThreshold[4 * n + 0], 6);
        assert.equal(c.batch.contactThreshold[1 * n + 4], 0);
      } else if (dialect.constraintFamily === "chai1") {
        const c = af3BatchFromA3m("ACDE:FGHI", null, { ...featuriserDialect(dialect), constraints: pocket, modelName: name });
        const n = c.batch.tokens;
        assert.equal(n, 8);
        assert.equal(c.batch.tokenDistanceRestraint[0 * n + 4], 6);
        assert.equal(c.batch.tokenDistanceRestraint[4 * n + 0], -1);
      } else {
        assert.throws(() => af3BatchFromA3m("ACDE:FGHI", null, { ...featuriserDialect(dialect), constraints: pocket, modelName: name }));
      }
    }
    // Boltz-2 contact conditioning indexes the FIRST token ([0]) of a multi-token atomized residue
    const multiContact = af3BatchFromA3m("ACDE:FGHI", null, {
      ...featuriserDialect(DIALECTS.boltz2),
      modifiedAsOneToken: false,
      modifications: [{ chain: 0, position: 2, ...ALA, code: "SEP" }],
      constraints: [{ kind: "contact", token1: { asym: 0, residue: 2 }, token2: { asym: 1, residue: 1 }, maxDistance: 7.5 }],
      modelName: "boltz2",
    }).batch;
    const modSpan = multiContact.modifiedSpans[0];
    assert.ok(modSpan.count > 1, "atomized residue must span multiple tokens");
    const firstModTok = modSpan.from;
    const chain1Res1Tok = 4 + (modSpan.count - 1);
    const nTok = multiContact.tokens;
    assert.equal(multiContact.contactConditioning[firstModTok * nTok + chain1Res1Tok], CONTACT_CLASSES.CONTACT);
    assert.equal(multiContact.contactConditioning[chain1Res1Tok * nTok + firstModTok], CONTACT_CLASSES.CONTACT);
    assert.equal(multiContact.contactThreshold[firstModTok * nTok + chain1Res1Tok], 7.5);
    assert.equal(multiContact.contactThreshold[chain1Res1Tok * nTok + firstModTok], 7.5);
    for (let k = 1; k < modSpan.count; k += 1) {
      assert.equal(multiContact.contactConditioning[(firstModTok + k) * nTok + chain1Res1Tok], CONTACT_CLASSES.UNSELECTED);
      assert.equal(multiContact.contactThreshold[(firstModTok + k) * nTok + chain1Res1Tok], 0);
    }
    const markedContacts = Array.from(multiContact.contactConditioning).filter((cls) => cls === CONTACT_CLASSES.CONTACT).length;
    assert.equal(markedContacts, 2);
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
    // Exact labelled-graph isomorphism: triangular prism vs K_{3,3} with identical components & atom-labelled edge sets
    const isoEdge = (u, au, v, av) => ({ from: { asym: 1 + u, residue: 1, atom: au }, to: { asym: 1 + v, residue: 1, atom: av } });
    const prism1 = [
      isoEdge(0, "C", 1, "N"), isoEdge(1, "C", 2, "N"), isoEdge(2, "C", 0, "N"),
      isoEdge(3, "C", 4, "N"), isoEdge(4, "C", 5, "N"), isoEdge(5, "C", 3, "N"),
      isoEdge(0, "CB", 3, "CB"), isoEdge(1, "CB", 4, "CB"), isoEdge(2, "CB", 5, "CB"),
    ];
    const k33 = [
      isoEdge(6, "C", 7, "N"), isoEdge(7, "C", 8, "N"), isoEdge(8, "C", 9, "N"),
      isoEdge(9, "C", 10, "N"), isoEdge(10, "C", 11, "N"), isoEdge(11, "C", 6, "N"),
      isoEdge(6, "CB", 9, "CB"), isoEdge(7, "CB", 10, "CB"), isoEdge(8, "CB", 11, "CB"),
    ];
    // Genuinely vertex-permuted copy of triangular prism (0..5 -> [4,1,5,2,0,3] + 12 = [16,13,17,14,12,15])
    // with reversed bond directionality and scrambled edge order must share entityId with prism1
    const prism2 = [
      isoEdge(15, "CB", 17, "CB"), isoEdge(13, "N", 16, "C"), isoEdge(12, "N", 14, "C"),
      isoEdge(17, "N", 13, "C"), isoEdge(14, "CB", 16, "CB"), isoEdge(15, "N", 12, "C"),
      isoEdge(16, "N", 17, "C"), isoEdge(12, "CB", 13, "CB"), isoEdge(14, "N", 15, "C"),
    ];
    const iso = featuriseProtein("AC", {
      ...rf3,
      ligands: Array.from({ length: 18 }, () => mkLig("LX1")),
      bonds: [...prism1, ...k33, ...prism2],
    });
    const tPrism1 = 2;
    const tK33 = 2 + 6 * ALA.atoms.length;
    const tPrism2 = 2 + 12 * ALA.atoms.length;
    assert.notEqual(iso.entityId[tPrism1], iso.entityId[tK33], "triangular prism and K_{3,3} must have distinct entityIds");
    assert.equal(iso.entityId[tPrism1], iso.entityId[tPrism2], "isomorphic permuted prism must share entityId");
    assert.notEqual(iso.symId[tPrism1], iso.symId[tPrism2]);
    // Intra-ligand declared bond (a === c) must distinguish merged units ([2, 3]) and still match when isomorphic
    const dimA = mergeLig(ALA, ALA);
    const intraDiff = featuriseProtein("AC", {
      ...rf3,
      ligands: [dimA, l2, dimA, l4],
      bonds: [
        { from: { asym: 1, residue: 1, atom: "C" }, to: { asym: 2, residue: 1, atom: "N" } },
        { from: { asym: 3, residue: 1, atom: "C" }, to: { asym: 4, residue: 1, atom: "N" } },
        { from: { asym: 3, residue: 1, atom: "CB" }, to: { asym: 3, residue: 2, atom: "CB" } },
      ],
    });
    const u1Start = 2;
    const u2Start = 2 + dimA.atoms.length + l2.atoms.length;
    assert.deepEqual([intraDiff.entityId[u1Start], intraDiff.entityId[u2Start]], [2, 3]);
    const intraSame = featuriseProtein("AC", {
      ...rf3,
      ligands: [dimA, l2, l4, dimA],
      bonds: [
        { from: { asym: 1, residue: 1, atom: "C" }, to: { asym: 2, residue: 1, atom: "N" } },
        { from: { asym: 1, residue: 1, atom: "CB" }, to: { asym: 1, residue: 2, atom: "CB" } },
        { from: { asym: 4, residue: 1, atom: "C" }, to: { asym: 3, residue: 1, atom: "N" } },
        { from: { asym: 4, residue: 2, atom: "CB" }, to: { asym: 4, residue: 1, atom: "CB" } },
      ],
    });
    assert.deepEqual([intraSame.entityId[u1Start], intraSame.entityId[u2Start]], [2, 2]);
    assert.notEqual(intraSame.symId[u1Start], intraSame.symId[u2Start]);
    // Single-chain ligand with intra-chain CB-CB bond is also a distinct entity from an unbonded copy
    const intraSingle = featuriseProtein("AC", {
      ...rf3,
      ligands: [dimA, dimA],
      bonds: [{ from: { asym: 2, residue: 1, atom: "CB" }, to: { asym: 2, residue: 2, atom: "CB" } }],
    });
    assert.deepEqual([intraSingle.entityId[2], intraSingle.entityId[2 + dimA.atoms.length]], [2, 3]);
    // Single vs double covalent ligand links (bond.linkOrder) must produce distinct RF3 entityIds
    const linkOrderDiff = featuriseProtein("ACDE", {
      ...rf3,
      ligands: [l1, l2, l3, l4],
      bonds: [
        { from: { asym: 1, residue: 1, atom: "C" }, to: { asym: 2, residue: 1, atom: "N" }, linkOrder: 1 },
        { from: { asym: 3, residue: 1, atom: "C" }, to: { asym: 4, residue: 1, atom: "N" }, linkOrder: 2 },
      ],
    });
    assert.notEqual(linkOrderDiff.entityId[s1], linkOrderDiff.entityId[s3]);
    const linkOrderSame = featuriseProtein("ACDE", {
      ...rf3,
      ligands: [l1, l2, l4, l3],
      bonds: [
        { from: { asym: 1, residue: 1, atom: "C" }, to: { asym: 2, residue: 1, atom: "N" }, linkOrder: 2 },
        { from: { asym: 4, residue: 1, atom: "C" }, to: { asym: 3, residue: 1, atom: "N" }, linkOrder: 2 },
      ],
    });
    assert.equal(linkOrderSame.entityId[s1], linkOrderSame.entityId[s3]);
    assert.notEqual(linkOrderSame.symId[s1], linkOrderSame.symId[s3]);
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
    // OpenBind-0 adjacent atomized mods with explicit C1-N2 bond must keep both directed backbone entries (1, 1)
    const ob0Adj = featuriseProtein("ACD", {
      ...ob0,
      modifications: [
        { chain: 0, position: 1, ...ALA, code: "MD1" },
        { chain: 0, position: 2, ...ALA, code: "MD2" },
      ],
      bonds: [{ from: { asym: 0, residue: 1, atom: "C" }, to: { asym: 0, residue: 2, atom: "N" } }],
    });
    const cTok = ob0Adj.modifiedSpans[0].from + ob0Adj.modifiedSpans[0].atoms.findIndex((x) => x.name === "C");
    const nTok = ob0Adj.modifiedSpans[1].from + ob0Adj.modifiedSpans[1].atoms.findIndex((x) => x.name === "N");
    assert.equal(ob0Adj.bondMatrix[cTok * ob0Adj.tokens + nTok], 1);
    assert.equal(ob0Adj.bondMatrix[nTok * ob0Adj.tokens + cTok], 1);
    // Protenix/Mol1/OpenDDE refuse explicit non-backbone adjacent polymer bond and do not auto-link terminal NH2
    for (const d of ["protenix1", "protenix2", "mol1", "opendde"]) {
      const f = featuriserDialect(DIALECTS[d]);
      assert.throws(() => featuriseProtein("ACDE", { ...f,
        bonds: [{ from: { asym: 0, residue: 1, atom: "CA" }, to: { asym: 0, residue: 2, atom: "CB" } }] }), /adjacent polymer/);
      const nh2 = featuriseProtein("ACX", { ...f, modifications: [{ chain: 0, position: 3, ...NH2_CAP }] });
      assert.equal(nh2.bondMatrix?.[nh2.tokens + 2] ?? 0, 0);
      const explicit = featuriseProtein("ACX", { ...f, modifications: [{ chain: 0, position: 3, ...NH2_CAP, type: "NON-POLYMER" }],
        bonds: [{ from: { asym: 0, residue: 2, atom: "C" }, to: { asym: 0, residue: 3, atom: "N" } }] });
      assert.equal(explicit.bondMatrix[explicit.tokens + 2], 1);
    }
    // Boltz-2 / IntelliFold-2 paired MSA with 4096+4095 all-gap rows preserves terminal hit & exact row counts
    const gapRows = (n) => Array.from({ length: n }, (_, i) => `>g${i}\n----`).join("\n");
    const pairedA = [">q\nACDE", gapRows(4096), ">mid\nACDF", gapRows(4095), ">term\nACDG"].join("\n") + "\n";
    const pairedB = [">q\nFGHI", gapRows(4096), ">mid\n----", gapRows(4095), ">term\nFGHK"].join("\n") + "\n";
    const mBoltzA = boltzChainMsa(pairedA, ">q\nACDE\n", 8192);
    const mBoltzB = boltzChainMsa(pairedB, ">q\nFGHI\n", 8192);
    assert.deepEqual(mBoltzA.map((r) => r.key), [0, 4097, 8193]);
    assert.deepEqual(mBoltzB.map((r) => r.key), [0, 8193]);
    for (const model of ["boltz2", "intellifold2"]) {
      const aligned = {
        perChain: {
          paired: [pairedA, pairedB],
          unpaired: [">q\nACDE\n", ">q\nFGHI\n"],
        },
      };
      const { batch } = af3BatchFromA3m("ACDE:FGHI", aligned, { ...featuriserDialect(DIALECTS[model]), modelName: model });
      assert.equal(batch.sequences, 5, `${model} keeps all 5 rows (query, paired q, paired terminal hit, 2 unpaired)`);
      // Row 2 is the species-paired terminal hit at original paired index 8193: ACDG (G=7) | FGHK (K=11)
      assert.equal(batch.msa[2 * batch.tokens + 3], 7, `${model} preserves terminal hit on chain A`);
      assert.equal(batch.msa[2 * batch.tokens + 7], 11, `${model} preserves terminal hit on chain B`);
      if (model === "boltz2") {
        assert.deepEqual(Array.from(batch.msaPaired.subarray(2 * batch.tokens, 3 * batch.tokens)), [1, 1, 1, 1, 1, 1, 1, 1]);
      }
    }
    // Insertion-only paired A3M placeholders (--a--) must not consume maxSeqs budget or drop the terminal hit
    const insRows = (n) => Array.from({ length: n }, (_, i) => `>ins${i}\n--${String.fromCharCode(97 + (i % 26))}--`).join("\n");
    const insPairedA = [">q\nACDE", insRows(8192), ">term\nACDG"].join("\n") + "\n";
    const insPairedB = [">q\nFGHI", insRows(8192), ">term\nFGHK"].join("\n") + "\n";
    assert.deepEqual(boltzChainMsa(insPairedA, ">q\nACDE\n", 8192).map((r) => r.key), [0, 8193]);
    assert.deepEqual(boltzChainMsa(insPairedB, ">q\nFGHI\n", 8192).map((r) => r.key), [0, 8193]);
    const insBatch = af3BatchFromA3m("ACDE:FGHI", {
      perChain: { paired: [insPairedA, insPairedB], unpaired: [">q\nACDE\n", ">q\nFGHI\n"] },
    }, { ...featuriserDialect(DIALECTS.boltz2), modelName: "boltz2" }).batch;
    assert.equal(insBatch.msa[2 * insBatch.tokens + 3], 7);
    assert.equal(insBatch.msa[2 * insBatch.tokens + 7], 11);
    assert.deepEqual(Array.from(insBatch.msaPaired.subarray(2 * insBatch.tokens, 3 * insBatch.tokens)), [1, 1, 1, 1, 1, 1, 1, 1]);
    // Unpaired insertion-only row (--a--) must not displace a valid hit (ACDG) under maxSeqs=2
    const unIns = ">q\nACDE\n>ins\n--a--\n>h1\nACDG\n";
    for (const pairedIn of ["", ">q\nACDE\n"]) {
      const kept = boltzChainMsa(pairedIn, unIns, 2);
      assert.equal(kept.length, 2);
      assert.deepEqual(kept[1].tokens, [0, 4, 3, 7]);
    }
    // IntelliFold-2 honors maxSeqs=16384 (>8192 non-gap paired rows) while Boltz-2 caps at 8192
    const aa = "ACDEFGHIKLMNPQRSTVWY";
    const densePaired = Array.from({ length: 8200 }, (_, i) => {
      const s = aa[Math.floor(i / 8000) % 20] + aa[Math.floor(i / 400) % 20] + aa[Math.floor(i / 20) % 20] + aa[i % 20];
      return `>p${i}\n${s}`;
    }).join("\n") + "\n";
    assert.equal(boltzChainMsa(densePaired, "", 8192).length, 8192);
    assert.equal(boltzChainMsa(densePaired, "", 16384).length, 8200);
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
    // Polymer MSE + free SEP sharing auth_asym_id keeps sequence "M" (both with and without _entity_poly_seq)
    const mseWithFreeSep = mkCif([[1, 1, "MSE"]], [
      ...bbRows(1, "HETATM", "MSE", 1, 1, 0),
      "HETATM 4 N . SEP B 2 . ? 10 0 0 1 101 SEP A N",
      "HETATM 5 CA . SEP B 2 . ? 11.4 0 0 1 101 SEP A CA",
      "HETATM 6 C . SEP B 2 . ? 12.5 1 0 1 101 SEP A C",
    ]);
    assert.equal(residuesFromCif(mseWithFreeSep, "A").sequence, "M");
    assert.deepEqual(residuesFromCif(mseWithFreeSep, "A").residues.map((r) => r.resName), ["MSE"]);
    const mseNoPolySeq = [
      "data_mse_free_sep", "loop_", "_atom_site.group_PDB", "_atom_site.id", "_atom_site.label_atom_id",
      "_atom_site.label_alt_id", "_atom_site.label_comp_id", "_atom_site.label_asym_id", "_atom_site.label_entity_id",
      "_atom_site.label_seq_id", "_atom_site.pdbx_PDB_ins_code", "_atom_site.Cartn_x", "_atom_site.Cartn_y",
      "_atom_site.Cartn_z", "_atom_site.occupancy", "_atom_site.auth_seq_id", "_atom_site.auth_comp_id",
      "_atom_site.auth_asym_id", "_atom_site.auth_atom_id",
      ...bbRows(1, "HETATM", "MSE", 1, 1, 0),
      "HETATM 4 N . SEP B 2 . ? 10 0 0 1 101 SEP A N",
      "HETATM 5 CA . SEP B 2 . ? 11.4 0 0 1 101 SEP A CA",
      "HETATM 6 C . SEP B 2 . ? 12.5 1 0 1 101 SEP A C",
    ].join("\n");
    assert.equal(residuesFromCif(mseNoPolySeq, "A").sequence, "M");
    // Unlabelled polymer MSE (label_seq_id='.') with quoted _entity_poly_seq entity '1' keeps AMV and excludes free SEP
    const quotedUnlabelledMse = mkCif([["'1'", "'1'", "'ALA'"], ["\"1\"", "\"2\"", "\"MSE\""], ["'1'", 3, "VAL"]], [
      ...bbRows(1, "ATOM", "ALA", 1, 1, 0),
      "HETATM 4 N . MSE A 1 . ? 4 0 0 1 2 MSE A N",
      "HETATM 5 CA . MSE A 1 . ? 5.4 0 0 1 2 MSE A CA",
      "HETATM 6 C . MSE A 1 . ? 6.5 1 0 1 2 MSE A C",
      ...bbRows(7, "ATOM", "VAL", 1, 3, 8),
      "HETATM 10 N . SEP B 2 . ? 20 0 0 1 101 SEP A N",
      "HETATM 11 CA . SEP B 2 . ? 21.4 0 0 1 101 SEP A CA",
      "HETATM 12 C . SEP B 2 . ? 22.5 1 0 1 101 SEP A C",
    ]);
    assert.deepEqual(parseCIFPolySeq(quotedUnlabelledMse).get("1"), [[1, "ALA"], [2, "MSE"], [3, "VAL"]]);
    const amvRes = residuesFromCif(quotedUnlabelledMse, "A");
    assert.equal(amvRes.sequence, "AMV");
    assert.deepEqual(amvRes.residues.map((r) => r.resName), ["ALA", "MSE", "VAL"]);
    // Unlabelled polymer HETATM (SEP label_seq_id='.') preserves wholeSequence reconstruction and explicit AF3 mapping
    const unlabelledSepGap = mkCif([[1, 1, "ALA"], [1, 2, "SEP"], [1, 3, "GLY"], [1, 4, "VAL"]], [
      ...bbRows(1, "ATOM", "ALA", 1, 1, 0),
      "HETATM 4 N . SEP A 1 . ? 4 0 0 1 2 SEP A N",
      "HETATM 5 CA . SEP A 1 . ? 5.4 0 0 1 2 SEP A CA",
      "HETATM 6 C . SEP A 1 . ? 6.5 1 0 1 2 SEP A C",
      ...bbRows(7, "ATOM", "VAL", 1, 4, 12),
    ]);
    const af3Policy = templatePolicyFor(DIALECTS.alphafold3);
    const asgvRes = residuesFromCif(unlabelledSepGap, "A", af3Policy);
    assert.equal(asgvRes.sequence, "ASGV");
    assert.deepEqual(asgvRes.residues.map((r) => r.labelSeq), [1, 2, 3, 4]);
    const asgvBuilt = buildTemplate({
      text: unlabelledSepGap, chain: "A", query: "ASGV", tokens: 4, policy: af3Policy,
      mapping: [[0, 0], [1, 1], [2, 2], [3, 3]],
    });
    assert.deepEqual(Array.from(asgvBuilt.slot.aatype), [0, 15, 7, 19]);
    // Consecutive unlabelled polymer HETATMs across unresolved gap AND out-of-order atom rows both resolve unambiguously
    const astgvCif = mkCif([[1, 1, "ALA"], [1, 2, "SEP"], [1, 3, "TPO"], [1, 4, "GLY"], [1, 5, "VAL"]], [
      ...bbRows(1, "ATOM", "ALA", 1, 1, 0),
      "HETATM 4 N . SEP A 1 . ? 4 0 0 1 2 SEP A N",
      "HETATM 5 CA . SEP A 1 . ? 5.4 0 0 1 2 SEP A CA",
      "HETATM 6 C . SEP A 1 . ? 6.5 1 0 1 2 SEP A C",
      "HETATM 7 N . TPO A 1 . ? 8 0 0 1 3 TPO A N",
      "HETATM 8 CA . TPO A 1 . ? 9.4 0 0 1 3 TPO A CA",
      "HETATM 9 C . TPO A 1 . ? 10.5 1 0 1 3 TPO A C",
      ...bbRows(10, "ATOM", "VAL", 1, 5, 16),
    ]);
    const astgvRes = residuesFromCif(astgvCif, "A", af3Policy);
    assert.equal(astgvRes.sequence, "ASTGV");
    assert.deepEqual(astgvRes.residues.map((r) => r.labelSeq), [1, 2, 3, 4, 5]);
    const astgvBuilt = buildTemplate({
      text: astgvCif, chain: "A", query: "ASTGV", tokens: 5, policy: af3Policy,
      mapping: [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
    });
    assert.deepEqual(Array.from(astgvBuilt.slot.aatype), [0, 15, 16, 7, 19]);
    const reorderedSepCif = mkCif([[1, 1, "ALA"], [1, 2, "SEP"], [1, 3, "GLY"], [1, 4, "VAL"]], [
      ...bbRows(1, "ATOM", "ALA", 1, 1, 0),
      ...bbRows(7, "ATOM", "VAL", 1, 4, 12),
      "HETATM 4 N . SEP A 1 . ? 4 0 0 1 2 SEP A N",
      "HETATM 5 CA . SEP A 1 . ? 5.4 0 0 1 2 SEP A CA",
      "HETATM 6 C . SEP A 1 . ? 6.5 1 0 1 2 SEP A C",
    ]);
    const reorderedRes = residuesFromCif(reorderedSepCif, "A", af3Policy);
    assert.equal(reorderedRes.sequence, "ASGV");
    assert.deepEqual(reorderedRes.residues.map((r) => r.labelSeq), [1, 2, 3, 4]);
    const reorderedBuilt = buildTemplate({
      text: reorderedSepCif, chain: "A", query: "ASGV", tokens: 4, policy: af3Policy,
      mapping: [[0, 0], [1, 1], [2, 2], [3, 3]],
    });
    assert.deepEqual(Array.from(reorderedBuilt.slot.aatype), [0, 15, 7, 19]);
    // O(N + M) uniqueSubseq: ambiguous ALA×28 MET×2 vs observed ALA×14 MSE (all label_seq_id='.') resolves in < 50 ms
    const ambPoly = [...Array.from({ length: 28 }, (_, k) => [1, k + 1, "ALA"]), [1, 29, "MET"], [1, 30, "MET"]];
    const mkUnlabelled = (id0, grp, comp, authSeq, x0) => [
      `${grp} ${id0} N . ${comp} A 1 . ? ${x0} 0 0 1 ${authSeq} ${comp} A N`,
      `${grp} ${id0 + 1} CA . ${comp} A 1 . ? ${x0 + 1.4} 0 0 1 ${authSeq} ${comp} A CA`,
      `${grp} ${id0 + 2} C . ${comp} A 1 . ? ${x0 + 2.5} 1 0 1 ${authSeq} ${comp} A C`,
    ];
    const ambRows = [
      ...Array.from({ length: 14 }, (_, k) => mkUnlabelled(k * 3 + 1, "ATOM", "ALA", k + 1, k * 4)).flat(),
      ...mkUnlabelled(43, "HETATM", "MSE", 15, 56),
    ];
    const ambT0 = performance.now();
    const ambRes = residuesFromCif(mkCif(ambPoly, ambRows), "A", af3Policy);
    const ambElapsed = performance.now() - ambT0;
    assert.ok(ambElapsed < 50, `ambiguous subsequence took ${ambElapsed.toFixed(1)} ms`);
    assert.equal(ambRes.sequence, `${"A".repeat(14)}M`);
    assert.ok(ambRes.residues.every((r) => !Number.isInteger(r.labelSeq)));
    // Pass 2 unique subsequence when Pass 1 cannot disambiguate (repeated ALA across unresolved GLY gap)
    const uniqGapRes = residuesFromCif(mkCif([[1, 1, "ALA"], [1, 2, "GLY"], [1, 3, "ALA"]], [
      ...mkUnlabelled(1, "ATOM", "ALA", 1, 0), ...mkUnlabelled(4, "ATOM", "ALA", 3, 8),
    ]), "A", af3Policy);
    assert.deepEqual(uniqGapRes.residues.map((r) => r.labelSeq), [1, 2, 3]);
    // Unlabelled MET template (no label_seq_id column) + free SEP excludes free SEP and preserves Chai-1 coverage
    const unlabelledMetFreeSep = [
      "data_unlabelled_met_sep", "loop_", "_atom_site.group_PDB", "_atom_site.id", "_atom_site.label_atom_id",
      "_atom_site.label_comp_id", "_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
      "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.occupancy",
      "ATOM 1 N MET A 1 0.0 1.0 0.0 1.0",
      "ATOM 2 CA MET A 1 0.0 0.0 0.0 1.0",
      "ATOM 3 C MET A 1 1.0 0.0 0.0 1.0",
      "ATOM 4 CB MET A 1 0.0 -1.0 1.0 1.0",
      "HETATM 5 N SEP A 101 10.0 1.0 0.0 1.0",
      "HETATM 6 CA SEP A 101 10.0 0.0 0.0 1.0",
      "HETATM 7 C SEP A 101 11.0 0.0 0.0 1.0",
    ].join("\n");
    assert.equal(residuesFromCif(unlabelledMetFreeSep, "A").sequence, "M");
    const chaiUnlabelled = buildTemplate({
      text: unlabelledMetFreeSep, chain: "A", query: "M", tokens: 1, policy: templatePolicyFor(DIALECTS.chai1),
    });
    assert.notEqual(chaiUnlabelled, null);
    assert.equal(chaiUnlabelled.coverage.residues, 1);
    assert.equal(chaiUnlabelled.coverage.of, 1);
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
    // Wrapped multiline, quoted, semicolon-delimited, blank-line, and comment-interspersed mmCIF _atom_site keeps all 6 atoms
    const wrappedCif = [
      "data_wrapped",
      "loop_",
      "_atom_site.group_PDB",
      "_atom_site.id",
      "_atom_site.label_atom_id",
      "_atom_site.label_comp_id",
      "_atom_site.label_asym_id",
      "_atom_site.label_entity_id",
      "_atom_site.label_seq_id",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "_atom_site.auth_asym_id",
      "_atom_site.auth_seq_id",
      "ATOM 1 N ALA A 1 1 0.0 0.0 0.0 A 1",
      "# comment inside _atom_site loop",
      "ATOM 2 CA ALA A 1 1 1.0 0.0 0.0 A 1",
      "",
      "ATOM 3 C ALA A",
      "1 1 2.0 0.0 0.0 A 1",
      "ATOM 4",
      "'O5''",
      "GLY A 1 2 3.0 0.0 0.0 A 2",
      "ATOM 5",
      ";",
      "CA",
      ";",
      "GLY A 1 2 4.0 0.0 0.0 A 2",
      "ATOM 6 \"OXT\" GLY A 1 2",
      "# mid-record comment",
      "5.0 0.0 0.0 A 2",
      "_cell.length_a 10.0",
    ].join("\n");
    const parsed6 = parseCIFAtoms(wrappedCif);
    assert.equal(parsed6.length, 6);
    assert.deepEqual(parsed6.map((a) => a.name), ["N", "CA", "C", "O5'", "CA", "OXT"]);
    assert.deepEqual(parsed6.map((a) => a.x), [0, 1, 2, 3, 4, 5]);
    assert.deepEqual(parsed6.map((a) => a.resSeq), [1, 1, 1, 2, 2, 2]);
  });

  it("hardens AF2 blankChainColumns and makeA3mFeatures option validation", () => {
    const wrapped = ["#10,4\t1,1", ">q", "AAAA", "CCCC", ">h1", "AAaAA", "GGGG"].join("\r\n");
    const out = blankChainColumns(wrapped, ["AAAA", "CCCC"], [false, true]).split("\r\n");
    assert.equal(out[0], "#10,4\t1,1");
    assert.equal(out[2], "AAAA");
    assert.equal(out[3], "CCCC");
    assert.equal(out[5], "AAaAA");
    assert.equal(out[6], "----");
    // Leading-space headers and comments match parseA3m trimming and column accounting
    const spaced = ">q\nAAAA\n>hit1\nCCCC\n >H2\nDDDD\n  #comment\n";
    const spacedOut = blankChainColumns(spaced, ["AA", "AA"], [false, true]);
    assert.equal(spacedOut, ">q\nAAAA\n>hit1\nCC--\n >H2\nDD--\n  #comment\n");
    assert.deepEqual(parseA3m(spacedOut).sequences, ["AAAA", "CC--", "DD--"]);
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
    const explicit = featuriseProtein("AXA", { atomizedBackboneBonds: "protein", declaredPolymerBonds: "all", terminalAtoms: false,
      modifications: [{ chain: 0, position: 2, ...ALA, code: "MOD" }],
      bonds: [{ from: { asym: 0, residue: 1, atom: "CA" }, to: { asym: 0, residue: 2, atom: "CB" } }] });
    const nSlot = ALA.atoms.findIndex((a) => a.name === "N");
    const cbSlot = ALA.atoms.findIndex((a) => a.name === "CB");
    assert.equal(explicit.bondMatrix[0 * explicit.tokens + (1 + nSlot)], 0);
    assert.equal(explicit.bondMatrix[0 * explicit.tokens + (1 + cbSlot)], 1);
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

describe("Round-7 stock-parity contracts (AF3, Protenix v1/v2, Mol-1, ESMFold2)", () => {
  it("keeps unregistered custom saccharide O1 while dropping registered glycan O1", () => {
    const mkSugar = (code) => parseCcdComponent([
      `data_${code}`, `_chem_comp.id ${code}`, `_chem_comp.type D-SACCHARIDE`,
      "loop_", "_chem_comp_atom.atom_id", "_chem_comp_atom.type_symbol", "_chem_comp_atom.charge",
      "_chem_comp_atom.pdbx_leaving_atom_flag", "_chem_comp_atom.pdbx_model_Cartn_x_ideal",
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal", "_chem_comp_atom.pdbx_model_Cartn_z_ideal",
      "C1 C 0 N 0 0 0", "O1 O 0 Y 1.4 0 0", "C2 C 0 N -1.4 0 0",
      "loop_", "_chem_comp_bond.atom_id_1", "_chem_comp_bond.atom_id_2", "_chem_comp_bond.value_order",
      "C1 O1 SING", "C1 C2 SING",
    ].join("\n"));
    for (const [code, glycan, wantTokens] of [["NAG", true, 5], ["ZZSUGAR", false, 6]]) {
      const lig = mkSugar(code);
      assert.equal(lig.glycan, glycan);
      const b = featuriseProtein("AAA", {
        ...featuriserDialect(DIALECTS.alphafold3),
        ligands: [lig],
        bonds: [{ from: { asym: 0, residue: 2, atom: "CB" }, to: { asym: 1, residue: 1, atom: "C1" } }],
      });
      assert.equal(b.tokens, wantTokens, `${code} linked token count`);
    }
  });

  it("matches stock AF3/Protenix/Mol-1 confidence summaries, clashes, frames, targetFeat mask, and contact bins", async () => {
    // Float32 collinearity threshold in tokenFrameMask matches stock AF3 across degenerate & boundary triples
    const frameCases = [
      [[0, 0, 0], [0]], [[0, 0, 0, 1, 0, 0], [0, 0]], [[0, 0, 0, 1, 0, 0, 2, 0, 0], [0, 0, 0]],
      [[0, 0, 0, 1, 0, 0, 0, 1, 0], [1, 1, 1]],
      [[0, 0, 0, 1, 0, 0, 0.9063000082969666, 0.4226349890232086, 0], [0, 1, 1]], // float32 vs float64 25-deg boundary
    ];
    for (const [pos, want] of frameCases) {
      const n = want.length, one = Array(n).fill(1);
      assert.deepEqual(Array.from(tokenFrameMask({ tokens: n, dense: 1, refMask: one, refPos: Float32Array.from(pos),
        isLigand: one, asymId: one, residueIndex: one })), want);
    }
    // buildTargetFeat uses predDenseAtomMask (not refMask) for atom_mask aggregation
    const z = (n) => new Float32Array(n), g = { count: 3, indices: [0, 1, 2], mask: [1, 1, 0] };
    const blk = { maskAtomActPerBlock: false, chainedAtomLayerNorm: false, keyMaskedAtomAttention: false, diffusionNoResidual: false,
      ffwTransition1: z(4), ffwTransition2: z(2) };
    for (const k of ["qProjection", "kProjection", "vProjection", "gatingQuery", "Transition2", "AdaptiveZeroCondWeights",
      "AdaptiveZeroCondBias", "ffwAdaptiveZeroCondWeights", "ffwAdaptiveZeroCondBias"]) blk[k] = z(1);
    for (const p of ["ffw", "q", "k"]) for (const s of ["SingleCondLayerNormScale", "SingleCondScaleWeights", "SingleCondScaleBias", "SingleCondBias"]) blk[p + s] = z(1);
    const enc = { channels: 1, pairChannels: 1, perTokenChannels: 384, dimension: 1, heads: 1, pairNormPerBlock: false, blocks: [blk],
      projectAtomFeaturesForAggr: z(384).fill(1), embedPairOffsets: z(3) };
    for (const k of ["singleToPairCondRow", "singleToPairCondCol", "embedPairDistances", "embedPairOffsetsValid",
      "pairMlp1", "pairMlp2", "pairMlp3", "pairInputLayerNormScale", "pairLogitsProjection"]) enc[k] = z(1);
    const ref = { channels: 1, embedRefPos: z(3), embedRefMask: [2], embedRefCharge: z(1), embedRefElement: z(128), embedRefAtomName: z(256) };
    for (const [rm, want] of [[[1, 1, 0], 2], [[1, 0, 0], 1]]) {
      const v = await buildTargetFeat({
        tokens: 1, dense: 3, shape: { tokens: 1, dense: 3, subsets: 1, queries: 3, keys: 3 },
        refPos: z(9), refMask: rm, predDenseAtomMask: [1, 1, 0], refElement: [6, 8, 0], refAtomNameChars: z(12),
        refSpaceUid: z(3), refCharge: z(3), aatype: [0], deletionMean: [0], profile: z(31),
        tokenAtomsToQueries: g, queriesToKeys: g, queriesToTokenAtoms: g,
      }, { reference: ref, encoder: enc, dialect: DIALECTS.alphafold3 });
      assert.equal(v[63], want);
    }
    // AF3 vs Protenix/Mol-1 summary_confidences.json across monomer, clashing dimer, and non-clashing dimer
    const mkPdb = (rows) => rows.map(([c, x], i) =>
      `ATOM  ${String(i + 1).padStart(5)}  P    DA ${c}   1    ${x.toFixed(3).padStart(8)}   0.000   0.000  1.00 80.00           P`).join("\n") + "\nEND\n";
    const summaryCases = [
      ["AlphaFold 3", [["A", 0]], [0.7], 0.7, null, 0, 0, 0.7],
      ["AlphaFold 3", [["A", 0], ["B", 0.5]], [0.7, 0.8, 0.8, 0.7], 0.75, 0.8, 1, 0, -99.21],
      ["AlphaFold 3", [["A", 0], ["B", 20]], [0.7, 0.8, 0.8, 0.7], 0.75, 0.8, 0, 0, 0.79],
      ["Protenix 2", [["A", 0]], [0.85], 0.85, 0, 0, 0, 0.17],
      ["Protenix", [["A", 0], ["B", 0.5]], [0.7, 0.8, 0.8, 0.7], 0.75, 0.8, 1, 0, -99.21],
      ["Mol-1", [["A", 0], ["B", 20]], [0.7, 0.8, 0.8, 0.7], 0.75, 0.8, 0, 0, 0.79],
    ];
    for (const [model, rows, terms, ptm, iptm, clash, dis, rank] of summaryCases) {
      const n = rows.length;
      const sc = af3TmScores({ tmAdjusted: terms, tmInterface: terms, tokens: n,
        asymId: [1, 2].slice(0, n), seqMask: Array(n).fill(1), frame: Array(n).fill(1) });
      const files = buildFoldArchive({
        stem: "t", model, settings: { seed: 1 }, entities: [{ type: "dna", value: "A", copies: n }],
        prediction: { pdb: mkPdb(rows), chainLengths: Array(n).fill(1),
          confidence: { ...sc, plddt: Array(n).fill(80), predictedAlignedError: new Float32Array(n * n) } },
      });
      const s = JSON.parse(files.get("t_summary_confidences_0.json"));
      assert.equal(s.ptm, ptm, `${model} ptm`);
      assert.equal(s.iptm, iptm, `${model} iptm`);
      assert.equal(s.has_clash, clash, `${model} has_clash`);
      assert.equal(s.fraction_disordered, dis, `${model} fraction_disordered`);
      assert.ok(Math.abs(s.ranking_score - rank) < 1e-4, `${model} ranking_score ${s.ranking_score} != ${rank}`);
      if (model === "AlphaFold 3" || n > 1) assert.equal(s.chain_pair_iptm.length, n);
    }
    // Batch-level AF3 & Protenix clash detectors + Mol-1 C-terminal O/OXT rebuild + uniform 8A Protenix contact cutoffs
    const dimer = featuriseProtein("AA:AA", featuriserDialect(DIALECTS.protenix2));
    const close = new Float32Array(dimer.tokens * 24 * 3);
    assert.equal(af3HasClashFromBatch(dimer, close), true);
    assert.equal(protenixHasClashFromBatch(dimer, close), true);
    const far = Float32Array.from(dimer.refPos, (v, i) => (Math.floor(i / (24 * 3)) >= 2 && i % 3 === 0 ? v + 50 : v));
    assert.equal(af3HasClashFromBatch(dimer, far), false);
    assert.equal(protenixHasClashFromBatch(dimer, far), false);
    const mono = featuriseProtein("AA", featuriserDialect(DIALECTS.mol1));
    const coords = Float32Array.from(mono.refPos);
    // Corrupt C-terminal OXT on residue 1 and verify mol1RebuildCterminalOxygens reflects O across C->CA
    const base = 1 * 24 * 3;
    coords[base + 5 * 3] = -99;
    const fixed = mol1RebuildCterminalOxygens(mono, coords);
    const dist = (arr, a, b) => Math.hypot(arr[base + a * 3] - arr[base + b * 3],
      arr[base + a * 3 + 1] - arr[base + b * 3 + 1], arr[base + a * 3 + 2] - arr[base + b * 3 + 2]);
    assert.ok(Math.abs(dist(fixed, 2, 5) - dist(fixed, 2, 3)) < 1e-4 && fixed[base + 5 * 3] !== -99);
    // Protenix uniform 8A contact bins vs AF3 pair-dependent thresholds (ligand-ligand 5A < 8A)
    const breaks = Float32Array.from({ length: 63 }, (_, i) => 2.3125 + i * 0.3125);
    const mixed = featuriseProtein("AA", { ...featuriserDialect(DIALECTS.protenix2), ligands: [SMILES_LIG] });
    const cls = af3ContactClasses(mixed, mixed.tokens);
    const af3Bins = af3ContactBins(cls, mixed.tokens, breaks);
    const pxBins = af3ContactBins(cls, mixed.tokens, breaks, 8.0);
    const ligPair = 2 * mixed.tokens + 3;
    assert.ok(pxBins[ligPair] > af3Bins[ligPair] && pxBins.every((v) => v === pxBins[0]));
    // Sampler spread order: caller schedule/sampler overrides defaults & dialect sampler on both WebGPU and WebGL2
    const wgpuFold = readFileSync(new URL("../webgpu/af3/fold.js", import.meta.url), "utf8");
    assert.match(wgpuFold, /\.\.\.DIFFUSION_DEFAULTS,\s*\.\.\.\(options\.schedule \?\? \{\}\)/);
    const wglFold = readFileSync(new URL("../webgl/af3/model/fold.js", import.meta.url), "utf8");
    assert.match(wglFold, /\.\.\.\(weights\.dialect\?\.sampler \?\? \{\}\),\s*\.\.\.\(call\.sampler \?\? \{\}\)/);
  });

  it("matches stock Protenix v1/v2/Mol-1 input features across bonded standard CCD, species pairing, MSE, conformers, NME, and ligand-only", () => {
    const CYS = parseCcdComponent(STANDARD_COMPONENTS.CYS);
    const MET = parseCcdComponent(STANDARD_COMPONENTS.MET);
    const MSE = { ...MET, code: "MSE", parent: "MET", oneLetter: "M",
      atoms: MET.atoms.map((a) => (a.name === "SD" ? { ...a, name: "SE", element: 34 } : a)) };
    const NME = {
      code: "NME", parent: null, glycan: false, oneLetter: null,
      atoms: [{ name: "N", element: 7, charge: 0, leaving: false, stereo: false, x: 0, y: 0, z: 0 },
              { name: "C", element: 6, charge: 0, leaving: false, stereo: false, x: 1.45, y: 0, z: 0 }],
      bonds: [[0, 1]], graph: { names: ["N", "C"], elements: [7, 6], leaving: [false, false], bonds: [[0, 1]] },
    };
    assert.equal(protenixSpecies("sp|P12345|TEST_HUMAN desc"), "HUMAN");
    assert.equal(protenixSpecies("UniRef100_A0A001_9606/1-5"), "9606");
    for (const model of ["protenix1", "protenix2", "mol1"]) {
      const f = featuriserDialect(DIALECTS[model]);
      // #3: Bonded standard CCD residue (CYS) stays 1 token with symmetric bond
      const linked = featuriseProtein("ACDEF", { ...f, ligands: [CYS],
        bonds: [{ from: { asym: 0, residue: 2, atom: "SG" }, to: { asym: 1, residue: 1, atom: "SG" } }] });
      assert.equal(linked.tokens, 6, `${model} linkCYS stays 6 tokens`);
      assert.equal(linked.bondMatrix[1 * 6 + 5], 1);
      assert.equal(linked.bondMatrix[5 * 6 + 1], 1);
      // #4: Raw perChain with UniProt/UniRef100 species headers pairs by species, not row index
      const spA = ">q\nACDEF\n>sp|P11111|A_HUMAN\nAAAAA\n>sp|P22222|B_MOUSE\nVVVVV\n";
      const spB = ">q\nGHIKL\n>sp|P33333|C_MOUSE\nGGGGG\n>sp|P44444|D_HUMAN\nCCCCC\n";
      const paired = af3BatchFromA3m("ACDEF:GHIKL", { perChain: { paired: [spA, spB], unpaired: ["", ""] } }, { ...f, modelName: model }).batch;
      assert.equal(paired.sequences, 3);
      // Row 1 pairs HUMAN (AAAAA + CCCCC), Row 2 pairs MOUSE (VVVVV + GGGGG)
      assert.equal(paired.msa[1 * 10 + 0], 0); // A
      assert.equal(paired.msa[1 * 10 + 5], 4); // C
      assert.equal(paired.msa[2 * 10 + 0], 19); // V
      assert.equal(paired.msa[2 * 10 + 5], 7); // G
      // #8: Polymer MSE authored as X keeps X (20) in MSA/profile while target aatype is MET (12)
      const mse = featuriseProtein("AXAAA", { ...f, modifications: [{ chain: 0, position: 2, ...MSE }] });
      assert.equal(mse.aatype[1], 12);
      assert.equal(mse.msa[1], 20);
      assert.equal(mse.profile[1 * 31 + 20], 1);
      // #9: Conformer augmentation rotates (centered + shift) @ R.T, allowing axis excursions > 1
      const big = featuriseProtein("A".repeat(64), { ...f, conformerSeed: 1 });
      let outside = 0;
      for (let t = 0; t < 64; t += 1) {
        let cx = 0, cy = 0, cz = 0, n = 0;
        for (let s = 0; s < 24; s += 1) {
          if (!big.refMask[t * 24 + s]) continue;
          cx += big.refPos[(t * 24 + s) * 3]; cy += big.refPos[(t * 24 + s) * 3 + 1]; cz += big.refPos[(t * 24 + s) * 3 + 2]; n += 1;
        }
        if (Math.max(Math.abs(cx / n), Math.abs(cy / n), Math.abs(cz / n)) > 1) outside += 1;
      }
      assert.ok(outside > 0, `${model} rotated diagonal conformer shift exceeds [-1, 1]`);
      // #10: Ala preceding terminal NME retains OXT
      const nme = featuriseProtein("AAAAX", { ...f, modifications: [{ chain: 0, position: 5, ...NME }] });
      assert.equal(nme.tokens, 6);
      assert.equal(nme.refMask.reduce((s, v) => s + v, 0), 23);
      // #11: Ligand-only batch duplicates query row
      const ligOnly = af3BatchFromA3m("", null, { ...f, ligands: [SMILES_LIG], modelName: model }).batch;
      assert.equal(ligOnly.sequences, 2);
    }
  });

  it("enforces ESMFold2 WebGL2 multi-chain sequenceId masking (both passes) and confidence token-bond bias bindings", () => {
    // 1. Both attention shader variants (wide & lanewise) emit sequenceId guards in BOTH max and value-accumulation loops
    const guardRe = /if \(int\(round\(fetch1\(seqIdTex, j\)\)\) != rowSeq\) continue;/;
    const evalEmittedAttention = (src, q, k, v, seqId) => {
      const loops = src.split("for (int j = 0; j < ROWS; ++j) {").slice(1);
      assert.equal(loops.length, 2, "attention shader must have both max and value-accumulation j-loops");
      const guardMax = guardRe.test(loops[0]);
      const guardAcc = guardRe.test(loops[1]);
      const rows = q.length, scale = 1 / Math.sqrt(q[0].length);
      return q.map((qi, row) => {
        const dot = (j) => qi.reduce((s, x, d) => s + x * k[j][d], 0) * scale;
        let largest = -1e30;
        for (let j = 0; j < rows; j += 1) {
          if (guardMax && seqId[j] !== seqId[row]) continue;
          largest = Math.max(largest, dot(j));
        }
        let total = 0, gathered = 0;
        for (let j = 0; j < rows; j += 1) {
          if (guardAcc && seqId[j] !== seqId[row]) continue;
          const w = Math.exp(dot(j) - largest);
          total += w;
          gathered += w * v[j];
        }
        return gathered / total;
      });
    };
    for (const lanewise of [false, true]) {
      const masked = attentionSource(2, 1, 4, lanewise, true);
      const unmasked = attentionSource(2, 1, 4, lanewise, false);
      assert.match(masked, /uniform sampler2D seqIdTex;/);
      assert.doesNotMatch(unmasked, /seqIdTex/);
      // Equal logits + values [0, 2] catches dropping the 2nd (value-accumulation) guard (would give [1, 1])
      assert.deepEqual(evalEmittedAttention(masked, [[1, 0, 0, 0], [1, 0, 0, 0]], [[1, 0, 0, 0], [1, 0, 0, 0]], [0, 2], [0, 1]), [0, 2]);
      // Huge foreign logit catches dropping the 1st (max) guard (would underflow exp in both f32 and f64 and give NaN)
      assert.deepEqual(evalEmittedAttention(masked, [[1, 0, 0, 0], [1, 0, 0, 0]], [[1, 0, 0, 0], [2000, 0, 0, 0]], [0, 2], [0, 1]), [0, 2]);
      // Unmasked variant attends across sequences
      assert.deepEqual(evalEmittedAttention(unmasked, [[1, 0, 0, 0], [1, 0, 0, 0]], [[1, 0, 0, 0], [1, 0, 0, 0]], [0, 2], [0, 1]), [1, 1]);
    }
    // 2. Drive real foldEsmfold2 with a lightweight spy execution verifying seqIdTex + confidencePairBias bondTex wiring
    const features = featuriseForEsmfold2("A:A");
    const runSpy = (withTokenBonds) => {
      const dispatches = [], uploads = [];
      let nextId = 1;
      const mkTensor = (elements, label, data = new Float32Array(elements)) => ({ id: nextId++, elements, label, data });
      const exec = {
        noAttendDot4: false, noLinearBlock: true,
        upload: (values, label) => { const t = mkTensor(values.length, label, Float32Array.from(values)); uploads.push(t); return t; },
        allocate: (elements, label) => mkTensor(elements, label),
        zeros: (elements, label) => mkTensor(elements, label),
        dispatch: (op) => { dispatches.push(op); return op.output; },
        read: (t) => t.data,
        release: () => {},
      };
      const sz = {
        "final_norm/scale": 8, "lm/norm/scale": 8, "lm/norm/offset": 8,
        "blocks/0/attn_norm/scale": 8, "blocks/0/attn_norm/offset": 8, "blocks/0/q_norm/scale": 8,
        "blocks/0/k_norm/scale": 8, "blocks/0/ffn_norm/scale": 8, "blocks/0/ffn_norm/offset": 8,
        "lm/projection/weights": 32, "lm/downproject/weights": 16, "lm/pair_mlp_1/weights": 32, "lm/pair_mlp_2/weights": 16,
        "blocks/0/qkv/weights": 192, "blocks/0/attn_out/weights": 64, "blocks/0/fc1/weights": 64, "blocks/0/fc2/weights": 32,
        atomLinear: ATOM_FEATURES * 4, coordsLinear: 24, atomToToken: 16, tokenToAtom: 16, outputLinear: 12,
        projection: 16, weights: 16, sProjection: 69 * 4, zProjection: 32, zInputNormScale: 8, zInputNormOffset: 8,
        sInputNormScale: 69, sInputNormOffset: 69, noiseProjection: 16, singleToToken: 16,
        sInputsNormScale: 69, sInputsNormOffset: 69, zNormScale: 4, zNormOffset: 4,
        sToZ: 69 * 4, sToZTranspose: 69 * 4, sToZProdIn1: 69 * 4, sToZProdIn2: 69 * 4, sToZProdOut: 16,
        poolingAttention: 4, poolingOutput: 16, pae: 16,
      };
      const emptyArrays = new Set(["blocks", "sTransitions", "zTransitions", "tokenBlocks"]);
      const deepWeights = (prefix) => new Proxy({}, {
        get: (_, key) => {
          const k = String(key);
          if (emptyArrays.has(k)) return [];
          if (k === "conditioning") return deepWeights(`${prefix}.conditioning`);
          return mkTensor(sz[k] ?? 4, `${prefix}.${k}`);
        },
      });
      const tokenBondsWeight = mkTensor(4, "w.featuriser.tokenBonds", Float32Array.from([3, 5, 7, 11]));
      const weights = {
        atomEncoder: deepWeights("atomEncoder"),
        featuriser: { relativePosition: mkTensor(4, "w.featuriser.relPos"), tokenBonds: withTokenBonds ? tokenBondsWeight : undefined },
        recycle: deepWeights("recycle"),
        distogram: deepWeights("distogram"),
        diffusionEncoder: deepWeights("diffEnc"),
        diffusionDecoder: deepWeights("diffDec"),
        denoiser: deepWeights("denoiser"),
        hostFourier: { weights: new Float32Array(4), offsets: new Float32Array(4) },
        confidence: new Proxy({
          pairChannels: 4, singleChannels: 4, singleInputs: 69, paeBins: 4, plddtBins: 4, maxAtomsPerToken: 23,
          boundaries: mkTensor(4, "w.conf.edges"),
        }, { get: (t, k) => (k in t ? t[k] : mkTensor(sz[String(k)] ?? 4, `w.conf.${String(k)}`)) }),
        confidenceBlocks: [], trunkBlocks: [],
      };
      foldEsmfold2(exec, {
        features,
        shape: { pairChannels: 4, atomChannels: 4, atomHeads: 1, atomBlocks: 0, tokenChannels: 4, tokenChannels2: 4,
          singleInputs: 69, distogramBins: 4, atomWindow: 4, transitionMultiplier: 2, tokenHeads: 1, sigmaData: 16 },
        tower: deepWeights("tower"),
        towerDims: { model: 8, heads: 1, ffn: 4, layers: 1, pair: 4 },
        towerCombine: new Float32Array([0, 0]),
        weights, loops: 0, steps: 1, towerBlocks: 1, trunkBlocks: [],
      });
      return { dispatches, uploads, tokenBondsWeight };
    };
    const withBonds = runSpy(true);
    const attendOp = withBonds.dispatches.find((d) => d.label.startsWith("esmc.attend:"));
    assert.ok(attendOp?.inputs.seqIdTex, "foldEsmfold2 must bind seqIdTex on multi-chain ESMC attention");
    assert.deepEqual(Array.from(attendOp.inputs.seqIdTex.data), [0, 0, 0, 1, 1, 1]);
    const relOp = withBonds.dispatches.findLast((d) => d.label.startsWith("ef2.relative:"));
    const bondsTensor = withBonds.uploads.find((u) => u.label === "ef2.bonds");
    const biasOp = withBonds.dispatches.find((d) => d.label.startsWith("ef2.confidence-pair-bias:"));
    const confAssembleOp = withBonds.dispatches.find((d) => d.label.startsWith("ef2.conf.assemble:"));
    const diffConcatOp = withBonds.dispatches.find((d) => d.label.startsWith("ef2.diffusion.concat:"));
    assert.ok(biasOp && relOp && bondsTensor && confAssembleOp && diffConcatOp);
    assert.equal(diffConcatOp.inputs.rightTex, relOp.output);
    assert.equal(biasOp.source, tokenBondSource(features.tokens, 4));
    assert.equal(biasOp.inputs.baseTex, relOp.output);
    assert.equal(biasOp.inputs.bondTex, bondsTensor);
    assert.notEqual(biasOp.inputs.bondTex, biasOp.inputs.baseTex);
    assert.equal(biasOp.inputs.weightTex, withBonds.tokenBondsWeight);
    assert.equal(confAssembleOp.inputs.biasTex, biasOp.output);
    assert.notEqual(confAssembleOp.inputs.biasTex, relOp.output);
    // Evaluate tokenBondSource binding semantics directly on distinct base/bond values (swapping bondTex->baseTex fails)
    relOp.output.data.fill(10);
    bondsTensor.data.set([0, 1, 1, 0]);
    const evalTokenBond = (op, pair, c) =>
      op.inputs.baseTex.data[pair * 4 + c] + op.inputs.bondTex.data[pair] * op.inputs.weightTex.data[c];
    assert.deepEqual([0, 1, 2, 3].map((c) => evalTokenBond(biasOp, 0, c)), [10, 10, 10, 10]);
    assert.deepEqual([0, 1, 2, 3].map((c) => evalTokenBond(biasOp, 1, c)), [13, 15, 17, 21]);
    // Without tokenBonds weight, confidence reuses relative directly with no extra bias dispatch
    const withoutBonds = runSpy(false);
    assert.equal(withoutBonds.dispatches.find((d) => d.label.startsWith("ef2.confidence-pair-bias:")), undefined);
    const relNoBonds = withoutBonds.dispatches.findLast((d) => d.label.startsWith("ef2.relative:"));
    const confNoBonds = withoutBonds.dispatches.find((d) => d.label.startsWith("ef2.conf.assemble:"));
    assert.equal(confNoBonds.inputs.biasTex, relNoBonds.output);
  });
});
