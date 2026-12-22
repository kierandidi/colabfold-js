/**
 * Round-2 featurisation and parity regression tests covering:
 *  1. userCcd runtime wiring (AF3 / BioEmu2)
 *  2. CPU template embedder uncovered-chain zeroing (templateUncoveredChainGap !== true)
 *  3. RF3 pn_unit polymer-ligand filtering, lex sym_id, and entity MSA kind key
 *  4. SMILES canonical atom-name remapping in declared bonds (AF3 batch + ESMFold2)
 *  5. ESMFold2 userCcd conformer-override guard and atomised nucleotide refPos guard
 *  6. Terminal leaving atoms (Chai-1 OXT/OXT' + 5'-bonded OP3, CHAI_NUCLEIC, ESMFold2
 *     modifiedTerminalLast protein gate, NH2 cap & first-token fallback, modelResidueNumbers gaps)
 *  7. Chai-1 single-sequence MSA modified protein substitution via CHAI_ESM_LETTERS
 *  8. mmCIF parser # comments, multiline ;...; text blocks, and userCcdMap
 *  9. Dialect parity (PROTENIX2/MOL1 dedupeSelfMsa, OpenDDE single-seq MSA/profile, freeResidue)
 * 10. job-json.js & BioEmu2 typed/ordered bonds, _bondsAreTopology, single-atom CCD,
 *     residueTypeAliases ion grouping, and modelResidueNumbering
 */
import { describe, expect, it } from "./harness.js";
import { templateEmbedding } from "../cpu/af3/trunk/template.js";
import { expandEntities, modificationProblem } from "../fold/input/entities.js";
import { jobFromJson, jobInputJson, liftJobTemplates } from "../fold/input/job-json.js";
import { buildTemplate, globalAlign, templateSeqres } from "../fold/input/template-source.js";
import {
  ALPHAFOLD3, BOLTZ2, CHAI1, INTELLIFOLD2, MOL1, OPENBIND0, OPENDDE, OPENDDE_V2,
  PROTENIX2, ROSETTAFOLD3, featuriserDialect, templatePolicyFor,
} from "../shared/af3/dialect.js";
import { af3BatchFromA3m } from "../shared/af3/featurise/batch.js";
import {
  ligandChain, loopOf, parseCcdComponent, userCcdCodes, userCcdMap,
} from "../shared/af3/featurise/ccd-component.js";
import { applyRf3Msa } from "../shared/af3/featurise/family-msa.js";
import { featuriseProtein } from "../shared/af3/featurise/featurise.js";
import { af3MsaFromA3m } from "../shared/af3/featurise/msa-features.js";
import { ESMFOLD2_CONFORMERS } from "../shared/af3/featurise/esmfold2-conformers.js";
import { STANDARD_COMPONENTS } from "../shared/af3/featurise/standard-components.js";
import { bioemu2JobFromAf3Json, ccdTemplate, featuriseBioemu2 } from "../shared/bioemu2/featurise.js";
import { fetchComponents } from "../shared/bioemu2/inputs.js";
import { featuriseForEsmfold2 } from "../shared/esmfold2/featurise.js";

const MINI_ION_NO_COORDS = (id, sym = "ZN", q = "2") => `data_${id}
_chem_comp.id ${id}
_chem_comp.type NON-POLYMER
_chem_comp_atom.comp_id ${id}
_chem_comp_atom.atom_id ${sym}
_chem_comp_atom.type_symbol ${sym}
_chem_comp_atom.charge ${q}
_chem_comp_atom.pdbx_model_Cartn_x_ideal ?
_chem_comp_atom.pdbx_model_Cartn_y_ideal ?
_chem_comp_atom.pdbx_model_Cartn_z_ideal ?
_chem_comp_atom.model_Cartn_x ?
_chem_comp_atom.model_Cartn_y ?
_chem_comp_atom.model_Cartn_z ?
`;

const MINI_CUSTOM_LIG = (id, x = 9.5) => `data_${id}
_chem_comp.id ${id}
_chem_comp.type NON-POLYMER
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1 C 0 N ${x} 0.0 0.0
O1 O 0 N ${x + 1.2} 0.0 0.0
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
C1 O1 SING
`;

const MINI_MOD_PROT = (id, extraAtoms = "") => parseCcdComponent(`data_${id}
_chem_comp.id ${id}
_chem_comp.type "L-PEPTIDE LINKING"
_chem_comp.mon_nstd_parent_comp_id SER
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
N N 0 N 0.0 0.0 0.0
CA C 0 N 1.45 0.0 0.0
C C 0 N 2.0 1.4 0.0
O O 0 N 1.4 2.4 0.0
OXT O 0 Y 3.3 1.4 0.0
${extraAtoms}loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
N CA SING
CA C SING
C O DOUB
C OXT SING
`);

const MINI_MOD_RNA = (id) => parseCcdComponent(`data_${id}
_chem_comp.id ${id}
_chem_comp.type "RNA LINKING"
_chem_comp.mon_nstd_parent_comp_id U
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
P P 0 N 0.0 0.0 0.0
OP3 O 0 Y -1.5 0.0 0.0
"O5'" O 0 N 1.5 0.0 0.0
"C1'" C 0 N 3.0 1.0 0.0
"O3'" O 0 N 4.0 0.0 0.0
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
P OP3 SING
P "O5'" SING
"O5'" "C1'" SING
"C1'" "O3'" SING
`);

const MINI_NH2 = parseCcdComponent(`data_NH2
_chem_comp.id NH2
_chem_comp.type NON-POLYMER
_chem_comp_atom.atom_id N
_chem_comp_atom.type_symbol N
_chem_comp_atom.charge 0
_chem_comp_atom.pdbx_leaving_atom_flag N
_chem_comp_atom.pdbx_model_Cartn_x_ideal 1.0
_chem_comp_atom.pdbx_model_Cartn_y_ideal 0.0
_chem_comp_atom.pdbx_model_Cartn_z_ideal 0.0
`);

describe("Bug 8 & Bug 1: CIF parser comments, multiline blocks, and userCcd wiring", () => {
  it("parses # comments, multiline ;...; text blocks, and looped _chem_comp without splitting on fake data_ lines", () => {
    const cif = `# leading file comment
# data_IGNORED
data_LIG1 # block header comment
_chem_comp.id LIG1 # inline comment
_chem_comp.name
;Line one
# not a comment
data_FAKE
_chem_comp.id FAKE
;
_chem_comp.type "NON-POLYMER" # quoted type
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
# comment inside loop
C1 C 0 1.0 2.0 3.0 # trailing atom comment
O1 O 0 2.2 2.0 3.0
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
C1 O1 SING
data_LIG2
loop_
_chem_comp.id
_chem_comp.type
_chem_comp.mon_nstd_parent_comp_id
LIG2 "L-PEPTIDE LINKING" ALA
_chem_comp_atom.atom_id CA
_chem_comp_atom.type_symbol C
_chem_comp_atom.charge 0
_chem_comp_atom.pdbx_model_Cartn_x_ideal 0.0
_chem_comp_atom.pdbx_model_Cartn_y_ideal 0.0
_chem_comp_atom.pdbx_model_Cartn_z_ideal 0.0
`;
    const map = userCcdMap(cif);
    expect(userCcdCodes(cif)).toEqual(["LIG1", "LIG2"]);
    expect(map.has("FAKE")).toBe(false);
    expect(map.has("IGNORED")).toBe(false);
    const p1 = parseCcdComponent(map.get("LIG1"));
    expect(p1.code).toBe("LIG1");
    expect(p1.atoms.map((a) => a.name)).toEqual(["C1", "O1"]);
    expect(p1.bonds).toHaveLength(1);
    const p2 = parseCcdComponent(map.get("LIG2"));
    expect(p2.code).toBe("LIG2");
    expect(p2.parent).toBe("ALA");
    expect(p2.type).toBe("L-PEPTIDE");
    expect(loopOf(map.get("LIG1"), "_chem_comp").rows[0][1]).toContain("data_FAKE");
  });

  it("wires userCCD into BioEmu2 fetchComponents and featuriseBioemu2 without network fetches", async () => {
    const job = bioemu2JobFromAf3Json({
      name: "user_ccd_bioemu2",
      modelSeeds: [1],
      userCCD: MINI_CUSTOM_LIG("U99", 4.0),
      sequences: [
        { protein: { id: "A", sequence: "GG" } },
        { ligand: { id: "B", ccdCodes: ["U99"] } },
      ],
    });
    expect(job.userCcd).toContain("data_U99");
    const ccd = await fetchComponents(job);
    expect(ccd("U99")).toContain("data_U99");
    const { features, topology } = featuriseBioemu2(job, {
      ccd: () => { throw new Error("should resolve U99 from job.userCcd"); },
    });
    expect(features.res_type.length).toBe(4);
    expect(topology.labels.slice(-2)).toEqual(["U99", "U99"]);
  });
});

describe("Bug 2: CPU template embedder zeroes uncovered chains when templateUncoveredChainGap !== true", () => {
  it("uses row 0 for uncovered chain tokens under AF3 and row 21 under PROTENIX2", () => {
    const C = 64, Q = 4, R = 31;
    const w2 = new Float32Array(R * C);
    w2[0 * C + 0] = 10;    // row 0 -> channel 0
    w2[21 * C + 1] = 10;   // row 21 (GAP) -> channel 1
    const weights = {
      channels: C, queryChannels: Q, blocks: [],
      queryEmbeddingNormScale: new Float32Array(Q).fill(1),
      queryEmbeddingNormOffset: new Float32Array(Q),
      templatePairEmbedding8: new Float32Array(Q * C),
      templatePairEmbedding0: new Float32Array(39 * C),
      templatePairEmbedding1: new Float32Array(C),
      templatePairEmbedding2: w2,
      templatePairEmbedding3: new Float32Array(R * C),
      templatePairEmbedding4: new Float32Array(C),
      templatePairEmbedding5: new Float32Array(C),
      templatePairEmbedding6: new Float32Array(C),
      templatePairEmbedding7: new Float32Array(C),
      outputLayerNormScale: new Float32Array(C).fill(1),
      outputLayerNormOffset: new Float32Array(C),
      outputLinear: new Float32Array(C * Q),
    };
    const template = {
      aatype: new Int32Array([4, 21]),
      atomPositions: new Float32Array(2 * 24 * 3),
      atomMask: new Float32Array(2 * 24),
    };
    const run = (dialect) => {
      let captured = null;
      templateEmbedding({
        pair: new Float32Array(4 * Q),
        pairMask: new Float32Array(4).fill(1),
        multichainMask2d: new Float32Array([1, 0, 0, 1]),
        asymId: new Int32Array([1, 2]),
        slots: [template],
        templates: 1,
        tokens: 2,
        onSlot: (_slot, embedded) => { captured = Float32Array.from(embedded); },
      }, weights, dialect);
      // pair (i=0, j=1) reads row[j=1] from templatePairEmbedding2
      return [captured[(0 * 2 + 1) * C + 0], captured[(0 * 2 + 1) * C + 1]];
    };
    const [af3Ch0, af3Ch1] = run(ALPHAFOLD3);
    expect(af3Ch0).toBeGreaterThan(af3Ch1);
    const [pxCh0, pxCh1] = run(PROTENIX2);
    expect(pxCh1).toBeGreaterThan(pxCh0);
  });
});

describe("Bug 3: RF3 pn_unit polymer-ligand filter, lex sym_id, and entity MSA kind key", () => {
  it("keeps polymer-ligand destination despite polymer-polymer bond and numbers symId lexicographically", () => {
    const lig = parseCcdComponent(MINI_CUSTOM_LIG("LG1"));
    const batch = featuriseProtein("AA:AA", {
      ...featuriserDialect(ROSETTAFOLD3),
      chainIds: ["Z", "B", "L"],
      ligands: [lig],
      bonds: [
        // Polymer-ligand bond on chain 0 residue 1 -> ligand 2
        { from: { asym: 0, residue: 1, atom: "CA" }, to: { asym: 2, residue: 1, atom: "C1" } },
        // Polymer-polymer bond on the same residue must not steal destination or bump symId
        { from: { asym: 0, residue: 1, atom: "C" }, to: { asym: 1, residue: 1, atom: "N" } },
      ],
    });
    const ligAsym = batch.asymId[batch.tokens - 1];
    // Atomised chain-0 residue-1 tokens moved into ligand's asymId ("L_1")
    expect(batch.asymId[0]).toBe(ligAsym);
    // Distinct units of entity 1 sort lexicographically: "B_1" -> 1, "L_1" -> 2, "Z_1" -> 3
    const chain0Residue2 = batch.residueIndex.findIndex((r, t) => batch.outputAsymId[t] === 1 && r === 2);
    const chain1Residue1 = batch.outputAsymId.findIndex((a) => a === 2);
    expect(batch.symId[chain1Residue1]).toBe(1);
    expect(batch.symId[0]).toBe(2);
    expect(batch.symId[chain0Residue2]).toBe(3);
  });

  it("does not collapse a protein and RNA chain sharing letters ACGA in RF3 MSA dedupe", () => {
    const batch = featuriseProtein("ACGA:ACGA", {
      ...featuriserDialect(ROSETTAFOLD3),
      chainKinds: ["protein", "rna"],
    });
    const a3m = ">q\nACGA\n>h1\nACAG\n";
    applyRf3Msa(batch, ["ACGA", "ACGA"], ["protein", "rna"], ["", ""], [a3m, a3m]);
    const T = batch.tokens;
    // Row 1 (homolog ACAG): protein chain 0 encodes A=0,C=4,A=0,G=7; RNA chain 1 encodes A=22,C=24,A=22,G=23
    expect([...batch.msa.subarray(T, T + 4)]).toEqual([0, 4, 0, 7]);
    expect([...batch.msa.subarray(T + 4, T + 8)]).toEqual([22, 24, 22, 23]);
  });
});

describe("Bug 4: SMILES bondedAtomPairs remapping before canonicallyNamedLigand", () => {
  it("remaps SMILES bond endpoints in both af3BatchFromA3m (canonicalSmilesNames) and featuriseForEsmfold2", () => {
    const smilesLig = {
      ...parseCcdComponent(MINI_CUSTOM_LIG("SM1")),
      smiles: "CO",
      canonicalNames: ["O1", "C0"],
    };
    const bonds = [{ from: { asym: 0, residue: 1, atom: "CB" }, to: { asym: 1, residue: 1, atom: "O1" } }];
    // Original atom index 1 ("O1") becomes canonical name "C0" (atom index 1); original atom 0 ("C1") becomes "O1" (atom index 0).
    // Without remapping before renaming, "O1" would wrongly bind to atom 0 instead of atom 1!
    const { batch } = af3BatchFromA3m("AA", null, {
      ...featuriserDialect(BOLTZ2),
      ligands: [smilesLig],
      bonds,
    });
    // Polymer tokens: 0, 1. Ligand atom 0 is token 2, ligand atom 1 is token 3.
    expect(batch.bondMatrix[0 * batch.tokens + 3]).toBe(1);
    expect(batch.bondMatrix[0 * batch.tokens + 2]).toBe(0);

    const ef2 = featuriseForEsmfold2({
      sequence: "AA",
      ligands: [smilesLig],
      bonds,
    });
    expect(ef2.batch.bondMatrix[0 * ef2.tokens + 3]).toBe(1);
    expect(ef2.batch.bondMatrix[0 * ef2.tokens + 2]).toBe(0);
  });
});

describe("Bug 5: ESMFold2 userCcd conformer guard and atomised nucleotide refPos guard", () => {
  it("does not overwrite a userCcd ligand conformer with ESMFOLD2_CONFORMERS", () => {
    const customAtp = {
      ...parseCcdComponent(`data_ATP
_chem_comp.id ATP
_chem_comp.type NON-POLYMER
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
PG P 0 7.25 0.0 0.0
O1G O 0 8.75 0.0 0.0
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
PG O1G SING
`),
      userCcd: true,
    };
    expect(ESMFOLD2_CONFORMERS.ATP?.PG !== undefined).toBe(true);
    // Centered coords of customAtp (PG=7.25, O1G=8.75 -> mean 8.0 -> -0.75, +0.75) are preserved for userCcd
    const batch = featuriseProtein("AA", {
      ligands: [customAtp],
      esmfold2Conformers: true,
      randomConformerTransform: false,
    });
    expect(batch.refPos[2 * 24 * 3]).toBeCloseTo(-0.75, 4);
    expect(batch.refPos[3 * 24 * 3]).toBeCloseTo(0.75, 4);

    // Without userCcd, ESMFOLD2_CONFORMERS overwrites PG/O1G coordinates
    const stockAtp = { ...customAtp, userCcd: false };
    const stockBatch = featuriseProtein("AA", {
      ligands: [stockAtp],
      esmfold2Conformers: true,
      randomConformerTransform: false,
    });
    expect(Math.abs(stockBatch.refPos[2 * 24 * 3] - (-0.75))).toBeGreaterThan(0.05);

    // Multi-part ligandChain also preserves part.userCcd
    const chained = ligandChain([customAtp]);
    const batchChain = featuriseProtein("AA", {
      ligands: [chained],
      esmfold2Conformers: true,
      randomConformerTransform: false,
    });
    expect(batchChain.refPos[2 * 24 * 3]).toBeCloseTo(-0.75, 4);
  });

  it("keeps refPos for an atomised modified nucleotide while zeroing an unatomised unknown N", () => {
    const modU = MINI_MOD_RNA("M9U");
    const ef2 = featuriseForEsmfold2({
      sequence: "AN",
      chainKinds: ["rna"],
      modifications: [{ chain: 0, position: 1, ...modU }],
    });
    // Token 0..3 belong to atomised modified residue at pos 1; last token is unatomised unknown N
    const atomisedCoords = [];
    for (let a = 0; a < ef2.atoms; a += 1) {
      if (ef2.atomToToken[a] < ef2.tokens - 1) {
        atomisedCoords.push(Math.hypot(ef2.refPos[a * 3], ef2.refPos[a * 3 + 1], ef2.refPos[a * 3 + 2]));
      }
    }
    expect(Math.max(...atomisedCoords)).toBeGreaterThan(0.5);
    // Unatomised N token has all refPos zeroed
    for (let a = 0; a < ef2.atoms; a += 1) {
      if (ef2.atomToToken[a] === ef2.tokens - 1) {
        expect(ef2.refPos[a * 3]).toBe(0);
        expect(ef2.refPos[a * 3 + 1]).toBe(0);
        expect(ef2.refPos[a * 3 + 2]).toBe(0);
      }
    }
  });
});

describe("Bug 6: Terminal leaving atoms, CHAI_NUCLEIC, NH2 cap, ESM fallback, and modelResidueNumbers gaps", () => {
  it("drops C-terminal OXT and OXT' on Chai-1 modified proteins and drops 5'-bonded OP3", () => {
    const modProt = MINI_MOD_PROT("M1S", "OXT' O 0 N 3.5 2.0 0.0\n");
    const chaiProt = featuriseProtein("AS", {
      ...featuriserDialect(CHAI1),
      modifications: [{ chain: 0, position: 2, ...modProt }],
    });
    // 4 non-leaving atoms remain (N, CA, C, O) -> 1 standard + 4 atomised = 5 tokens
    expect(chaiProt.tokens).toBe(5);

    const modRna = MINI_MOD_RNA("PSU");
    const lig = parseCcdComponent(MINI_CUSTOM_LIG("LG2"));
    const chaiRna = featuriseProtein("UA", {
      ...featuriserDialect(CHAI1),
      chainKinds: ["rna"],
      modifications: [{ chain: 0, position: 1, ...modRna }],
      ligands: [lig],
      bonds: [{ from: { asym: 0, residue: 1, atom: "P" }, to: { asym: 1, residue: 1, atom: "C1" } }],
    });
    // PSU is in CHAI_NUCLEIC -> aatype 30; OP3 dropped by 5' declared bond -> 4 atoms for PSU
    expect(chaiRna.modifiedSpans[0].count).toBe(4);
    expect(chaiRna.aatype[0]).toBe(30);

    const customBase = MINI_MOD_RNA("Z9X");
    const chaiCustom = featuriseProtein("UA", {
      ...featuriserDialect(CHAI1),
      chainKinds: ["rna"],
      modifications: [{ chain: 0, position: 1, ...customBase }],
    });
    // Z9X is not in CHAI_NUCLEIC -> protein UNK (20)
    expect(chaiCustom.aatype[0]).toBe(20);
  });

  it("drops OP3 on ESMFold2 3'-terminal modified RNA and falls back to token 0 for NH2 cap backbone bonds", () => {
    const modRna = MINI_MOD_RNA("M2U");
    const ef2Rna = featuriseForEsmfold2({
      sequence: "AU",
      chainKinds: ["rna"],
      modifications: [{ chain: 0, position: 2, ...modRna }],
    });
    // OP3 dropped on 3'-terminal RNA -> 4 atoms (P, O5', C1', O3')
    expect(ef2Rna.batch.modifiedSpans[0].count).toBe(4);

    // Single-atom NH2 cap at C-terminus: allocates bondMatrix and links prev residue -> token 0 of NH2
    const ef2Nh2 = featuriseForEsmfold2({
      sequence: "AA",
      modifications: [{ chain: 0, position: 2, ...MINI_NH2 }],
    });
    expect(ef2Nh2.batch.bondMatrix !== undefined).toBe(true);
    expect(ef2Nh2.batch.bondMatrix[0 * ef2Nh2.tokens + 1]).toBe(1);
    expect(ef2Nh2.batch.bondMatrix[1 * ef2Nh2.tokens + 0]).toBe(1);
  });

  it("bonds NH2 cap under ccdRestype and suppresses backbone/cap bonds across modelResidueNumbers gaps", () => {
    const contiguous = featuriseProtein("AA", {
      ...featuriserDialect(PROTENIX2),
      modifications: [{ chain: 0, position: 2, ...MINI_NH2 }],
    });
    expect(contiguous.bondMatrix[0 * contiguous.tokens + 1]).toBe(1);

    const gapped = featuriseProtein("AA", {
      ...featuriserDialect(PROTENIX2),
      modifications: [{ chain: 0, position: 2, ...MINI_NH2 }],
      modelResidueNumbers: { 1: [1, 10] },
    });
    expect(gapped.bondMatrix).toBe(undefined);

    // Discontinuous declaredPolymerBonds keeps a bond between sequence-adjacent residues across a model gap
    const { batch } = af3BatchFromA3m("CC", null, {
      ...featuriserDialect(PROTENIX2),
      bonds: [{ from: { asym: 0, residue: 1, atom: "SG" }, to: { asym: 0, residue: 2, atom: "SG" } }],
      modelResidueNumbers: { 1: [1, 10] },
    });
    expect(batch.bondMatrix[0 * batch.tokens + 1]).toBe(1);
    expect([...batch.residueIndex]).toEqual([1, 10]);
  });
});

describe("Bug 7: Chai-1 single-sequence MSA maps modified protein residues through CHAI_ESM_LETTERS", () => {
  it("substitutes SEP -> S (15) and unknown mod -> X (20) in single-sequence Chai-1 context", () => {
    const sep = MINI_MOD_PROT("SEP");
    const unk = MINI_MOD_PROT("Z9Z");
    const { batch } = af3BatchFromA3m("AXX:GG", {
      perChain: {
        paired: ["", ""],
        unpaired: ["", ">q\nGG\n>h1\nGA\n"],
      },
    }, {
      ...featuriserDialect(CHAI1),
      // Chain 0 has no alignment (single-seq branch) while chain 1 has a homolog so applyChaiMsa runs
      modifications: [
        { chain: 0, position: 2, ...sep },
        { chain: 0, position: 3, ...unk },
      ],
    });
    // Chain 0 tokens: 0 = A (0), 1..4 = SEP (mapped to S -> index 15 in ARNDCQEGHILKMFPSTWYV), 5..8 = Z9Z (X -> 20)
    expect(batch.msa[0]).toBe(0);
    expect(batch.msa[1]).toBe(15);
    expect(batch.msa[5]).toBe(20);
  });
});

describe("Bug 9: Dialect parity (dedupeSelfMsa, OpenDDE single-seq, freeResidue)", () => {
  it("sets PROTENIX2 and MOL1 dedupeSelfMsa=false while keeping OPENDDE dedupeSelfMsa=true", () => {
    expect(PROTENIX2.dedupeSelfMsa).toBe(false);
    expect(MOL1.dedupeSelfMsa).toBe(false);
    expect(OPENDDE.dedupeSelfMsa).toBe(true);
  });

  it("fills OpenDDE single-sequence query MSA and profile from aatype including ligands", () => {
    const lig = parseCcdComponent(MINI_CUSTOM_LIG("LG3"));
    const { batch } = af3BatchFromA3m("AC", null, {
      ...featuriserDialect(OPENDDE),
      ligands: [lig],
    });
    const restypes = batch.profile.length / batch.tokens;
    for (let t = 0; t < batch.tokens; t += 1) {
      expect(batch.msa[t]).toBe(batch.aatype[t]);
      expect(batch.profile[t * restypes + batch.aatype[t]]).toBe(1);
    }
  });

  it("tokenises an unbonded standard AA ligand as 1 residue token under ccdRestype, keeping bonded ones atomised", () => {
    const ala = parseCcdComponent(STANDARD_COMPONENTS.ALA);
    const unbonded = featuriseProtein("GG", {
      ...featuriserDialect(PROTENIX2),
      ligands: [ala],
    });
    expect(unbonded.tokens).toBe(3);
    expect(unbonded.aatype[2]).toBe(0);
    expect(unbonded.isLigand[2]).toBe(0);

    const bonded = featuriseProtein("GG", {
      ...featuriserDialect(PROTENIX2),
      ligands: [ala],
      bonds: [{ from: { asym: 0, residue: 1, atom: "C" }, to: { asym: 1, residue: 1, atom: "N" } }],
    });
    expect(bonded.tokens).toBe(2 + ala.atoms.length);
    expect(bonded.isLigand[2]).toBe(1);
  });
});

describe("Bug 10: job-json.js and BioEmu2 typed bonds, topology stripping, single-atom CCD, ion aliases, numbering", () => {
  it("validates bondedAtomTypes/Orders, preserves metalc bondType, and validates modelResidueNumbering in jobFromJson", () => {
    const raw = {
      name: "typed_bonds",
      dialect: "alphafold3",
      version: 2,
      modelSeeds: [1],
      sequences: [
        { protein: { id: "A", sequence: "ACG" } },
        { ligand: { id: "B", ccdCodes: ["ZN"] } },
      ],
      bondedAtomPairs: [
        [["A", 1, "C"], ["B", 1, "ZN"]],
        [["A", 2, "SG"], ["B", 1, "ZN"]],
      ],
      bondedAtomTypes: ["covale", "metalc"],
      bondedAtomOrders: ["sing", "sing"],
      modelResidueNumbering: { A: [5, 6, 12] },
    };
    const parsed = jobFromJson(JSON.stringify(raw));
    const bondRows = parsed.entities.filter((e) => e.type === "bond");
    expect(bondRows).toHaveLength(2);
    expect(bondRows[0].bondType).toBe(undefined);
    expect(bondRows[1].bondType).toBe("metalc");
    const expanded = expandEntities(parsed.entities);
    expect(expanded.bonds).toHaveLength(2);
    expect(expanded.bonds[0].type).toBe(undefined);
    expect(expanded.bonds[1].type).toBe("metalc");
    const roundtripped = JSON.parse(jobInputJson({ name: "rt", seed: 1, entities: parsed.entities }));
    expect(roundtripped.bondedAtomTypes).toEqual(["covale", "metalc"]);
    expect(parsed.modelResidueNumbers).toEqual({ 1: [5, 6, 12] });

    expect(() => jobFromJson(JSON.stringify({ ...raw, bondedAtomTypes: ["covale"] })))
      .toThrow(/bondedAtomTypes/);
    expect(() => jobFromJson(JSON.stringify({ ...raw, bondedAtomTypes: ["covale", "hydrog"] })))
      .toThrow(/bondedAtomTypes/);
    expect(() => jobFromJson(JSON.stringify({ ...raw, bondedAtomOrders: ["bogus", "sing"] })))
      .toThrow(/bondedAtomOrders/);
    expect(() => jobFromJson(JSON.stringify({ ...raw, modelResidueNumbering: { A: [5, 5, 12] } })))
      .toThrow(/increasing/);
  });

  it("handles single-atom missing-coords CCD, monatomic ion aliases, modelResidueNumbering, and _bondsAreTopology in BioEmu2", () => {
    // Single-atom CCD without ideal/model coords defaults to [0, 0, 0]
    const zn = ccdTemplate(MINI_ION_NO_COORDS("ZN"), "ZN");
    expect([...zn.coords]).toEqual([0, 0, 0]);

    // _bondsAreTopology strips implicit single covalent backbone link but keeps non-backbone, modified, non-single, and non-topology
    const topoJob = bioemu2JobFromAf3Json({
      name: "topo",
      modelSeeds: [1],
      userCCD: MINI_ION_NO_COORDS("ZN") + MINI_ION_NO_COORDS("ZN_1"),
      residueTypeAliases: { ZN_1: "ZN" },
      modelResidueNumbering: { A: [10, 11, 20] },
      _bondsAreTopology: true,
      sequences: [
        { protein: { id: "A", sequence: "ACG" } },
        { ligand: { id: "B", ccdCodes: ["ZN"] } },
        { ligand: { id: "C", ccdCodes: ["ZN_1"] } },
      ],
      bondedAtomPairs: [
        [["A", 1, "C"], ["A", 2, "N"]],     // implicit backbone link -> stripped
        [["A", 1, "C"], ["A", 2, "N"]],     // double bond -> kept
        [["A", 1, "CA"], ["A", 3, "CA"]],   // non-adjacent -> kept
        [["A", 2, "SG"], ["B", 1, "ZN"]],   // metalc -> dropped
      ],
      bondedAtomTypes: ["covale", "covale", "covale", "metalc"],
      bondedAtomOrders: ["sing", "doub", "sing", "sing"],
    });
    expect(topoJob.bondedAtomPairs).toHaveLength(2);

    const { features, topology } = featuriseBioemu2(topoJob, {
      ccd: () => { throw new Error("unexpected CCD lookup"); },
    });
    // Chain A modelResidueNumbering [10, 11, 20] preserves chain origin 0 -> residue_index [0, 1, 10]
    expect([...features.residue_index.slice(0, 3)]).toEqual([0, 1, 10]);
    expect(topology.modelResidueIdx[topology.residueIdx.indexOf(2)]).toBe(10);
    // ZN and ZN_1 share one entity_id (neither is bonded after metalc exclusion)
    expect(features.entity_id[3]).toBe(features.entity_id[4]);
    expect(features.sym_id[3]).toBe(0);
    expect(features.sym_id[4]).toBe(1);
  });
});

// ---------------------------------------------------------------------------
// 3-way parity Round-2 fixes (Fixes 1..8)
// ---------------------------------------------------------------------------

const MINI_MSE = {
  code: "MSE",
  type: "L-PEPTIDE LINKING",
  parent: "MET",
  atoms: [
    { name: "N", element: 7, charge: 0, leaving: false, x: -1.4, y: 0.0, z: 0.0 },
    { name: "CA", element: 6, charge: 0, leaving: false, x: 0.0, y: 0.0, z: 0.0 },
    { name: "C", element: 6, charge: 0, leaving: false, x: 1.5, y: 0.0, z: 0.0 },
    { name: "O", element: 8, charge: 0, leaving: false, x: 2.0, y: 1.1, z: 0.0 },
    { name: "CB", element: 6, charge: 0, leaving: false, x: -0.5, y: -1.4, z: 0.0 },
    { name: "CG", element: 6, charge: 0, leaving: false, x: -0.5, y: -2.4, z: 1.1 },
    { name: "SE", element: 34, charge: 0, leaving: false, x: -1.2, y: -3.9, z: 0.5 },
    { name: "CE", element: 6, charge: 0, leaving: false, x: -2.8, y: -3.3, z: -0.2 },
    { name: "OXT", element: 8, charge: 0, leaving: true, x: 2.2, y: -1.0, z: 0.0 },
  ],
  bonds: [
    { from: 0, to: 1, order: 1 }, { from: 1, to: 2, order: 1 }, { from: 2, to: 3, order: 2 },
    { from: 1, to: 4, order: 1 }, { from: 4, to: 5, order: 1 }, { from: 5, to: 6, order: 1 },
    { from: 6, to: 7, order: 1 }, { from: 2, to: 8, order: 1 },
  ],
};

const MINI_ZN = {
  code: "ZN",
  type: "NON-POLYMER",
  atoms: [{ name: "ZN", element: 30, charge: 2, leaving: false, x: 0, y: 0, z: 0 }],
  bonds: [],
};

const MINI_CUSTOM_MOD_CIF = `data_XYZ
_chem_comp.id XYZ
_chem_comp.type "L-PEPTIDE LINKING"
_chem_comp.mon_nstd_parent_comp_id SER
_chem_comp.one_letter_code S
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
XYZ N N 0 N -1.4 0.0 0.0
XYZ CA C 0 N 0.0 0.0 0.0
XYZ C C 0 N 1.5 0.0 0.0
XYZ O O 0 N 2.0 1.1 0.0
XYZ CB C 0 N -0.5 -1.4 0.0
XYZ OG O 0 N -1.2 -1.8 1.0
XYZ OXT O 0 Y 2.2 -1.0 0.0
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
XYZ N CA SING
XYZ CA C SING
XYZ C O DOUB
XYZ CA CB SING
XYZ CB OG SING
XYZ C OXT SING
`;

function miniTemplateCif(resNames, revisionDate = "2015-06-01") {
  const polySeq = resNames.map((name, i) => `1 n ${name} ${i + 1}`).join("\n");
  const atoms = [];
  let atomId = 1;
  for (let i = 0; i < resNames.length; i += 1) {
    const x = i * 3.8;
    const name = resNames[i];
    atoms.push(`ATOM ${atomId++} N N . ${name} A 1 ${i + 1} ? ${(x - 1.2).toFixed(3)} 0.000 0.000 1.00 90.00 ${i + 1} A 1`);
    atoms.push(`ATOM ${atomId++} C CA . ${name} A 1 ${i + 1} ? ${x.toFixed(3)} 0.000 0.000 1.00 90.00 ${i + 1} A 1`);
    atoms.push(`ATOM ${atomId++} C C . ${name} A 1 ${i + 1} ? ${(x + 1.2).toFixed(3)} 0.000 0.000 1.00 90.00 ${i + 1} A 1`);
    if (name !== "GLY") {
      atoms.push(`ATOM ${atomId++} C CB . ${name} A 1 ${i + 1} ? ${x.toFixed(3)} 1.500 0.000 1.00 90.00 ${i + 1} A 1`);
    }
  }
  return `data_tpl
_pdbx_audit_revision_history.revision_date ${revisionDate}
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.hetero
_entity_poly_seq.mon_id
_entity_poly_seq.num
${polySeq}
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
${atoms.join("\n")}
`;
}

describe("Round-2 3-way parity fixes (Fixes 1-8)", () => {
  it("Fix 1: OPENDDE_V2 masks unknown polymer MSA/profile and fills all 4 empty template slots with GAP (21)", () => {
    const a3m = ">q\nAXG\n>h1\nACG\n>h2\nADG\n";
    const { batch } = af3BatchFromA3m("AXG", a3m, { ...featuriserDialect(OPENDDE_V2), seed: 1 });
    // X at token 1 keeps row 0 = UNK (20), rows >= 1 = GAP (31), deletionMean = 0
    expect(batch.aatype[1]).toBe(20);
    expect(batch.msa[1]).toBe(20);
    const T = batch.tokens;
    const rows = batch.msa.length / T;
    for (let r = 1; r < rows; r += 1) {
      expect(batch.msa[r * T + 1]).toBe(21);
    }
    expect(batch.deletionMean[1]).toBe(0);
    expect(batch.profile[1 * 31 + 20]).toBe(1 / rows);
    expect(batch.profile[1 * 31 + 21]).toBe((rows - 1) / rows);
    // Position 0 (known A) still reflects homologs
    expect(batch.msa[T + 0]).toBe(0);

    // CPU template embedder: OPENDDE_V2 fills all 4 empty slots with GAP=21 while OPENDDE fills only slot 0
    const C = 64, Q = 4, R = 31;
    const w2 = new Float32Array(R * C);
    w2[0 * C + 0] = 10;    // row 0 -> channel 0
    w2[21 * C + 1] = 10;   // row 21 (GAP) -> channel 1
    const weights = {
      channels: C, queryChannels: Q, blocks: [],
      queryEmbeddingNormScale: new Float32Array(Q).fill(1),
      queryEmbeddingNormOffset: new Float32Array(Q),
      templatePairEmbedding8: new Float32Array(Q * C),
      templatePairEmbedding0: new Float32Array(39 * C),
      templatePairEmbedding1: new Float32Array(C),
      templatePairEmbedding2: w2,
      templatePairEmbedding3: new Float32Array(R * C),
      templatePairEmbedding4: new Float32Array(C),
      templatePairEmbedding5: new Float32Array(C),
      templatePairEmbedding6: new Float32Array(C),
      templatePairEmbedding7: new Float32Array(C),
      outputLayerNormScale: new Float32Array(C).fill(1),
      outputLayerNormOffset: new Float32Array(C),
      outputLinear: new Float32Array(C * Q),
    };
    const runEmpty = (dialect) => {
      const slotsSeen = [];
      templateEmbedding({
        pair: new Float32Array(4 * Q),
        pairMask: new Float32Array(4).fill(1),
        multichainMask2d: new Float32Array([1, 1, 1, 1]),
        asymId: new Int32Array([1, 1]),
        templates: 4,
        tokens: 2,
        onSlot: (_slot, embedded) => { slotsSeen.push([embedded[0], embedded[1]]); },
      }, weights, dialect);
      return slotsSeen;
    };
    const v1Slots = runEmpty(OPENDDE);
    const v2Slots = runEmpty(OPENDDE_V2);
    expect(v1Slots[0][1]).toBeGreaterThan(v1Slots[0][0]); // slot 0 = GAP (21)
    expect(v1Slots[1][0]).toBeGreaterThan(v1Slots[1][1]); // slot 1 = row 0 on OPENDDE
    for (let s = 0; s < 4; s += 1) {
      expect(v2Slots[s][1]).toBeGreaterThan(v2Slots[s][0]); // all 4 slots = GAP (21) on OPENDDE_V2
    }
  });

  it("Fix 2: MSE matrix handles mseToMet (with SE->SD bond remap), atomizeMse, and stock AF3 one-token MSE", () => {
    expect(modificationProblem({ code: "MSE", position: 2 }, 3)).toBe(null);

    const activeElements = (b) => {
      const out = [];
      for (let i = 0; i < b.refMask.length; i += 1) if (b.refMask[i] !== 0) out.push(b.refElement[i]);
      return out;
    };

    // 1. mseToMet (Protenix2 / Boltz2 / OpenDDE): 1 token, MET atoms (SD element 16), SE bond remapped to SD
    const metMode = featuriseProtein("AMG", {
      ...featuriserDialect(PROTENIX2),
      ligands: [MINI_ZN],
      modifications: [{ chain: 0, position: 2, ...MINI_MSE }],
      bonds: [{ from: { asym: 0, residue: 2, atom: "SE" }, to: { asym: 1, residue: 1, atom: "ZN" } }],
    });
    expect(metMode.tokens).toBe(4);
    expect(metMode.aatype[1]).toBe(12); // MET
    expect(metMode.isLigand[1]).toBe(0);
    expect(activeElements(metMode).includes(34)).toBe(false); // no Se
    expect(activeElements(metMode).includes(16)).toBe(true);  // S (SD)
    // Bond was resolved (SE -> SD)
    expect(metMode.bondMatrix[1 * metMode.tokens + 3]).toBe(1);

    // 2. atomizeMse (RF3 / OpenBind-0 / Chai-1): atomized into 8 heavy atoms (internal OXT stripped)
    const rf3Mode = featuriseProtein("AMG", {
      ...featuriserDialect(ROSETTAFOLD3),
      modifications: [{ chain: 0, position: 2, ...MINI_MSE }],
    });
    expect(rf3Mode.tokens).toBe(2 + 8);
    expect(rf3Mode.aatype[1]).toBe(20); // UNK under RF3 atomizedUnknownRestype
    expect(activeElements(rf3Mode).includes(34)).toBe(true);

    const chaiMode = featuriseProtein("AMG", {
      ...featuriserDialect(CHAI1),
      modifications: [{ chain: 0, position: 2, ...MINI_MSE }],
    });
    expect(chaiMode.tokens).toBe(2 + 8);
    expect(chaiMode.aatype[1]).toBe(20); // UNK under Chai-1 atomizedUnknownRestype
    expect(activeElements(chaiMode).includes(34)).toBe(true);

    // 3. Stock AF3: 1 token, MET aatype, keeps SE atom, keeps C-terminal OXT on terminal MSE
    const af3Mode = featuriseProtein("AM", {
      ...featuriserDialect(ALPHAFOLD3),
      modifications: [{ chain: 0, position: 2, ...MINI_MSE }],
    });
    expect(af3Mode.tokens).toBe(2);
    expect(af3Mode.aatype[1]).toBe(12); // MET
    expect(activeElements(af3Mode).includes(34)).toBe(true); // Se preserved
    // 5 atoms for ALA + 9 atoms for C-terminal MSE (with OXT) = 14
    expect(activeElements(af3Mode).length).toBe(14);
  });

  it("Fix 3: dedupUnpairedMsa deduplicates duplicate unpaired rows for Protenix-family dialects and af3QueryOnlyPairing follows dedupeSelfMsa", () => {
    expect(featuriserDialect(PROTENIX2).af3QueryOnlyPairing).toBe(true);
    expect(featuriserDialect(MOL1).af3QueryOnlyPairing).toBe(true);
    expect(featuriserDialect(ALPHAFOLD3).af3QueryOnlyPairing).toBe(true);
    expect(featuriserDialect(OPENDDE).af3QueryOnlyPairing).toBe(false);
    expect(featuriserDialect(OPENDDE_V2).af3QueryOnlyPairing).toBe(false);

    const a3m = ">q\nACDEF\n>h1\nACDEG\n>h1_dup\nACDEG\n>h2\nACDEH\n";
    const af3Msa = af3MsaFromA3m(a3m, { dedupUnpairedMsa: false });
    const protenixMsa = af3MsaFromA3m(a3m, { dedupUnpairedMsa: true });
    expect(af3Msa.msa.length).toBe(4);
    expect(protenixMsa.msa.length).toBe(3);
  });

  it("Fix 4: ALPHAFOLD3 gates off userCCD parent lookup for unlisted mods while keeping MODIFIED_PARENTS and non-AF3 behavior", () => {
    const customMod = { ...parseCcdComponent(MINI_CUSTOM_MOD_CIF, "XYZ"), userCcd: true };
    expect(customMod.parent).toBe("SER");

    const af3Batch = featuriseProtein("ASG", {
      ...featuriserDialect(ALPHAFOLD3),
      modifications: [{ chain: 0, position: 2, ...customMod }],
    });
    // Under stock AF3, unlisted userCCD mod falls back to UNK (20) rather than userCCD parent SER (15)
    expect(af3Batch.aatype[1]).toBe(20);

    // Known MODIFIED_PARENTS code (SEP) still resolves to SER (15) even when coming from userCCD
    const sepFromUserCcd = { ...customMod, code: "SEP" };
    const af3Sep = featuriseProtein("ASG", {
      ...featuriserDialect(ALPHAFOLD3),
      modifications: [{ chain: 0, position: 2, ...sepFromUserCcd }],
    });
    expect(af3Sep.aatype[1]).toBe(15);

    const if2Batch = featuriseProtein("ASG", {
      ...featuriserDialect(INTELLIFOLD2),
      modifications: [{ chain: 0, position: 2, ...customMod }],
    });
    // Non-AF3 dialects still use userCCD parent -> SER (15)
    expect(if2Batch.aatype[1]).toBe(15);
  });

  it("Fix 5: protenixMsaDnaUnknown maps DNA unknown 30 -> 31 in msa for Protenix-family dialects while leaving profile intact", () => {
    const { batch: protenixDna } = af3BatchFromA3m("ANT", "", {
      ...featuriserDialect(PROTENIX2),
      chainKinds: ["dna"],
      seed: 1,
    });
    expect(protenixDna.aatype[1]).toBe(30);
    expect(protenixDna.msa[1]).toBe(31);
    expect(protenixDna.profile[1 * 31 + 30]).toBe(1);

    const { batch: af3Dna } = af3BatchFromA3m("ANT", "", {
      ...featuriserDialect(ALPHAFOLD3),
      chainKinds: ["dna"],
      seed: 1,
    });
    expect(af3Dna.msa[1]).toBe(30);
  });

  it("Fix 6: metalc bonds exclude covalent leaving-atom stripping & bondMatrix while RF3 atomizes metal-bonded residues", () => {
    const metalBond = [{ from: { asym: 0, residue: 2, atom: "SG" }, to: { asym: 1, residue: 1, atom: "ZN" }, type: "metalc" }];

    // Stock AF3: no bondMatrix edge, CYS not atomized
    const af3 = featuriseProtein("ACG", {
      ...featuriserDialect(ALPHAFOLD3),
      ligands: [MINI_ZN],
      bonds: metalBond,
    });
    expect(af3.tokens).toBe(4);
    expect(af3.bondMatrix).toBe(undefined);

    // RF3: CYS (6 heavy atoms) IS atomized via metalc and assigned to ZN's pn_unit (asymId/entityId)
    const rf3 = featuriseProtein("ACG", {
      ...featuriserDialect(ROSETTAFOLD3),
      ligands: [MINI_ZN],
      bonds: metalBond,
      chainIds: ["A", "B"],
    });
    expect(rf3.tokens).toBe(2 + 6 + 1);
    // No covalent declaredBondMatrix, and RF3 retains the coordination edge symmetrically in token_bonds
    expect(rf3.declaredBondMatrix).toBe(undefined);
    const znTok = rf3.tokens - 1;
    let znLinks = 0;
    for (let t = 0; t < znTok; t += 1) {
      expect(rf3.bondMatrix[znTok * rf3.tokens + t]).toBe(rf3.bondMatrix[t * rf3.tokens + znTok]);
      if (rf3.bondMatrix[znTok * rf3.tokens + t] === 1) znLinks += 1;
    }
    expect(znLinks).toBe(1);
    // Atomized CYS tokens joined ZN's asymId
    expect(rf3.asymId[1]).toBe(rf3.asymId[znTok]);
  });

  it("Fix 6b: openbind0 keeps both query MSA rows on heteromers without af3QueryOnlyPairing", () => {
    const ob = featuriserDialect(OPENBIND0);
    expect(ob.dedupeSelfMsa).toBe(false);
    expect(ob.af3QueryOnlyPairing).toBe(false);
    const { batch } = af3BatchFromA3m("ACHCG:AHCGA", null, {
      chainKinds: ["protein", "protein"],
      ...ob,
    });
    expect(batch.sequences).toBe(2);
  });

  it("Fix 7: template prefilter, hitLetter, realign='whole_chain', rank, and coordinateTarget bypass match JAX template_policy", () => {
    const res12 = ["ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "ILE", "LYS", "LEU", "MET", "ASN"];
    const query12 = "ACDEFGHIKLMN";
    // 1. Date cutoff (> 2021-09-30 rejected by prefilter)
    const postCutoff = miniTemplateCif(res12, "2022-01-15");
    expect(buildTemplate({
      text: postCutoff,
      query: "ACDEFGHIKLAA",
      tokens: 12,
      mapping: Array.from({ length: 10 }, (_, i) => [i, i]),
      policy: templatePolicyFor(PROTENIX2),
    })).toBe(null);

    // 2. Self-hit filter (hit in query && len(hit)/len(query) > 0.95) rejected by prefilter
    const oldExact = miniTemplateCif(res12, "2019-05-01");
    expect(buildTemplate({
      text: oldExact,
      query: query12,
      tokens: 12,
      mapping: Array.from({ length: 12 }, (_, i) => [i, i]),
      policy: templatePolicyFor(PROTENIX2),
    })).toBe(null);

    // 3. coordinateTarget bypasses prefilter/date cutoff/self-hit
    const targetBuilt = buildTemplate({
      text: postCutoff,
      query: query12,
      tokens: 12,
      mapping: Array.from({ length: 12 }, (_, i) => [i, i]),
      coordinateTarget: true,
      policy: templatePolicyFor(PROTENIX2),
    });
    expect(targetBuilt !== null).toBe(true);
    expect(targetBuilt.coverage.residues).toBe(12);

    // 4. realign="whole_chain" (Boltz2 / OpenBind-0) expands a partial 5-res JSON mapping to all 12 residues
    const boltzBuilt = buildTemplate({
      text: oldExact,
      query: query12,
      tokens: 12,
      mapping: [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
      policy: templatePolicyFor(BOLTZ2),
    });
    expect(boltzBuilt.coverage.residues).toBe(12);

    // 5. rank (OpenBind-0): computes score and rejects low-identity templates (< 0.1)
    const openbindGood = buildTemplate({
      text: oldExact,
      query: query12,
      tokens: 12,
      policy: templatePolicyFor(OPENBIND0),
    });
    expect(openbindGood.rankScore).toBe(1);
    const openbindBad = buildTemplate({
      text: oldExact,
      query: "WWWWWWWWWWWW",
      tokens: 12,
      policy: templatePolicyFor(OPENBIND0),
    });
    expect(openbindBad).toBe(null);

    // 6. hitLetter ("X" vs "parent") and MSE -> "M"
    const modCif = miniTemplateCif(["ALA", "MSE", "SEP"], "2018-01-01");
    expect(templateSeqres(modCif, { residues: [], polySeq: [[1, "ALA"], [2, "MSE"], [3, "SEP"]] }, "X").seqres)
      .toBe("AMX");
    expect(templateSeqres(modCif, { residues: [], polySeq: [[1, "ALA"], [2, "MSE"], [3, "SEP"]] }, "parent").seqres)
      .toBe("AMS");
    expect(globalAlign("ACDEF", "ACXEF").length).toBe(5);

    // 7. Per-chain seen dedup drops duplicate processed hit under prefilter
    const seen = new Set();
    const partialQuery = "ACDEFGHIKLWW"; // 10/12 = 0.833 (passes self-hit > 0.95 check)
    const first = buildTemplate({
      text: oldExact, query: partialQuery, tokens: 12,
      mapping: Array.from({ length: 10 }, (_, i) => [i, i]),
      policy: templatePolicyFor(PROTENIX2), seen,
    });
    const dup = buildTemplate({
      text: oldExact, query: partialQuery, tokens: 12,
      mapping: Array.from({ length: 10 }, (_, i) => [i, i]),
      policy: templatePolicyFor(PROTENIX2), seen,
    });
    expect(first !== null).toBe(true);
    expect(dup).toBe(null);
  });

  it("Fix 8: sorts chains in AF3 reverse-spreadsheet mmCIF order (A..Z, AA, BA, ..., AB) in jobFromJson and liftJobTemplates", () => {
    const raw = {
      name: "chain_order",
      dialect: "alphafold3",
      version: 2,
      modelSeeds: [1],
      sequences: [
        { protein: { id: "AB", sequence: "AAAA" } },
        { protein: { id: "BA", sequence: "CCCC" } },
        { protein: { id: "AA", sequence: "DDDD", templates: [{ mmcif: "data_x\n", coordinateTarget: true }] } },
        { protein: { id: "A", sequence: "EEEE" } },
        { ligand: { id: "Z", ccdCodes: ["ZN"] } },
        { ligand: { id: "M", ccdCodes: ["MG"] } },
        { ligand: { id: "F", ccdCodes: ["FE"] } },
        { ligand: { id: "H", ccdCodes: ["HEM"] } },
      ],
    };
    const lifted = liftJobTemplates(JSON.parse(JSON.stringify(raw)));
    // Polymer order: A (0), AA (1), BA (2), AB (3) -> AA's template lands on chain 1 with coordinateTarget
    expect(lifted[0][0].chain).toBe(1);
    expect(lifted[0][0].coordinateTarget).toBe(true);

    const parsed = jobFromJson(JSON.stringify(raw));
    const expanded = expandEntities(parsed.entities);
    expect(expanded.chainIds).toEqual(["A", "AA", "BA", "AB", "F", "H", "M", "Z"]);
  });

  it("Fix 9: ESMFold2 ligandAllLeavingWhenBonded, DNA/RNA freeResidue, RF3 ligand aatype, and BioEmu2 cyclic/template guards", () => {
    // 1. ligandAllLeavingWhenBonded strips all leaving atoms on a bonded ligand (including non-adjacent ones)
    const twoLeaving = parseCcdComponent(`data_LGX
_chem_comp.id LGX
_chem_comp.type NON-POLYMER
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1 C 0 N 0.0 0.0 0.0
C2 C 0 N 1.5 0.0 0.0
O1 O 0 Y 0.0 1.4 0.0
O2 O 0 Y 2.9 0.0 0.0
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
C1 C2 SING
C1 O1 SING
C2 O2 SING
`);
    const bond = [{ from: { asym: 0, residue: 1, atom: "CB" }, to: { asym: 1, residue: 1, atom: "C1" } }];
    const px = featuriseProtein("AA", { ...featuriserDialect(PROTENIX2), ligands: [twoLeaving], bonds: bond });
    expect(px.tokens).toBe(5);
    const ef2 = featuriseForEsmfold2({ sequence: "AA", ligands: [twoLeaving], bonds: bond });
    expect(ef2.tokens).toBe(4);

    // 2. DNA/RNA freeResidue under ccdRestype
    const rnaA = parseCcdComponent(STANDARD_COMPONENTS.A);
    const freeRna = featuriseProtein("AA", { ...featuriserDialect(PROTENIX2), ligands: [rnaA] });
    expect(freeRna.tokens).toBe(3);
    expect(freeRna.isRna[2]).toBe(1);
    expect(freeRna.isLigand[2]).toBe(0);
    expect(freeRna.aatype[2]).toBe(22);

    // 3. RF3 ligand aatype: non-polymer -> UNK(20), standard-residue ligand keeps residue type
    const ala = parseCcdComponent(STANDARD_COMPONENTS.ALA);
    const rf3 = featuriseProtein("AA", { ...featuriserDialect(ROSETTAFOLD3), ligands: [twoLeaving, ala] });
    expect(rf3.aatype[2]).toBe(20);
    expect(rf3.aatype[2 + twoLeaving.atoms.length]).toBe(0);

    // 4. BioEmu2 rejects cyclic chains and non-empty templates
    expect(() => bioemu2JobFromAf3Json({
      name: "cyc", modelSeeds: [1],
      sequences: [{ protein: { id: "A", sequence: "ACG", cyclic: true } }],
    })).toThrow(/cyclic/);
    expect(() => bioemu2JobFromAf3Json({
      name: "tpl", modelSeeds: [1],
      sequences: [{ protein: { id: "A", sequence: "ACG", templates: [{ mmcif: "data_x\n" }] } }],
    })).toThrow(/template/);
  });
});
