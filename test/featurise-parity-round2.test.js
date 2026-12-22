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
import { jobFromJson } from "../fold/input/job-json.js";
import {
  ALPHAFOLD3, BOLTZ2, CHAI1, MOL1, OPENDDE, PROTENIX2, ROSETTAFOLD3,
  featuriserDialect,
} from "../shared/af3/dialect.js";
import { af3BatchFromA3m } from "../shared/af3/featurise/batch.js";
import {
  ligandChain, loopOf, parseCcdComponent, userCcdCodes, userCcdMap,
} from "../shared/af3/featurise/ccd-component.js";
import { applyRf3Msa } from "../shared/af3/featurise/family-msa.js";
import { featuriseProtein } from "../shared/af3/featurise/featurise.js";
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
  it("validates bondedAtomTypes/Orders, drops metalc bonds, and validates modelResidueNumbering in jobFromJson", () => {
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
    expect(bondRows).toHaveLength(1);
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
