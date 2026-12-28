// Regression tests for Wave 5 cross-implementation parity bugs (JS-side fixes).
import { describe, it } from "node:test";
import assert from "node:assert/strict";

import { af3BatchFromA3m } from "../shared/af3/featurise/batch.js";
import { dialectFor, featuriserDialect } from "../shared/af3/dialect.js";
import { parseCcdComponent, userCcdCodes } from "../shared/af3/featurise/ccd-component.js";
import { jobFromJson } from "../fold/input/job-json.js";
import { parseSimpleYaml } from "../shared/bioemu2/potentials-yaml.js";
import { potentialSpecs } from "../shared/bioemu2/potentials.js";
import { makeQueryOnlyFeatures } from "../shared/input/query-only-features.js";
import { makeA3mFeatures } from "../shared/input/a3m-features.js";
import { parseCIFAtoms } from "../shared/input/mmcif-atoms.js";
import { parseAtoms as mpnnParseAtoms, parseCIFAtoms as mpnnParseCIFAtoms, parseCIFModres as mpnnParseCIFModres, parsePDBAtoms as mpnnParsePDBAtoms } from "../cpu/design/mpnn/pdb.js";
import { parseCifBlock, parseCifToAtomArray } from "../shared/rfd4p/pipeline/cif.js";
import { alphaCarbons, coordinateAtoms } from "../shared/heads/superpose-pdb.js";
import { chainResidues } from "../shared/af3/featurise/template-input.js";
import { superposePdbOnto } from "../fold/output/pdb-superpose.js";
import { superpose as gpuSuperpose } from "../tools/gpu/superpose.js";
import { reduceTmScore, tokenFrameMask } from "../shared/heads/tm-score.js";

const MINI_MSE_CIF = `data_MSE
_chem_comp.id MSE
_chem_comp.type "L-PEPTIDE LINKING"
_chem_comp.mon_nstd_parent_comp_id MET
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
N   N  0 N  0.000  0.000  0.000
CA  C  0 N  1.458  0.000  0.000
C   C  0 N  2.009  1.420  0.000
O   O  0 N  1.251  2.390  0.000
CB  C  0 N  1.988 -0.770 -1.210
CG  C  0 N  3.510 -0.770 -1.210
SE  SE 0 N  4.200 -2.500 -1.210
CE  C  0 N  6.100 -2.200 -1.210
OXT O  0 Y  3.350  1.540  0.000
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
N CA SING
CA C SING
C O DOUB
CA CB SING
CB CG SING
CG SE SING
SE CE SING
C OXT SING
`;

const MINI_SEP_CIF = `data_SEP
_chem_comp.id SEP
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
N   N 0 N  0.000  0.000  0.000
CA  C 0 N  1.458  0.000  0.000
C   C 0 N  2.009  1.420  0.000
O   O 0 N  1.251  2.390  0.000
CB  C 0 N  1.988 -0.770 -1.210
OG  O 0 N  3.400 -0.770 -1.210
P   P 0 N  4.200 -2.100 -1.210
O1P O 0 N  5.650 -1.800 -1.210
O2P O 0 N  3.750 -3.100 -0.200
O3P O 0 N  3.750 -2.500 -2.600
OXT O 0 Y  3.350  1.540  0.000
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
N CA SING
CA C SING
C O DOUB
CA CB SING
CB OG SING
OG P SING
P O1P DOUB
P O2P SING
P O3P SING
C OXT SING
`;

describe("W5P-02: Chai-1 drops C-terminal OXT on modified protein residues", () => {
  it("drops OXT at the C-terminus for chai1 while preserving it for alphafold3/rosettafold3", () => {
    const mse = parseCcdComponent(MINI_MSE_CIF);
    const mod = { chain: 0, position: 3, ...mse };
    // Chai-1 atomises C-terminal MSE to 8 heavy atoms (no OXT) -> 2 standard + 8 = 10 tokens.
    const chai = af3BatchFromA3m("ACM", null, {
      chainKinds: ["protein"],
      modifications: [mod],
      ...featuriserDialect(dialectFor("chai1")),
    }).batch;
    assert.equal(chai.tokens, 10);

    // RoseTTAFold3 keeps OXT at the C-terminus (9 heavy atoms -> 2 + 9 = 11 tokens).
    const rf3 = af3BatchFromA3m("ACM", null, {
      chainKinds: ["protein"],
      modifications: [mod],
      ...featuriserDialect(dialectFor("rosettafold3")),
    }).batch;
    assert.equal(rf3.tokens, 11);
  });
});

describe("W5P-03: userCCD loop_ _chem_comp.id and uppercase DATA_ headers", () => {
  const LOOP_CCD = `data_comp_MYL
loop_
_chem_comp.id
_chem_comp.three_letter_code
_chem_comp.type
MYL MYL NON-POLYMER
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.model_Cartn_x
_chem_comp_atom.model_Cartn_y
_chem_comp_atom.model_Cartn_z
C1 C 0 0.0 0.0 0.0
O1 O 0 1.2 0.0 0.0
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
C1 O1 DOUB
`;

  const UPPER_CCD = `DATA_MYU
_CHEM_COMP.ID MYU
_CHEM_COMP.TYPE "D-saccharide, beta linking"
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.model_Cartn_x
_chem_comp_atom.model_Cartn_y
_chem_comp_atom.model_Cartn_z
C1 C 0 0.0 0.0 0.0
O1 O 0 1.4 0.0 0.0
`;

  it("extracts codes and parses components from loop_ _chem_comp and uppercase DATA_ blocks", () => {
    for (const [label, cif, expectedCode, expectedGlycan] of [
      ["loop_ _chem_comp", LOOP_CCD, "MYL", false],
      ["uppercase DATA_", UPPER_CCD, "MYU", true],
    ]) {
      assert.deepEqual(userCcdCodes(cif), [expectedCode], label);
      const comp = parseCcdComponent(cif);
      assert.equal(comp.code, expectedCode, label);
      assert.equal(comp.glycan, expectedGlycan, label);
      assert.equal(comp.atoms.length, 2, label);

      const job = jobFromJson(JSON.stringify({
        name: label,
        dialect: "alphafold3",
        version: 4,
        modelSeeds: [1],
        sequences: [
          { protein: { id: "A", sequence: "ACDE" } },
          { ligand: { id: "B", ccdCodes: [expectedCode] } },
        ],
        userCCD: cif,
      }));
      assert.equal(job.userCcd, cif, label);
    }
  });

  it("handles multiline semicolon _chem_comp fields and next-line wrapped scalar values", () => {
    const wrapped = [
      "data_MYW",
      "_chem_comp.id MYW",
      "_chem_comp.name",
      ";",
      "a long multiline name",
      "loop_",
      "_chem_comp_atom.atom_id",
      ";",
      "_chem_comp.type",
      '"D-saccharide, beta linking"',
      "_chem_comp.mon_nstd_parent_comp_id ?",
      "_chem_comp.one_letter_code ?",
      "loop_",
      "_chem_comp_atom.atom_id",
      "_chem_comp_atom.type_symbol",
      "_chem_comp_atom.charge",
      "_chem_comp_atom.model_Cartn_x",
      "_chem_comp_atom.model_Cartn_y",
      "_chem_comp_atom.model_Cartn_z",
      "C1 C 0 0.0 0.0 0.0",
      "O1 O 0 1.4 0.0 0.0",
      "loop_",
      "_chem_comp_bond.atom_id_1",
      "_chem_comp_bond.atom_id_2",
      "_chem_comp_bond.value_order",
      "C1 O1 SING",
    ].join("\n") + "\n";

    assert.deepEqual(userCcdCodes(wrapped), ["MYW"]);
    const comp = parseCcdComponent(wrapped);
    assert.equal(comp.code, "MYW");
    assert.equal(comp.glycan, true);
    assert.equal(comp.atoms.length, 2);
    assert.deepEqual(comp.bonds, [{ from: 0, to: 1, order: 1 }]);
  });

  it("parses all-uppercase DATA_MYU with uppercase _CHEM_COMP_ATOM and _CHEM_COMP_BOND headers", () => {
    const allUpper = [
      "DATA_MYU",
      "_CHEM_COMP.ID MYU",
      '_CHEM_COMP.TYPE "D-saccharide, beta linking"',
      "LOOP_",
      "_CHEM_COMP_ATOM.ATOM_ID",
      "_CHEM_COMP_ATOM.TYPE_SYMBOL",
      "_CHEM_COMP_ATOM.CHARGE",
      "_CHEM_COMP_ATOM.PDBX_LEAVING_ATOM_FLAG",
      "_CHEM_COMP_ATOM.MODEL_CARTN_X",
      "_CHEM_COMP_ATOM.MODEL_CARTN_Y",
      "_CHEM_COMP_ATOM.MODEL_CARTN_Z",
      "C1 C 0 N 0.0 0.0 0.0",
      "O1 O -1 Y 1.4 0.0 0.0",
      "LOOP_",
      "_CHEM_COMP_BOND.ATOM_ID_1",
      "_CHEM_COMP_BOND.ATOM_ID_2",
      "_CHEM_COMP_BOND.VALUE_ORDER",
      "_CHEM_COMP_BOND.PDBX_AROMATIC_FLAG",
      "C1 O1 DOUB N",
    ].join("\n") + "\n";

    assert.deepEqual(userCcdCodes(allUpper), ["MYU"]);
    const comp = parseCcdComponent(allUpper);
    assert.equal(comp.code, "MYU");
    assert.equal(comp.glycan, true);
    assert.deepEqual(comp.atoms.map((a) => [a.name, a.element, a.charge, a.leaving]), [
      ["C1", 6, 0, false],
      ["O1", 8, -1, true],
    ]);
    assert.deepEqual(comp.bonds, [{ from: 0, to: 1, order: 2 }]);
  });
});

describe("W5P-04a & W5P-04c: MSA query-row deduplication for boltz2 modified residues and protenix2 query-only heteromers", () => {
  it("deduplicates query-only MSA on boltz2 with one-token modified residues (W5P-04a)", () => {
    const sep = parseCcdComponent(MINI_SEP_CIF);
    const batch = af3BatchFromA3m("ASDE", ">q\nASDE\n", {
      chainKinds: ["protein"],
      modifications: [{ chain: 0, position: 2, ...sep }],
      ...featuriserDialect(dialectFor("boltz2")),
    }).batch;
    assert.equal(batch.sequences, 1);
  });

  it("deduplicates query-only heteromer MSA on protenix2 (W5P-04c)", () => {
    const batch = af3BatchFromA3m("ACDE:FGHI", {
      unpaired: ">q\nACDEFGHI\n",
      paired: "",
    }, {
      chainKinds: ["protein", "protein"],
      ...featuriserDialect(dialectFor("protenix2")),
    }).batch;
    assert.equal(batch.sequences, 1);
  });
});

describe("W5P-07: BioEmu2 steering YAML multi-space `-`, overflow rejection, and schedule validation", () => {
  it("parses block sequence items with multiple spaces after `-`", () => {
    const parsed = parseSimpleYaml("potentials:\n  -   _target_: BondLengthPotential\n      sigma_tolerance: 6.0\n      parameters:\n        guidance_weight: 0.1\n");
    const specs = potentialSpecs(parsed);
    assert.equal(specs.length, 1);
    assert.equal(specs[0][0], "BondLengthPotential");
    assert.equal(specs[0][2].sigma_tolerance, 6.0);
  });

  it("rejects overflowing numeric literals while still accepting explicit .inf on sigma_tolerance", () => {
    assert.throws(() => parseSimpleYaml("x: 1e400\n"), /overflow/);
    const infYaml = parseSimpleYaml("potentials:\n  - _target_: BondLengthPotential\n    sigma_tolerance: .inf\n    parameters:\n      guidance_weight: 0.1\n");
    const specs = potentialSpecs(infYaml);
    assert.equal(specs[0][2].sigma_tolerance, Infinity);
  });

  it("rejects non-numeric/non-finite schedule params and bad sigma_tolerance", () => {
    const badSpecs = [
      {
        label: "string sigma_tolerance",
        raw: { potentials: [{ _target_: "BondLengthPotential", sigma_tolerance: "bad", parameters: { guidance_weight: 0.1 } }] },
      },
      {
        label: "NaN sigma_tolerance",
        raw: { potentials: [{ _target_: "BondLengthPotential", sigma_tolerance: NaN, parameters: { guidance_weight: 0.1 } }] },
      },
      {
        label: "string alpha in ExponentialInterpolation",
        raw: {
          potentials: [{
            _target_: "SymmetricChainCOMPotential",
            parameters: {
              buffer: { _target_: "ExponentialInterpolation", start_t: 0, end_t: 1, start_val: 0, end_val: 1, alpha: "abc" },
            },
          }],
        },
      },
      {
        label: "non-finite threshold in PiecewiseStepFunction",
        raw: {
          potentials: [{
            _target_: "SymmetricChainCOMPotential",
            parameters: {
              buffer: { _target_: "PiecewiseStepFunction", thresholds: [Infinity], values: [1.0] },
            },
          }],
        },
      },
      {
        label: "string scalar parameter",
        raw: { potentials: [{ _target_: "SymmetricChainCOMPotential", parameters: { buffer: "1.0" } }] },
      },
    ];
    for (const { label, raw } of badSpecs) {
      assert.throws(() => potentialSpecs(raw), label);
    }
  });
});

describe("W5P-08: AF2 makeQueryOnlyFeatures accepts B/Z/U/J/O matching makeA3mFeatures", () => {
  it("resolves ambiguity codes identically to makeA3mFeatures", () => {
    const tables = {
      atom37ToAtom14: new Float32Array(21 * 37),
      atom37Mask: new Float32Array(21 * 37),
    };
    const seq = "ACDEFGHIKLMNPQRSTVWYBZUJOX";
    const qOnly = makeQueryOnlyFeatures(seq, tables)[0];
    const fromA3m = makeA3mFeatures(`>query\n${seq}\n`, tables)[0];
    assert.deepEqual(Array.from(qOnly.aatype), Array.from(fromA3m.aatype));
    // B->D(3), Z->E(6), U->C(4), J->X(20), O->X(20), X->X(20)
    assert.deepEqual(Array.from(qOnly.aatype.slice(20)), [3, 6, 4, 20, 20, 20]);
  });
});

describe("W5P-10: MPNN PDB/mmCIF parser parity with shared/input/mmcif-atoms.js", () => {
  it("handles wrapped rows, inline comments, dot/question auth fallback, uppercase DATA_, and dot occupancy", () => {
    const cif = [
      "DATA_FIRST",
      "loop_",
      "_ATOM_SITE.group_PDB",
      "_atom_site.id",
      "_atom_site.type_symbol",
      "_atom_site.label_atom_id",
      "_atom_site.label_alt_id",
      "_atom_site.label_comp_id",
      "_atom_site.label_asym_id",
      "_atom_site.label_seq_id",
      "_atom_site.auth_asym_id",
      "_atom_site.auth_seq_id",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "_atom_site.occupancy",
      "_atom_site.pdbx_PDB_model_num",
      "ATOM 1 C \"C1'\" . DA A 1 . ?",
      "  1.0 2.0 3.0 . 1 # inline comment",
      "ATOM 2 C CA . ALA A 2 A 2 ? 5.0 6.0 0.0 1",
      "DATA_SECOND",
      "loop_",
      "_atom_site.group_PDB",
      "_atom_site.label_atom_id",
      "_atom_site.label_comp_id",
      "_atom_site.label_asym_id",
      "_atom_site.label_seq_id",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "_atom_site.type_symbol",
      "ATOM CA GLY B 1 9.0 8.0 7.0 C",
    ].join("\n") + "\n";

    const shared = parseCIFAtoms(cif);
    const mpnn = mpnnParseCIFAtoms(cif);
    const viaDetect = mpnnParseAtoms(cif).atoms;
    assert.equal(shared.length, 1);
    assert.deepEqual(mpnn, shared);
    assert.deepEqual(viaDetect, shared);
    assert.equal(shared[0].name, "C1'");
    assert.equal(shared[0].chain, "A");
    assert.equal(shared[0].resSeq, 1);
    assert.equal(shared[0].occupancy, 1);
  });

  it("defaults blank PDB occupancy to 1 and skips non-finite PDB coordinates", () => {
    const pdb = [
      "ATOM      1  CA  ALA A   1       1.000   2.000   3.000",
      "ATOM      2  CA  GLY A   2       4.000   5.000",
      "ATOM      3  CA  VAL A   3       bad     2.000   3.000  1.00 50.00           C",
      "ATOM      4  CA  SER A   4       7.000   8.000   9.000  0.00 50.00           C",
      "END",
    ].join("\n") + "\n";
    const atoms = mpnnParsePDBAtoms(pdb);
    assert.equal(atoms.length, 2);
    assert.equal(atoms[0].resName, "ALA");
    assert.equal(atoms[0].occupancy, 1);
    assert.equal(atoms[1].resName, "SER");
    assert.equal(atoms[1].occupancy, 0);
  });

  it("strips inline # comments outside quotes in parseCIFModres (key-value and loop)", () => {
    const kv = [
      "data_kv",
      "_chem_comp.id MSE # inline comment",
      "_chem_comp.mon_nstd_parent_comp_id MET # parent",
    ].join("\n") + "\n";
    assert.equal(mpnnParseCIFModres(kv).get("MSE"), "MET");

    const looped = [
      "data_loop",
      "loop_ # comment",
      "_pdbx_struct_mod_residue.details",
      "_pdbx_struct_mod_residue.comp_id",
      "_pdbx_struct_mod_residue.parent_comp_id",
      '"note # inside quotes" SEP SER # trailing comment',
      ". TPO THR # second row",
    ].join("\n") + "\n";
    const modres = mpnnParseCIFModres(looped);
    assert.equal(modres.get("SEP"), "SER");
    assert.equal(modres.get("TPO"), "THR");
  });
});

describe("W5P-11: RFD4P CIF parser canonicalizes mixed-case category and column names", () => {
  it("merges _ATOM_SITE and _atom_site columns into canonical atom_site", () => {
    const cif = [
      "data_mixed",
      "loop_",
      "_ATOM_SITE.group_PDB",
      "_atom_site.id",
      "_ATOM_SITE.type_symbol",
      "_atom_site.label_atom_id",
      "_atom_site.label_comp_id",
      "_atom_site.label_asym_id",
      "_atom_site.label_seq_id",
      "_ATOM_SITE.cartn_x",
      "_atom_site.Cartn_y",
      "_ATOM_SITE.CARTN_Z",
      "_atom_site.pdbx_pdb_model_num",
      "ATOM 1 C CA ALA A 1 1.0 2.0 3.0 1",
    ].join("\n") + "\n";
    const block = parseCifBlock(cif);
    assert.equal(block.ATOM_SITE, undefined);
    assert.ok(block.atom_site);
    assert.deepEqual(block.atom_site.group_PDB, ["ATOM"]);
    assert.deepEqual(block.atom_site.Cartn_x, ["1.0"]);
    assert.deepEqual(block.atom_site.Cartn_z, ["3.0"]);
    assert.deepEqual(block.atom_site.pdbx_PDB_model_num, ["1"]);
    const arr = parseCifToAtomArray(cif);
    assert.equal(arr.nAtoms, 1);
    assert.deepEqual(arr.coord[0], [1, 2, 3]);
  });

  it("preserves _struct_conn insertion-code disambiguation between A:CYS:98 and A:CYS:98A", () => {
    const cif = [
      "data_inscode_conn",
      "loop_",
      "_atom_site.group_PDB",
      "_atom_site.id",
      "_atom_site.type_symbol",
      "_atom_site.label_atom_id",
      "_atom_site.label_comp_id",
      "_atom_site.label_asym_id",
      "_atom_site.label_seq_id",
      "_atom_site.pdbx_PDB_ins_code",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "_atom_site.pdbx_PDB_model_num",
      "ATOM 1 S SG CYS A 98 ? 0.0 0.0 0.0 1",
      "ATOM 2 S SG CYS A 98 A 10.0 0.0 0.0 1",
      "ATOM 3 S SG CYS B 20 ? 0.0 2.0 0.0 1",
      "loop_",
      "_struct_conn.id",
      "_struct_conn.conn_type_id",
      "_struct_conn.ptnr1_label_asym_id",
      "_struct_conn.ptnr1_label_comp_id",
      "_struct_conn.ptnr1_label_seq_id",
      "_struct_conn.ptnr1_label_atom_id",
      "_struct_conn.pdbx_ptnr1_PDB_ins_code",
      "_struct_conn.ptnr2_label_asym_id",
      "_struct_conn.ptnr2_label_comp_id",
      "_struct_conn.ptnr2_label_seq_id",
      "_struct_conn.ptnr2_label_atom_id",
      "_struct_conn.pdbx_ptnr2_pdb_ins_code",
      "disulf1 covale A CYS 98 SG ? B CYS 20 SG ?",
    ].join("\n") + "\n";

    const block = parseCifBlock(cif);
    assert.deepEqual(block.struct_conn.pdbx_ptnr1_PDB_ins_code, ["?"]);
    assert.deepEqual(block.struct_conn.pdbx_ptnr2_PDB_ins_code, ["?"]);

    const arr = parseCifToAtomArray(cif);
    // Atom 0 is A:CYS:98 (no ins code), Atom 1 is A:CYS:98A, Atom 2 is B:CYS:20.
    // The bond must connect 0 <-> 2, NOT 1 <-> 2.
    assert.ok(arr.bonds.some(([u, v]) => u === 0 && v === 2), "expected bond between A:CYS:98 (0) and B:CYS:20 (2)");
    assert.ok(!arr.bonds.some(([u, v]) => u === 1 && v === 2), "must not bond A:CYS:98A (1) to B:CYS:20 (2)");
  });
});

describe("W5P-12: PDB alphaCarbons HETATM filtering and ENDMDL stopping", () => {
  it("excludes calcium HETATM ions from alphaCarbons while retaining MSE", () => {
    const pdb = [
      "ATOM      1  N   ALA A   1       1.000   2.000   3.000  1.00 50.00           N",
      "ATOM      2  CA  ALA A   1       2.000   2.000   3.000  1.00 50.00           C",
      "HETATM    3  N   MSE A   2       4.000   2.000   3.000  1.00 60.00           N",
      "HETATM    4  CA  MSE A   2       5.000   2.000   3.000  1.00 60.00           C",
      "HETATM    5 CA    CA A 101      10.000  11.000  12.000  1.00 20.00          CA",
      "END",
    ].join("\n") + "\n";
    const atoms = coordinateAtoms(pdb);
    const cas = alphaCarbons(atoms, (ch) => ch === "A");
    assert.deepEqual(cas.map((i) => atoms.residueNames[i]), ["ALA", "MSE"]);
  });

  it("stops at ENDMDL in coordinateAtoms, chainResidues, and superposePdbOnto", () => {
    const multi = [
      "MODEL        1",
      "ATOM      1  N   ALA A   1       1.000   2.000   3.000  1.00 50.00           N",
      "ATOM      2  CA  ALA A   1       2.000   2.000   3.000  1.00 50.00           C",
      "ATOM      3  C   ALA A   1       3.000   2.000   3.000  1.00 50.00           C",
      "ATOM      4  O   ALA A   1       3.500   3.000   3.000  1.00 50.00           O",
      "ENDMDL",
      "MODEL        2",
      "ATOM      1  N   GLY A   2      11.000  12.000  13.000  1.00 50.00           N",
      "ATOM      2  CA  GLY A   2      12.000  12.000  13.000  1.00 50.00           C",
      "ENDMDL",
      "END",
    ].join("\n") + "\n";
    assert.equal(coordinateAtoms(multi).points.length, 4);
    assert.equal(chainResidues(multi).sequence, "A");
    const single = multi.slice(0, multi.indexOf("MODEL        2")) + "END\n";
    const sup = superposePdbOnto(multi, single);
    assert.equal(coordinateAtoms(sup).points.length, 4);
  });
});

describe("W5P-13: tools/gpu/superpose.js enforces proper SO(3) rotation, handles degenerate clouds, and clamps d0", () => {
  it("rejects improper reflections on chiral mirror clouds", () => {
    const truth = [[0, 0, 0], [3, 0, 0], [0, 4, 0], [1, 1, 5], [-2, 3, -1]];
    const mirror = truth.map(([x, y, z]) => [x, y, -z]);
    const res = gpuSuperpose(mirror, truth);
    assert.ok(Number.isFinite(res.rmsd));
    assert.ok(res.rmsd > 1.5, `expected proper rotation RMSD > 1.5 on chiral mirror, got ${res.rmsd}`);
    assert.ok(res.tm < 0.5);
  });

  it("stays finite on planar and collinear clouds and keeps d0 >= 0.5 for short chains", () => {
    for (const [label, pts] of [
      ["planar", [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]],
      ["collinear", [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]],
    ]) {
      const shifted = pts.map(([x, y, z]) => [x + 10, y - 5, z + 2]);
      const res = gpuSuperpose(shifted, pts);
      assert.ok(Number.isFinite(res.rmsd), `${label} rmsd finite`);
      assert.ok(res.rmsd < 1e-12, `${label} rmsd near zero`);
      assert.equal(res.d0, 0.5, `${label} d0 floor`);
      assert.ok(Math.abs(res.tm - 1) < 1e-12, `${label} tm=1`);
    }
    for (const n of [5, 16, 17, 18, 19]) {
      const pts = Array.from({ length: n }, (_, i) => [i * 1.5, (i % 3) * 2.0, (i % 2) * 1.0]);
      const res = gpuSuperpose(pts, pts);
      assert.ok(res.d0 >= 0.5, `n=${n} d0=${res.d0}`);
    }
  });

  it("pre-scales displacements so 1e160 coordinate clouds do not overflow covariance", () => {
    const scale = 1e160;
    const base = [[0, 0, 0], [3, 0, 0], [0, 4, 0], [1, 1, 5]];
    const target = base.map(([x, y, z]) => [x * scale, y * scale, z * scale]);
    // 90-degree proper rotation around Z: (x, y, z) -> (-y, x, z)
    const model = target.map(([x, y, z]) => [-y, x, z]);
    const res = gpuSuperpose(model, target);
    assert.ok(Number.isFinite(res.rmsd), `expected finite rmsd, got ${res.rmsd}`);
    assert.ok(res.rmsd < 1e-12 * scale, `expected near-zero relative rmsd, got ${res.rmsd}`);
    assert.ok(Number.isFinite(res.tm), `expected finite tm, got ${res.tm}`);
  });

  it("propagates NaN coordinates into rmsd instead of returning 0", () => {
    const target = [[0, 0, 0], [3, 0, 0], [0, 4, 0], [1, 1, 5]];
    const withNan = [[NaN, 0, 0], [3, 0, 0], [0, 4, 0], [1, 1, 5]];
    const resNan = gpuSuperpose(withNan, target);
    assert.ok(Number.isNaN(resNan.rmsd), `expected NaN rmsd, got ${resNan.rmsd}`);
    assert.ok(Number.isNaN(resNan.tm), `expected NaN tm, got ${resNan.tm}`);

    const withNanAndInf = [[NaN, 0, 0], [Infinity, 0, 0], [0, 4, 0], [1, 1, 5]];
    const resMix = gpuSuperpose(withNanAndInf, target);
    assert.ok(Number.isNaN(resMix.rmsd), `expected NaN rmsd on NaN+Inf, got ${resMix.rmsd}`);
  });
});

describe("W5P-15 & W5P-16: tokenFrameMask dead ligand atoms and reduceTmScore NaN propagation", () => {
  it("returns 0 frame mask for dead ligand atoms, non-finite refPos coords, and ligands with <3 live atoms (W5P-15)", () => {
    const dead = tokenFrameMask({
      tokens: 3,
      dense: 1,
      isLigand: new Float32Array([1, 1, 1]),
      asymId: new Int32Array([1, 1, 1]),
      residueIndex: new Int32Array([0, 0, 0]),
      refPos: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]),
      refMask: new Float32Array([1, 1, 0]),
    });
    assert.deepEqual(Array.from(dead), [0, 0, 0]);

    const nonFinite = tokenFrameMask({
      tokens: 3,
      dense: 1,
      isLigand: new Float32Array([1, 1, 1]),
      asymId: new Int32Array([1, 1, 1]),
      residueIndex: new Int32Array([0, 0, 0]),
      refPos: new Float32Array([1, 0, 0, 0, 1, 0, NaN, 0, 1]),
      refMask: new Float32Array([1, 1, 1]),
    });
    assert.deepEqual(Array.from(nonFinite), [0, 0, 0]);
  });

  it("propagates NaN in reduceTmScore instead of silently discarding corrupted anchor rows (W5P-16)", () => {
    const term = new Float32Array([NaN, 0.5, 0.5, 0.8]);
    const score = reduceTmScore(term, 2, () => true);
    assert.ok(Number.isNaN(score));
  });
});
