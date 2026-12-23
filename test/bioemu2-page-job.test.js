import { readFileSync } from "node:fs";
import { describe, expect, it } from "./harness.js";
import { jobInputJson } from "../fold/input/job-json.js";
import { bioemu2JobFromAf3Json, featuriseBioemu2 } from "../shared/bioemu2/featurise.js";
import { fetchComponents, splitA3mByChains } from "../shared/bioemu2/inputs.js";

/**
 * 🔴 BioEmu2 LAYS CHAINS OUT ENTITY BY ENTITY IN JOB ORDER, and its atom keys
 * carry the job's chain ids. The page's `expandEntities` puts every polymer
 * before every ligand and letters them itself, so an adapter through it would
 * reorder a job whose ligand row comes first and rename its chains. The page
 * (fold/bioemu2/model.js) goes through `jobInputJson` over the ROWS, in row
 * order with their own ids; this holds it there.
 */
const ccd = (code) => readFileSync(new URL(`../tools/fixtures/ccd/${code}.cif`, import.meta.url), "utf8");

describe("the BioEmu2 job the page builds", () => {
  it("keeps a ligand row that precedes a protein row first, under its own id", () => {
    const entities = [{ type: "ligand", value: "GOL" }, { type: "protein", value: "GWSTELEK" }];
    const job = bioemu2JobFromAf3Json(JSON.parse(jobInputJson({ name: "t", seed: 1, entities })));
    expect(job.chains.map((c) => [c.kind, c.id])).toEqual([["ligand", "A"], ["protein", "B"]]);
    const { features, atomKeys } = featuriseBioemu2(job, { ccd });
    expect(atomKeys[0][0]).toBe("A");
    expect(features.asym_id[0]).toBe(0);
    // the glycerol's six atom tokens come first, then the eight residues
    expect(features.asym_id.length).toBe(6 + 8);
    expect(features.asym_id[6]).toBe(1);
  });

  it("splits a merged alignment back into each chain's columns, insertions with the residue before", () => {
    const merged = ">101\nACDE\n>x\nAcCD-\n";
    const [first, second] = splitA3mByChains(merged, [2, 2]);
    expect(first.trim().split("\n")[3]).toBe("AcC");
    expect(second.trim().split("\n")[3]).toBe("D-");
    expect(first.trim().split("\n")[1]).toBe("AC");
    expect(second.trim().split("\n")[1]).toBe("DE");
  });
});

describe("the BioEmu2 bonds the page states", () => {
  /** A coordination bond (metalc) is out of the features and in the physicality report and the LINK records, as the
   * native exporters keep it - the page read `bondedAtomPairs` alone, which no longer carries one. */
  it("are every declared bond, a coordination bond's too", async () => {
    const { bioemu2DeclaredBonds } = await import("../shared/bioemu2/featurise.js");
    const job = bioemu2JobFromAf3Json({ sequences: [{ protein: { id: "A", sequence: "MKTAYKACQR" } }, { ligand: { id: "B", ccdCodes: ["ZN"] } }],
                                        bondedAtomPairs: [[["A", 8, "SG"], ["B", 1, "ZN"]]], bondedAtomTypes: ["metalc"] });
    expect(job.bondedAtomPairs).toEqual([]);
    expect(bioemu2DeclaredBonds(job)).toEqual([[["A", 8, "SG"], ["B", 1, "ZN"]]]);
  });
});

describe("BioEmu2 single-atom no-coords and inline userCCD", () => {
  const ION_NO_COORDS = `data_ION
_chem_comp.id ION
_chem_comp_atom.comp_id ION
_chem_comp_atom.atom_id MG
_chem_comp_atom.type_symbol MG
_chem_comp_atom.charge 2
_chem_comp_atom.pdbx_leaving_atom_flag N
_chem_comp_atom.model_Cartn_x ?
_chem_comp_atom.model_Cartn_y ?
_chem_comp_atom.model_Cartn_z ?
_chem_comp_atom.pdbx_model_Cartn_x_ideal ?
_chem_comp_atom.pdbx_model_Cartn_y_ideal ?
_chem_comp_atom.pdbx_model_Cartn_z_ideal ?
#
`;

  it("places a single heavy atom with '?' coordinates at the origin", () => {
    const job = bioemu2JobFromAf3Json({
      sequences: [{ protein: { id: "A", sequence: "GG" } }, { ligand: { id: "B", ccdCodes: ["ION"] } }],
    });
    const { features, atomKeys } = featuriseBioemu2(job, { ccd: (code) => (code === "ION" ? ION_NO_COORDS : ccd(code)) });
    const idx = atomKeys.findIndex(([c, , name]) => c === "B" && name === "MG");
    expect(idx).toBeGreaterThan(-1);
    expect(Array.from(features.template_coords.slice(idx * 3, idx * 3 + 3))).toEqual([0, 0, 0]);
  });

  it("carries inline userCCD onto the job and resolves it in fetchComponents without network", async () => {
    const raw = {
      sequences: [{ protein: { id: "A", sequence: "GG" } }, { ligand: { id: "B", ccdCodes: ["ION"] } }],
      userCCD: ION_NO_COORDS,
    };
    const job = bioemu2JobFromAf3Json(raw);
    expect(job.userCcd).toBe(ION_NO_COORDS);
    const lookup = await fetchComponents(job);
    expect(lookup("ION")).toBe(ION_NO_COORDS);
    const { atomKeys } = featuriseBioemu2(job, { ccd: lookup });
    expect(atomKeys.some(([c, , name]) => c === "B" && name === "MG")).toBe(true);
    expect(() => bioemu2JobFromAf3Json({ ...raw, userCCD: 42 })).toThrow(/userCCD is mmCIF text/);
  });
});
