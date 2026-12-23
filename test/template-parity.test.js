import assert from "node:assert/strict";
import test from "node:test";
import { DIALECTS, templatePolicyFor } from "../shared/af3/dialect.js";
import { buildTemplate, residuesFromCif } from "../fold/input/template-source.js";
import { packTemplateSlots } from "../fold/af3/model.js";
import { slotCodes } from "../webgl/af3/trunk/template.js";
import { boltz2TemplateFeatures } from "../shared/af3/featurise/template-features.js";

const cif = (resnames, atomRows) => `data_test\nloop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n${resnames.map((r, i) => `1 ${i + 1} ${r}`).join("\n")}\nloop_\n${"label_entity_id label_asym_id label_seq_id label_comp_id label_atom_id label_alt_id occupancy Cartn_x Cartn_y Cartn_z".split(" ").map((s) => `_atom_site.${s}`).join("\n")}\n${atomRows.map(([i, ...args]) => `1 A ${i} ${resnames[i - 1]} ${args.join(" ")}`).join("\n")}`;
const build = (model, text, opts = {}) => buildTemplate({ tokens: 5, query: "AGAAA", text, policy: templatePolicyFor(DIALECTS[model]), ...opts });
const common = [1, "N", ".", 1, 0, 0, 0];
for (const [model, x] of [["alphafold3", 6], ["chai1", 6], ["protenix2", 6], ["boltz2", 5]]) test(`${model} partial residue alternatives`, () => {
  const text = cif(["ALA"], [common, [1,"CA","A",.9,1,0,0], [1,"CA","B",.1,2,0,0], [1,"CB","A",.2,5,0,0], [1,"CB","B",.8,6,0,0]]);
  const { atoms } = residuesFromCif(text, "A", templatePolicyFor(DIALECTS[model])).residues[0];
  assert.deepEqual([atoms.get("N")[0], atoms.get("CA")[0], atoms.get("CB")[0]], [0, 1, x]);
});
for (const empty of [false, true]) test(`AF3 packed slot with ${empty ? "empty" : "unresolved"} mapping`, () => {
  const text = cif(["ALA", "GLY"], [common]);
  const part = (offset) => build("alphafold3", text, { offset, tokens: 10, mapping: offset ? [[0,0]] : empty ? [] : [[0,0],[1,1]] }).slot;
  const [slot] = packTemplateSlots([0, 1].map((chain) => ({ chain, slot: part(5 * chain) })));
  assert.deepEqual([...slotCodes({ template: slot, tokens: 10, asymId: [1,1,1,1,1,2,2,2,2,2] })], [empty ? 21 : 0,empty ? 21 : 7,21,21,21,0,21,21,21,21]);
  assert.equal(slot.atomMask.subarray(24,48).some(Boolean), false);
});
for (const [name, type] of [["MSE",20], ["SEP",20], ["MET",12]]) test(`Protenix template ${name}`, () => {
  const names = ["ALA",name];
  const text = cif(names, names.flatMap((_, i) => ["N","CA","C","O","CB"].map((a,j) => [i+1,a,".",1,i+j,0,0])));
  const { slot } = build("protenix2", text, { mapping: [[0,0],[1,1]] });
  assert.equal(slot.aatype[1], type);
  if (type === 20) assert.equal(new Set(slot.atomPositions.filter((_, i) => i >= 72 && i < 144 && i % 3 === 0)).size, 1);
});
for (const n of [4,5]) test(`Protenix external template with ${n} mapped atoms`, () => {
  const rows = ["N","CA","C","O","CB"].slice(0,n).map((a,j) => [1,a,".",1,j,0,0]);
  assert.equal(build("protenix2", cif(["ALA"],rows)) !== null, n === 5);
});
for (const d of [3.249,3.25,3.251]) test(`Boltz template distance ${d} and invalid backbone`, () => {
  const rows = [[1,"N",".",1,1,1,1],[1,"CA",".",1,2,2,2],[1,"C",".",1,3,2,2],[1,"CB",".",1,0,0,0], [3,"CB",".",1,d,0,0],[3,"CA",".",1,14,2,3]];
  const { slot } = build("boltz2", cif(["ALA","GLY","ALA"],rows), { tokens:3, query:"AGA" });
  const f = boltz2TemplateFeatures(slot,new Float32Array(9).fill(1),3), width = f.length / 9;
  assert.equal(f[2 * width + (d > 3.25 ? 1 : 0)], 1);
  assert.deepEqual([...f.slice(2*width+39,2*width+43)], [1,1,1,0]);
  assert.equal(f[width + 43 + 33 + 9], 1); // aligned unresolved glycine
});
for (const queryTokens of [3,4,5,13]) test(`AF3 query chain with ${queryTokens} tokens`, () => {
  assert.equal(build("alphafold3", cif(["ALA"],[common]), { query:"AAAA", queryTokens, tokens:queryTokens, mapping:[[0,0]] }) !== null, queryTokens > 4);
});
