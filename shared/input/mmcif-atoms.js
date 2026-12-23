/**
 * The `_atom_site` loop of an mmCIF file, read into one record per atom.
 *
 * The page's one mmCIF reader: fold/input/template-source.js parses an uploaded or
 * fetched template with it. Only the first model is kept, and a field the file
 * does not carry falls back to its label_* twin or a neutral default.
 *
 * PROVENANCE: copied from sokrypton/mpnn's `mpnn/pdb.js` (`parseCIFAtoms`, at
 * commit a80942f), which this tree mirrored whole while a design page used
 * ProteinMPNN. The page needed only this function, so the
 * mirror went (2026-11-16) and this is no longer kept in step with upstream.
 * One local addition: `labelSeq`, the position in the entity's full sequence
 * that an AF3 job's templateIndices count.
 */

/**
 * @typedef {object} RawAtom
 * @property {boolean} hetero
 * @property {string} name
 * @property {string} altLoc
 * @property {string} resName
 * @property {string} chain
 * @property {number} resSeq
 * @property {number} labelSeq
 * @property {string} iCode
 * @property {number} x
 * @property {number} y
 * @property {number} z
 * @property {number} occupancy
 * @property {string} element
 */

function isCifSpace(ch) {
  return ch === " " || ch === "\t" || ch === "\r" || ch === "\n";
}

function isCifLoopBoundary(value) {
  if (value.startsWith("_")) return true;
  const lower = value.toLowerCase();
  return lower === "loop_" || lower === "stop_" || lower === "global_"
    || lower.startsWith("data_") || lower.startsWith("save_");
}

function nextCifToken(text, pos) {
  const n = text.length;
  while (pos < n) {
    const ch = text[pos];
    if (isCifSpace(ch)) { pos += 1; continue; }
    if (ch === "#") {
      const nl = text.indexOf("\n", pos + 1);
      pos = nl < 0 ? n : nl + 1;
      continue;
    }
    break;
  }
  if (pos >= n) return null;

  const ch = text[pos];
  // Semicolon-delimited multiline text field: `;` at column 0 runs to `\n;`.
  if (ch === ";" && (pos === 0 || text[pos - 1] === "\n")) {
    const start = pos + 1;
    let cur = start;
    while (cur < n) {
      const nl = text.indexOf("\n", cur);
      if (nl < 0) return { value: text.slice(start).replace(/\r/g, ""), quoted: true, next: n };
      if (nl + 1 < n && text[nl + 1] === ";") {
        const raw = text.slice(start, nl).replace(/\r/g, "");
        return { value: raw.startsWith("\n") ? raw.slice(1) : raw, quoted: true, next: nl + 2 };
      }
      cur = nl + 1;
    }
    return { value: text.slice(start).replace(/\r/g, ""), quoted: true, next: n };
  }

  // Single- or double-quoted value: closes at matching quote followed by whitespace or EOF.
  if (ch === "'" || ch === '"') {
    const quote = ch;
    const nl = text.indexOf("\n", pos + 1);
    let cur = pos + 1;
    while (cur < n) {
      const q = text.indexOf(quote, cur);
      if (q < 0 || (nl >= 0 && q > nl)) {
        const stop = nl < 0 ? n : nl;
        return { value: text.slice(pos + 1, stop).replace(/\r$/, ""), quoted: true, next: stop };
      }
      if (q + 1 === n || isCifSpace(text[q + 1])) {
        return { value: text.slice(pos + 1, q), quoted: true, next: q + 1 };
      }
      cur = q + 1;
    }
    return { value: text.slice(pos + 1), quoted: true, next: n };
  }

  let end = pos + 1;
  while (end < n && !isCifSpace(text[end])) end += 1;
  return { value: text.slice(pos, end), quoted: false, next: end };
}

/** @returns {RawAtom[]} */
export function parseCIFAtoms(text) {
  const atoms = [];
  let pos = 0;
  while (true) {
    const tok = nextCifToken(text, pos);
    if (tok === null) break;
    pos = tok.next;
    if (tok.quoted || tok.value.toLowerCase() !== "loop_") continue;

    // Collect the column names of this loop.
    const columns = [];
    while (true) {
      const header = nextCifToken(text, pos);
      if (header === null || header.quoted || !header.value.startsWith("_")) break;
      columns.push(header.value);
      pos = header.next;
    }
    if (columns.length === 0 || !columns[0].startsWith("_atom_site.")) continue;

    const col = Object.fromEntries(columns.map((c, k) => [c.replace("_atom_site.", ""), k]));
    const pick = (row, key, fallback = "") => (col[key] === undefined ? fallback : row[col[key]]);

    let firstModel = null;
    const row = [];
    while (true) {
      const cell = nextCifToken(text, pos);
      if (cell === null) break;
      if (!cell.quoted && isCifLoopBoundary(cell.value)) break;
      pos = cell.next;
      row.push(cell.value);
      if (row.length < columns.length) continue;

      const model = pick(row, "pdbx_PDB_model_num", "1");
      if (firstModel === null) firstModel = model;
      if (model !== firstModel) break;

      const iCode = pick(row, "pdbx_PDB_ins_code", "");
      const altLoc = pick(row, "label_alt_id", "");
      atoms.push({
        hetero: pick(row, "group_PDB", "ATOM") === "HETATM",
        name: pick(row, "auth_atom_id", pick(row, "label_atom_id", "")),
        altLoc: altLoc === "." || altLoc === "?" ? "" : altLoc,
        resName: pick(row, "auth_comp_id", pick(row, "label_comp_id", "")).toUpperCase(),
        chain: pick(row, "auth_asym_id", pick(row, "label_asym_id", "A")),
        resSeq: parseInt(pick(row, "auth_seq_id", pick(row, "label_seq_id", "0")), 10),
        // (the position in the entity's FULL sequence, unresolved residues counted - what an AF3 job's
        // templateIndices index; NaN where the file has none)
        labelSeq: parseInt(pick(row, "label_seq_id", "."), 10),
        iCode: iCode === "." || iCode === "?" ? "" : iCode,
        x: parseFloat(pick(row, "Cartn_x", "0")),
        y: parseFloat(pick(row, "Cartn_y", "0")),
        z: parseFloat(pick(row, "Cartn_z", "0")),
        occupancy: parseFloat(pick(row, "occupancy", "1")) || 0,
        element: pick(row, "type_symbol", "").toUpperCase(),
        entity: pick(row, "label_entity_id", ""),
      });
      row.length = 0;
    }
  }
  return atoms;
}

/**
 * `_entity_poly_seq`: each entity's whole sequence, unresolved residues included - {entity: [[num, monId]]}, the first
 * monomer where a position is heterogeneous. AlphaFold 3's template reader takes this sequence, not only the residues the
 * structure has atoms for (fold/input/template-source.js residuesFromCif, policy.wholeSequence); cpp templates.h parseCifPolySeq
 * is its twin.
 * @returns {Map<string, Array<[number, string]>>}
 */
export function parseCIFPolySeq(text) {
  const out = new Map();
  const seen = new Set();
  const single = {};
  let pos = 0;
  while (true) {
    const tok = nextCifToken(text, pos);
    if (tok === null) break;
    pos = tok.next;
    if (tok.quoted) continue;
    if (tok.value.startsWith("_entity_poly_seq.")) {
      const val = nextCifToken(text, pos);
      if (val !== null && (val.quoted || !isCifLoopBoundary(val.value))) {
        single[tok.value] = val.value;
        pos = val.next;
      }
      continue;
    }
    if (tok.value.toLowerCase() !== "loop_") continue;
    const columns = [];
    while (true) {
      const header = nextCifToken(text, pos);
      if (header === null || header.quoted || !header.value.startsWith("_")) break;
      columns.push(header.value);
      pos = header.next;
    }
    if (columns.length === 0 || !columns[0].startsWith("_entity_poly_seq.")) continue;
    const ce = columns.indexOf("_entity_poly_seq.entity_id");
    const cn = columns.indexOf("_entity_poly_seq.num");
    const cm = columns.indexOf("_entity_poly_seq.mon_id");
    const row = [];
    while (true) {
      const cell = nextCifToken(text, pos);
      if (cell === null) break;
      if (!cell.quoted && isCifLoopBoundary(cell.value)) break;
      pos = cell.next;
      row.push(cell.value);
      if (row.length < columns.length) continue;
      if (ce >= 0 && cn >= 0 && cm >= 0) {
        const entity = row[ce], num = parseInt(row[cn], 10), monId = row[cm].toUpperCase();
        if (Number.isInteger(num) && !seen.has(`${entity} ${num}`)) {
          seen.add(`${entity} ${num}`);
          if (!out.has(entity)) out.set(entity, []);
          out.get(entity).push([num, monId]);
        }
      }
      row.length = 0;
    }
  }
  if (single["_entity_poly_seq.entity_id"] !== undefined && single["_entity_poly_seq.num"] !== undefined
      && single["_entity_poly_seq.mon_id"] !== undefined) {
    const entity = single["_entity_poly_seq.entity_id"], num = parseInt(single["_entity_poly_seq.num"], 10);
    if (Number.isInteger(num) && !seen.has(`${entity} ${num}`)) {
      if (!out.has(entity)) out.set(entity, []);
      out.get(entity).push([num, single["_entity_poly_seq.mon_id"].toUpperCase()]);
    }
  }
  for (const rows of out.values()) rows.sort((a, b) => a[0] - b[0]);
  return out;
}
