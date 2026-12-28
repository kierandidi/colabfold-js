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
 * mirror went (2026-11-16) and this is no longer kept in step with upstream. Its line reading is colabfold-cpp
 * templates.h's since #137, which it is held to byte for byte by LocalFold's test:featurise.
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

// The reader is colabfold-cpp templates.h's (cif_detail) line for line, so an uploaded template reads the same atoms on the
// page and natively: one pass over the text, no regular expression, ASCII whitespace as C's isspace (colabfold-cpp #137),
// and a CIF semicolon text field skipped whole wherever a loop is looked for (#138).
const isSpace = (code) => code === 32 || (code >= 9 && code <= 13);

function trimView(s) {
  let a = 0, b = s.length;
  while (a < b && isSpace(s.charCodeAt(a))) a += 1;
  while (b > a && isSpace(s.charCodeAt(b - 1))) b -= 1;
  return a === 0 && b === s.length ? s : s.slice(a, b);
}

/** the line at `at.pos`, untrimmed, `at.pos` past it (past the end, n + 1, after the last) */
function nextRawLine(text, at) {
  const n = text.length;
  let e = text.indexOf("\n", at.pos);
  if (e < 0) e = n;
  const line = text.slice(at.pos, e);
  at.pos = e < n ? e + 1 : n + 1;
  return line;
}

/** past a CIF 1.1 semicolon text field whose opening column-1 `;` line was just read */
function skipTextField(text, at) {
  while (at.pos <= text.length) {
    if (nextRawLine(text, at)[0] === ";") break;
  }
}

function lowerAscii(code) {
  return code >= 65 && code <= 90 ? code + 32 : code;
}

function ciStartsWith(s, prefix) {
  if (s.length < prefix.length) return false;
  for (let i = 0; i < prefix.length; i += 1) {
    if (lowerAscii(s.charCodeAt(i)) !== lowerAscii(prefix.charCodeAt(i))) return false;
  }
  return true;
}

const ciEq = (s, other) => s.length === other.length && ciStartsWith(s, other);

function isLoopTerminator(line) {
  return line === "" || line[0] === "#" || line[0] === "_" || ciStartsWith(line, "loop_") || ciStartsWith(line, "data_")
    || ciStartsWith(line, "stop_") || ciStartsWith(line, "global_") || ciStartsWith(line, "save_");
}

/**
 * One mmCIF row's values: a quoted value ends at its matching quote followed by whitespace or the line's end, so a quoted
 * name with an embedded prime ('C1'') stays whole; an unquoted value keeps its primes.
 */
function splitFields(line) {
  const out = [];
  const n = line.length;
  let i = 0;
  while (i < n) {
    const c = line[i];
    if (isSpace(line.charCodeAt(i))) { i += 1; continue; }
    if (c === "#") break;
    if (c === "'" || c === '"') {
      let close = line.indexOf(c, i + 1);
      while (close >= 0 && close + 1 < n && !isSpace(line.charCodeAt(close + 1))) close = line.indexOf(c, close + 1);
      if (close >= 0) {
        out.push(line.slice(i + 1, close));
        i = close + 1;
        continue;
      }
    }
    let j = i;
    while (j < n && !isSpace(line.charCodeAt(j))) j += 1;
    out.push(line.slice(i, j));
    i = j;
  }
  return out;
}

/** Read whitespace-separated STAR tags, leaving the cursor at the first data value. */
function loopColumns(text, raw, start, at) {
  let k = 0;
  while (isSpace(raw.charCodeAt(k))) k += 1;
  if (!ciEq(raw.slice(k, k + 5), "loop_") || (k + 5 < raw.length && !isSpace(raw.charCodeAt(k + 5)))) return null;
  let i = start + k + 5;
  const columns = [];
  while (i < text.length) {
    if (isSpace(text.charCodeAt(i))) { i += 1; continue; }
    if (text[i] === "#") {
      const newline = text.indexOf("\n", i);
      i = newline < 0 ? text.length : newline + 1;
      continue;
    }
    if (text[i] !== "_") break;
    const tag = i++;
    while (i < text.length && !isSpace(text.charCodeAt(i))) i += 1;
    columns.push(text.slice(tag, i));
  }
  at.pos = text[i] === ";" && text[i - 1] !== "\n" ? i - 1 : i;
  return columns;
}

/** Yield logical header lines for line-oriented CIF consumers, preserving text fields verbatim. */
export function* cifHeaderLines(text) {
  const at = { pos: 0 };
  let inText = false;
  while (at.pos < text.length) {
    const start = at.pos, raw = nextRawLine(text, at).replace(/\r$/, "");
    if (raw[0] === ";") { inText = !inText; yield raw; continue; }
    const tags = inText ? null : loopColumns(text, raw, start, at);
    if (tags === null) yield raw;
    else { yield "loop_"; yield* tags; }
  }
}

/** The next loop's columns, skipping semicolon-delimited text. */
function nextLoop(text, at) {
  while (at.pos <= text.length) {
    const start = at.pos, raw = nextRawLine(text, at);
    if (raw[0] === ";") { skipTextField(text, at); continue; }
    const columns = loopColumns(text, raw, start, at);
    if (columns !== null) return columns;
  }
  return null;
}

/**
 * The data_ block that holds the first _atom_site loop (all of the text when it has no data_ header, or no such loop):
 * the block a template's sequence tables are read from, not another entry's in the same file (colabfold-cpp #138).
 */
export function firstAtomSiteBlock(text) {
  const n = text.length, at = { pos: 0 };
  let blockStart = 0, found = false;
  while (at.pos <= n) {
    const lineStart = at.pos;
    const raw = nextRawLine(text, at);
    if (raw[0] === ";") { skipTextField(text, at); continue; }
    const line = trimView(raw);
    if (ciStartsWith(line, "data_")) {
      if (found) return text.slice(blockStart, lineStart);
      blockStart = lineStart;
      continue;
    }
    if (found) continue;
    const columns = loopColumns(text, raw, lineStart, at);
    if (columns !== null && columns.length > 0 && ciStartsWith(columns[0], "_atom_site.")) found = true;
  }
  return found ? text.slice(blockStart) : text;
}

/**
 * The first `_atom_site` loop's first model - the reading stops there, a later block's atoms are not this structure's.
 * @returns {RawAtom[]}
 */
export function parseCIFAtoms(text) {
  const atoms = [];
  const at = { pos: 0 };
  for (let columns = nextLoop(text, at); columns !== null; columns = nextLoop(text, at)) {
    if (columns.length === 0 || !ciStartsWith(columns[0], "_atom_site.")) continue;
    const col = {};
    columns.forEach((c, k) => {
      const lower = c.toLowerCase();
      const where = lower.indexOf("_atom_site.");
      if (where >= 0 && col[lower.slice(where + 11)] === undefined) col[lower.slice(where + 11)] = k;
    });
    const pick = (row, key, fallback = "") => (col[key] === undefined ? fallback : row[col[key]]);
    const pickPresent = (row, key, fallback = "") => {
      if (col[key] === undefined) return fallback;
      const value = row[col[key]];
      return value === "" || value === "." || value === "?" ? fallback : value;
    };

    let firstModel = null;
    const pending = [];
    while (at.pos <= text.length) {
      const raw = nextRawLine(text, at);
      let stopAfterFlush = false;
      if (raw[0] === ";") {
        const parts = [raw.slice(1).replace(/\r$/, "")];
        let afterClose = "";
        while (at.pos <= text.length) {
          const next = nextRawLine(text, at);
          if (next[0] === ";") {
            afterClose = trimView(next.slice(1));
            break;
          }
          parts.push(next.replace(/\r$/, ""));
        }
        pending.push(parts.join("\n").trim());
        if (afterClose !== "" && afterClose[0] !== "#") {
          if (isLoopTerminator(afterClose)) {
            stopAfterFlush = true;
          } else {
            const fields = splitFields(afterClose);
            for (let f = 0; f < fields.length; f += 1) pending.push(fields[f]);
          }
        }
      } else {
        const line = trimView(raw);
        if (line === "" || line[0] === "#") continue;
        if (isLoopTerminator(line)) break;
        const fields = splitFields(line);
        for (let f = 0; f < fields.length; f += 1) pending.push(fields[f]);
      }
      while (pending.length >= columns.length) {
        const row = pending.splice(0, columns.length);

        const model = pick(row, "pdbx_pdb_model_num", "1");
        if (firstModel === null) firstModel = model;
        if (model !== firstModel) return atoms;

        const x = parseFloat(pick(row, "cartn_x", "0"));
        const y = parseFloat(pick(row, "cartn_y", "0"));
        const z = parseFloat(pick(row, "cartn_z", "0"));
        if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;

        const iCode = pick(row, "pdbx_pdb_ins_code", "");
        const altLoc = pick(row, "label_alt_id", "");
        const rawOcc = pick(row, "occupancy", "1");
        const parsedOcc = rawOcc === "." || rawOcc === "?" || rawOcc === "" ? 1 : parseFloat(rawOcc);
        atoms.push({
          hetero: pick(row, "group_pdb", "ATOM") === "HETATM",
          name: pickPresent(row, "auth_atom_id", pickPresent(row, "label_atom_id", "")),
          altLoc: altLoc === "." || altLoc === "?" ? "" : altLoc,
          resName: pickPresent(row, "auth_comp_id", pickPresent(row, "label_comp_id", "")).toUpperCase(),
          chain: pickPresent(row, "auth_asym_id", pickPresent(row, "label_asym_id", "A")),
          resSeq: parseInt(pickPresent(row, "auth_seq_id", pickPresent(row, "label_seq_id", "")), 10),
          // (the position in the entity's FULL sequence, unresolved residues counted - what an AF3 job's
          // templateIndices index; NaN where the file has none)
          labelSeq: parseInt(pick(row, "label_seq_id", "."), 10),
          iCode: iCode === "." || iCode === "?" ? "" : iCode,
          x,
          y,
          z,
          occupancy: Number.isFinite(parsedOcc) ? parsedOcc : 0,
          element: pick(row, "type_symbol", "").toUpperCase(),
          entity: pick(row, "label_entity_id", ""),
        });
      }
      if (stopAfterFlush) break;
    }
    return atoms;
  }
  return atoms;
}

/**
 * `_entity_poly_seq`: each entity's whole sequence, unresolved residues included - {entity: [[num, monId]]}, the first
 * monomer where a position is heterogeneous. AlphaFold 3's template reader takes this sequence, not only the residues the
 * structure has atoms for (fold/input/template-source.js residuesFromCif, policy.wholeSequence); cpp templates.h parseCifPolySeq
 * is its twin. A `num` that is not a whole number from 1 within int32 is skipped (colabfold-cpp #136).
 * @returns {Map<string, Array<[number, string]>>}
 */
export function parseCIFPolySeq(text) {
  const out = new Map();
  const at = { pos: 0 };
  for (let columns = nextLoop(text, at); columns !== null; columns = nextLoop(text, at)) {
    if (columns.length === 0 || !ciStartsWith(columns[0], "_entity_poly_seq.")) continue;
    const lower = columns.map((c) => c.toLowerCase());
    const ce = lower.lastIndexOf("_entity_poly_seq.entity_id"), cn = lower.lastIndexOf("_entity_poly_seq.num");
    const cm = lower.lastIndexOf("_entity_poly_seq.mon_id");
    if (ce < 0 || cn < 0 || cm < 0) continue;
    const seen = new Set();
    while (at.pos <= text.length) {
      const saved = at.pos, line = trimView(nextRawLine(text, at));
      if (line === "" || line[0] === "#") continue;
      if (isLoopTerminator(line)) { at.pos = saved; break; }
      const row = splitFields(line);
      if (row.length < columns.length) continue;
      const num = parseInt(row[cn], 10);
      if (!Number.isFinite(num) || num < 1 || num > 2147483647) continue;
      if (seen.has(`${row[ce]} ${num}`)) continue;
      seen.add(`${row[ce]} ${num}`);
      if (!out.has(row[ce])) out.set(row[ce], []);
      out.get(row[ce]).push([num, row[cm].toUpperCase()]);
    }
  }
  return out;
}
