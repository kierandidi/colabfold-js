/**
 * Post-sampling structure scoring and coordinate cleanups for AF3, Protenix, and Mol-1.
 *
 * - AlphaFold 3 (`af3HasClash`, `af3FractionDisordered`): stock `alphafold3/model/confidences.py`
 *   polymer clash predicate (double radius 1.1 A on raw coordinates, unique clashing atoms per
 *   chain, >100 or >50%) and protein-only disorder fraction (0 when no protein residues exist).
 * - Protenix / Mol-1 (`protenixHasClash`): stock `protenix/metrics/clash.py` inter-chain polymer
 *   clash predicate (atom pairs strictly < 1.1 A, >100 or >0.5 * min(|A|, |B|)).
 * - Mol-1 (`mol1RebuildCterminalOxygens`): stock `fix_cterminal_carboxyl_oxygens` applied after
 *   confidence scoring before PDB serialization.
 */
import { atomName } from "./pdb.js";

const CLASH_RADIUS = 1.1;
const CLASH_RADIUS_SQ = CLASH_RADIUS * CLASH_RADIUS;
const CLASH_COUNT_CUTOFF = 100;
const CLASH_FRACTION_CUTOFF = 0.5;

const NUCLEIC_RESNAMES = new Set(["DA", "DC", "DG", "DT", "DN", "A", "C", "G", "U", "N"]);

/** Extract polymer atom records `{ chain, resId, x, y, z }` from dense batch + raw positions. */
function polymerAtomsFromBatch(batch, positions) {
  const atoms = [];
  const mask = batch.predDenseAtomMask ?? batch.refMask;
  const asymId = batch.outputAsymId ?? batch.asymId;
  const resId = batch.residueIndex ?? batch.features?.residueIndex;
  const dense = batch.dense;
  for (let t = 0; t < batch.tokens; t += 1) {
    if (batch.seqMask !== undefined && !(batch.seqMask[t] > 0)) continue;
    if (batch.isLigand?.[t]) continue;
    const chain = asymId?.[t] ?? 1;
    const residue = resId?.[t] ?? (t + 1);
    for (let a = 0; a < dense; a += 1) {
      const slot = t * dense + a;
      if (!(mask[slot] > 0)) continue;
      atoms.push({
        chain,
        resId: residue,
        x: positions[slot * 3],
        y: positions[slot * 3 + 1],
        z: positions[slot * 3 + 2],
      });
    }
  }
  return atoms;
}

/** Extract polymer `ATOM` records from a PDB string (`HETATM` ligands excluded). */
function polymerAtomsFromPdb(pdb) {
  const atoms = [];
  for (const line of pdb.split("\n")) {
    if (!line.startsWith("ATOM  ") || line.length < 54) continue;
    const x = Number.parseFloat(line.slice(30, 38));
    const y = Number.parseFloat(line.slice(38, 46));
    const z = Number.parseFloat(line.slice(46, 54));
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    atoms.push({
      chain: line[21] || "A",
      resId: Number.parseInt(line.slice(22, 26), 10) || 0,
      resName: line.slice(17, 20).trim().toUpperCase(),
      x, y, z,
    });
  }
  return atoms;
}

/** Build a spatial hash grid with cell width `CLASH_RADIUS` for O(N) neighbor queries. */
function spatialGrid(atoms) {
  const grid = new Map();
  for (let i = 0; i < atoms.length; i += 1) {
    const a = atoms[i];
    const cx = Math.floor(a.x / CLASH_RADIUS);
    const cy = Math.floor(a.y / CLASH_RADIUS);
    const cz = Math.floor(a.z / CLASH_RADIUS);
    const key = `${cx},${cy},${cz}`;
    let bucket = grid.get(key);
    if (bucket === undefined) {
      bucket = [];
      grid.set(key, bucket);
    }
    bucket.push(i);
  }
  return grid;
}

/**
 * Stock AlphaFold 3 `has_clash`: unique clashing polymer atoms per chain with
 * double-precision inclusive radius 1.1 A, inter-chain or |res_i - res_j| > 1.
 */
export function af3HasClash(atoms) {
  if (atoms.length < 2) return false;
  const clashing = new Uint8Array(atoms.length);
  const grid = spatialGrid(atoms);
  for (let i = 0; i < atoms.length; i += 1) {
    const a = atoms[i];
    const cx = Math.floor(a.x / CLASH_RADIUS);
    const cy = Math.floor(a.y / CLASH_RADIUS);
    const cz = Math.floor(a.z / CLASH_RADIUS);
    for (let ox = -1; ox <= 1; ox += 1) {
      for (let oy = -1; oy <= 1; oy += 1) {
        for (let oz = -1; oz <= 1; oz += 1) {
          const bucket = grid.get(`${cx + ox},${cy + oy},${cz + oz}`);
          if (bucket === undefined) continue;
          for (let k = 0; k < bucket.length; k += 1) {
            const j = bucket[k];
            if (j <= i) continue;
            const b = atoms[j];
            if (a.chain === b.chain && Math.abs(a.resId - b.resId) <= 1) continue;
            const dx = a.x - b.x;
            const dy = a.y - b.y;
            const dz = a.z - b.z;
            if (dx * dx + dy * dy + dz * dz <= CLASH_RADIUS_SQ) {
              clashing[i] = 1;
              clashing[j] = 1;
            }
          }
        }
      }
    }
  }
  const totals = new Map();
  const hits = new Map();
  for (let i = 0; i < atoms.length; i += 1) {
    const chain = atoms[i].chain;
    totals.set(chain, (totals.get(chain) ?? 0) + 1);
    if (clashing[i]) hits.set(chain, (hits.get(chain) ?? 0) + 1);
  }
  for (const [chain, total] of totals) {
    const count = hits.get(chain) ?? 0;
    if (count > CLASH_COUNT_CUTOFF || count / total > CLASH_FRACTION_CUTOFF) return true;
  }
  return false;
}

export const af3HasClashFromBatch = (batch, positions) => af3HasClash(polymerAtomsFromBatch(batch, positions));
export const af3HasClashFromPdb = (pdb) => af3HasClash(polymerAtomsFromPdb(pdb));

/**
 * Stock Protenix `calculate_clash`: polymer chain pairs `(i < j)` with atom pairs
 * strictly `< 1.1` A, flagging a clash when pairs `> 100` or `> 0.5 * min(|A|, |B|)`.
 */
export function protenixHasClash(atoms) {
  if (atoms.length < 2) return false;
  const totals = new Map();
  for (const a of atoms) totals.set(a.chain, (totals.get(a.chain) ?? 0) + 1);
  if (totals.size < 2) return false;
  const pairCounts = new Map();
  const grid = spatialGrid(atoms);
  for (let i = 0; i < atoms.length; i += 1) {
    const a = atoms[i];
    const cx = Math.floor(a.x / CLASH_RADIUS);
    const cy = Math.floor(a.y / CLASH_RADIUS);
    const cz = Math.floor(a.z / CLASH_RADIUS);
    for (let ox = -1; ox <= 1; ox += 1) {
      for (let oy = -1; oy <= 1; oy += 1) {
        for (let oz = -1; oz <= 1; oz += 1) {
          const bucket = grid.get(`${cx + ox},${cy + oy},${cz + oz}`);
          if (bucket === undefined) continue;
          for (let k = 0; k < bucket.length; k += 1) {
            const j = bucket[k];
            if (j <= i) continue;
            const b = atoms[j];
            if (a.chain === b.chain) continue;
            const dx = a.x - b.x;
            const dy = a.y - b.y;
            const dz = a.z - b.z;
            if (Math.hypot(dx, dy, dz) < CLASH_RADIUS) {
              const key = a.chain < b.chain ? `${a.chain}\u0000${b.chain}` : `${b.chain}\u0000${a.chain}`;
              pairCounts.set(key, (pairCounts.get(key) ?? 0) + 1);
            }
          }
        }
      }
    }
  }
  for (const [key, count] of pairCounts) {
    const [c1, c2] = key.split("\u0000");
    const minAtoms = Math.min(totals.get(c1) ?? 0, totals.get(c2) ?? 0);
    if (count > CLASH_COUNT_CUTOFF || (minAtoms > 0 && count / minAtoms > CLASH_FRACTION_CUTOFF)) {
      return true;
    }
  }
  return false;
}

export const protenixHasClashFromBatch = (batch, positions) => protenixHasClash(polymerAtomsFromBatch(batch, positions));
export const protenixHasClashFromPdb = (pdb) => protenixHasClash(polymerAtomsFromPdb(pdb));

/**
 * AF3 protein-only disorder fraction from batch + per-token pLDDT.
 * Non-protein structures (DNA/RNA/ligands only) always have disorder 0, matching stock AF3.
 */
export function af3FractionDisorderedFromBatch(batch, plddt) {
  if (plddt === undefined || plddt.length === 0) return 0;
  let protein = 0;
  let disordered = 0;
  const n = Math.min(batch.tokens, plddt.length);
  for (let t = 0; t < n; t += 1) {
    if (batch.seqMask !== undefined && !(batch.seqMask[t] > 0)) continue;
    if (batch.isDna?.[t] || batch.isRna?.[t] || batch.isLigand?.[t]) continue;
    protein += 1;
    if (plddt[t] < 50) disordered += 1;
  }
  return protein === 0 ? 0 : disordered / protein;
}

/**
 * AF3 protein-only disorder fraction when building an archive from PDB + entities.
 * Returns 0 whenever no protein residues are present.
 */
export function af3FractionDisorderedFromPdb(pdb, plddt, entities) {
  if (plddt === undefined || plddt.length === 0) return 0;
  if (Array.isArray(entities) && entities.length > 0
      && !entities.some((entity) => (entity?.type ?? "protein") === "protein")) {
    return 0;
  }
  if (typeof pdb === "string" && pdb.length > 0) {
    const seen = new Set();
    const isProtein = [];
    for (const line of pdb.split("\n")) {
      if (!line.startsWith("ATOM  ") && !line.startsWith("HETATM")) continue;
      const resKey = `${line[21] ?? " "}:${line.slice(22, 27)}`;
      if (seen.has(resKey)) continue;
      seen.add(resKey);
      const resName = line.slice(17, 20).trim().toUpperCase();
      isProtein.push(line.startsWith("ATOM  ") && !NUCLEIC_RESNAMES.has(resName));
    }
    if (isProtein.length === plddt.length) {
      let protein = 0;
      let disordered = 0;
      for (let i = 0; i < isProtein.length; i += 1) {
        if (!isProtein[i]) continue;
        protein += 1;
        if (plddt[i] < 50) disordered += 1;
      }
      return protein === 0 ? 0 : disordered / protein;
    }
  }
  let disordered = 0;
  for (const value of plddt) if (value < 50) disordered += 1;
  return disordered / plddt.length;
}

/**
 * Mol-1 `fix_cterminal_carboxyl_oxygens`: for each chain's last residue that carries live
 * C, CA, O and OXT atoms, keep the oxygen nearer C as O and place OXT as its reflection
 * across the C->CA axis. Applied after confidence scoring, before PDB output.
 */
export function mol1RebuildCterminalOxygens(batch, positions) {
  const mask = batch.predDenseAtomMask ?? batch.refMask;
  const asymId = batch.outputAsymId ?? batch.asymId;
  const resId = batch.residueIndex ?? batch.features?.residueIndex;
  const nameChars = batch.refAtomNameChars;
  if (mask === undefined || asymId === undefined || nameChars === undefined) return positions;
  const dense = batch.dense;
  const lastResOfChain = new Map();
  for (let t = 0; t < batch.tokens; t += 1) {
    if (batch.seqMask !== undefined && !(batch.seqMask[t] > 0)) continue;
    lastResOfChain.set(asymId[t], resId?.[t] ?? (t + 1));
  }
  const slotsOfChain = new Map();
  for (let t = 0; t < batch.tokens; t += 1) {
    if (batch.seqMask !== undefined && !(batch.seqMask[t] > 0)) continue;
    const chain = asymId[t];
    const residue = resId?.[t] ?? (t + 1);
    if (residue !== lastResOfChain.get(chain)) continue;
    let map = slotsOfChain.get(chain);
    if (map === undefined) {
      map = {};
      slotsOfChain.set(chain, map);
    }
    for (let a = 0; a < dense; a += 1) {
      const slot = t * dense + a;
      if (!(mask[slot] > 0)) continue;
      const name = atomName(nameChars, slot);
      if (name === "C" || name === "CA" || name === "O" || name === "OXT") {
        map[name] = slot;
      }
    }
  }
  let out = positions;
  let copied = false;
  for (const map of slotsOfChain.values()) {
    if (map.C === undefined || map.CA === undefined || map.O === undefined || map.OXT === undefined) {
      continue;
    }
    if (!copied) {
      out = Float32Array.from(positions);
      copied = true;
    }
    const cx = out[map.C * 3], cy = out[map.C * 3 + 1], cz = out[map.C * 3 + 2];
    const cax = out[map.CA * 3], cay = out[map.CA * 3 + 1], caz = out[map.CA * 3 + 2];
    const ox = out[map.O * 3], oy = out[map.O * 3 + 1], oz = out[map.O * 3 + 2];
    const xx = out[map.OXT * 3], xy = out[map.OXT * 3 + 1], xz = out[map.OXT * 3 + 2];
    const dO = Math.hypot(ox - cx, oy - cy, oz - cz);
    const dX = Math.hypot(xx - cx, xy - cy, xz - cz);
    const bx = dO <= dX ? ox : xx;
    const by = dO <= dX ? oy : xy;
    const bz = dO <= dX ? oz : xz;
    const norm = Math.max(Math.hypot(cax - cx, cay - cy, caz - cz), 1e-8);
    const ux = (cax - cx) / norm;
    const uy = (cay - cy) / norm;
    const uz = (caz - cz) / norm;
    const vx = bx - cx, vy = by - cy, vz = bz - cz;
    const proj = 2 * (vx * ux + vy * uy + vz * uz);
    out[map.O * 3] = bx;
    out[map.O * 3 + 1] = by;
    out[map.O * 3 + 2] = bz;
    out[map.OXT * 3] = cx + proj * ux - vx;
    out[map.OXT * 3 + 1] = cy + proj * uy - vy;
    out[map.OXT * 3 + 2] = cz + proj * uz - vz;
  }
  return out;
}
