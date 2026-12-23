/**
 * Generic RFD4-Proteina architecture specification resolver.
 *
 * Derives trunk, decoder, and encoder dimensions, norm/gate/write modes, per-layer pair
 * bitmasks, optional linear biases, optional autoencoder pair track, and optional auxiliary
 * heads strictly from config, manifest, and weight-shape metadata (without forcing lazy
 * tensor decode).
 */

const VALID_PAIR_WRITE = new Set(['hadamard', 'sum']);
const VALID_TRI_MULT_GATE = new Set(['sigmoid', 'silu']);
const VALID_OUTPUT_PARAM = new Set(['v', 'x_1']);

/**
 * Normalize a norm type string into canonical `'rmsnorm' | 'layernorm'`.
 * @param {string|null|undefined} value
 * @param {'rmsnorm'|'layernorm'} [fallback='layernorm']
 * @returns {'rmsnorm'|'layernorm'}
 */
export function normalizeNormType(value, fallback = 'layernorm') {
  if (value == null || value === '') return fallback;
  const s = String(value).toLowerCase();
  if (s === 'layernorm' || s === 'layer_norm' || s === 'ln') return 'layernorm';
  if (s === 'rmsnorm' || s === 'rms_norm' || s === 'rms' || s.startsWith('rmsnorm_')) return 'rmsnorm';
  throw new Error(`Unsupported normType: ${value}`);
}

/** Map canonical norm type to CPU/WebGL norm identifier. */
export function toCpuNormType(normType) {
  return normalizeNormType(normType) === 'layernorm' ? 'layer_norm' : 'rmsnorm_torch';
}

/** Map canonical norm type to WebGPU kernel norm identifier. */
export function toGpuNormType(normType) {
  return normalizeNormType(normType) === 'layernorm' ? 'ln' : 'rms';
}

/**
 * Build a lightweight `name -> shape` index from weights and/or manifest without invoking lazy `.data` getters.
 * @param {object|null|undefined} weights
 * @param {object|null|undefined} manifest
 * @returns {Map<string, number[]|null>}
 */
function buildTensorIndex(weights, manifest) {
  const index = new Map();
  const addSource = (src) => {
    if (!src || typeof src !== 'object') return;
    const map = src.tensors && typeof src.tensors === 'object' ? src.tensors : src;
    for (const key of Object.keys(map)) {
      const entry = map[key];
      if (!entry) continue;
      if (Array.isArray(entry.shape)) {
        index.set(key, entry.shape);
      } else if (ArrayBuffer.isView(entry)) {
        const existing = index.get(key);
        const existingCount =
          Array.isArray(existing) && existing.every((d) => Number.isInteger(d) && d >= 0)
            ? existing.reduce((acc, d) => acc * d, 1)
            : -1;
        if (existingCount !== entry.length) {
          index.set(key, [entry.length]);
        }
      } else if (!index.has(key)) {
        index.set(key, null);
      }
    }
  };
  addSource(manifest);
  addSource(weights);
  return index;
}

function shapeDim(index, name, axis) {
  const sh = index.get(name);
  if (!Array.isArray(sh) || sh.length <= axis) return null;
  const v = sh[axis];
  return Number.isInteger(v) && v > 0 ? v : null;
}

function hasPrefix(index, prefix) {
  for (const key of index.keys()) {
    if (key.startsWith(prefix)) return true;
  }
  return false;
}

function detectLayerCount(index, prefix) {
  const re = new RegExp(`^${prefix.replace(/\./g, '\\.')}\\.transformer_layers\\.(\\d+)\\.`);
  let maxIdx = -1;
  for (const key of index.keys()) {
    const m = re.exec(key);
    if (m) {
      const idx = Number(m[1]);
      if (idx > maxIdx) maxIdx = idx;
    }
  }
  return maxIdx >= 0 ? maxIdx + 1 : 0;
}

function firstTriMultC(index, prefix, nLayers) {
  for (let l = 0; l < nLayers; l += 1) {
    for (const dir of ['tri_mult_out', 'tri_mult_outgoing', 'tri_mult_in', 'tri_mult_incoming']) {
      const d = shapeDim(index, `${prefix}.pair_update_layers.${l}.${dir}.linear_a_p.weight`, 0);
      if (d) return d;
    }
  }
  return null;
}

function detectPairDimFromWeights(index, prefix, nLayers) {
  const direct =
    shapeDim(index, `${prefix}.pair_rep_factory.linear_out.weight`, 0) ??
    shapeDim(index, `${prefix}.pair_repr_builder.init_repr_factory.linear_out.weight`, 0) ??
    shapeDim(index, `${prefix}.init_pair_repr_factory.linear_out.weight`, 0);
  if (direct) return direct;
  for (let l = 0; l < nLayers; l += 1) {
    const linX0 = shapeDim(index, `${prefix}.pair_update_layers.${l}.linear_x.weight`, 0);
    if (linX0 && linX0 % 2 === 0) return linX0 / 2;
    const biasIn = shapeDim(index, `${prefix}.transformer_layers.${l}.mhba.mha.to_bias.weight`, 1);
    if (biasIn) return biasIn;
    const p2sIn =
      shapeDim(index, `${prefix}.pair_to_single.${l}.linear.weight`, 1) ??
      shapeDim(index, `${prefix}.pair_to_single.${l}.weight`, 1);
    if (p2sIn) return p2sIn;
  }
  return null;
}

function detectBiasFlags(index, cfg, prefix, nLayers) {
  const l0 = `${prefix}.transformer_layers.0`;
  const hasWeights = hasPrefix(index, `${prefix}.`);
  const triBiasFromWeights = (() => {
    for (let l = 0; l < nLayers; l += 1) {
      for (const dir of ['tri_mult_out', 'tri_mult_outgoing', 'tri_mult_in', 'tri_mult_incoming']) {
        if (
          index.has(`${prefix}.pair_update_layers.${l}.${dir}.linear_a_p.bias`) ||
          index.has(`${prefix}.pair_update_layers.${l}.${dir}.linear_z.bias`) ||
          index.has(`${prefix}.pair_update_layers.${l}.${dir}.linear_g.bias`)
        ) {
          return true;
        }
      }
    }
    return false;
  })();
  return {
    qkv: hasWeights ? index.has(`${l0}.mhba.mha.to_qkv.bias`) : Boolean(cfg.qkv_bias ?? true),
    g: hasWeights ? index.has(`${l0}.mhba.mha.to_g.bias`) : Boolean(cfg.g_bias ?? true),
    out: hasWeights ? index.has(`${l0}.mhba.mha.to_out_node.bias`) : Boolean(cfg.out_bias ?? true),
    adalnBeta: hasWeights ? index.has(`${l0}.mhba.adaln.to_beta.bias`) : Boolean(cfg.adaln_beta_bias ?? false),
    triMult: hasWeights ? triBiasFromWeights : Boolean(cfg.tri_mult_bias ?? true),
  };
}

function inferNormFromWeights(index, prefix, hasWeights) {
  if (hasWeights && index.has(`${prefix}.transformer_layers.0.mhba.mha.node_norm.weight`)) {
    return index.has(`${prefix}.transformer_layers.0.mhba.mha.node_norm.bias`) ? 'layernorm' : 'rmsnorm';
  }
  return 'layernorm';
}

function validateCommon({ D, H, nLayers, pairWrite, triMultGate }) {
  if (!Number.isInteger(D) || D <= 0) throw new RangeError(`Invalid token_dim D=${D}`);
  if (!Number.isInteger(H) || H <= 0) throw new RangeError(`Invalid nheads H=${H}`);
  if (D % H !== 0) throw new RangeError(`token_dim (${D}) must be divisible by nheads (${H})`);
  if (!Number.isInteger(nLayers) || nLayers < 0) throw new RangeError(`Invalid nlayers=${nLayers}`);
  if (!VALID_PAIR_WRITE.has(pairWrite)) throw new RangeError(`Unsupported pair_write: ${pairWrite}`);
  if (!VALID_TRI_MULT_GATE.has(triMultGate)) throw new RangeError(`Unsupported tri_mult_gate: ${triMultGate}`);
}

/**
 * Resolve trunk (`nn`) architecture specification from config, weights, and/or manifest.
 * @param {object} [cfg]
 * @param {object|null} [weights]
 * @param {object|null} [manifest]
 */
export function resolveTrunkSpec(cfg = {}, weights = null, manifest = null) {
  const c = cfg ?? {};
  const index = buildTensorIndex(weights, manifest);
  const prefix = 'nn';
  const hasWeights = hasPrefix(index, `${prefix}.`);

  const detectedLayers = detectLayerCount(index, prefix);
  const nLayers = c.nlayers ?? (detectedLayers || 14);
  const D =
    c.token_dim ??
    shapeDim(index, `${prefix}.init_repr_factory.linear_out.weight`, 0) ??
    shapeDim(index, `${prefix}.transformer_layers.0.mhba.mha.to_out_node.weight`, 0) ??
    768;
  const H =
    c.nheads ??
    shapeDim(index, `${prefix}.transformer_layers.0.mhba.mha.to_bias.weight`, 0) ??
    12;
  const C =
    c.dim_cond ??
    shapeDim(index, `${prefix}.cond_factory.linear_out.weight`, 0) ??
    256;
  const detectedPairDim = detectPairDimFromWeights(index, prefix, nLayers);
  const pairDim = c.pair_repr_dim ?? detectedPairDim ?? (hasWeights ? 0 : 384);
  const pairCondDim =
    c.pair_cond_factory_dim ??
    shapeDim(index, `${prefix}.pair_repr_builder.cond_factory.linear_out.weight`, 0) ??
    C;
  const triMultC =
    c.tri_mult_c ??
    firstTriMultC(index, prefix, nLayers) ??
    (pairDim > 0 ? 256 : 0);
  const latentDim =
    c.latent_z_dim ??
    c.latent_dim ??
    shapeDim(index, `${prefix}.local_latents_linear.1.weight`, 0) ??
    32;
  const nResidueTypes =
    c.sequence_readout?.num_classes ??
    c.n_residue_types ??
    shapeDim(index, `${prefix}.sequence_readout.1.weight`, 0) ??
    147;
  const nTokenTypes = c.n_token_types ?? 7;

  const hasPairUpdate = new Array(nLayers).fill(false);
  const hasPairToSingle = new Array(nLayers).fill(false);
  const everyN = c.update_pair_repr_every_n ?? 2;
  for (let l = 0; l < nLayers; l += 1) {
    if (hasWeights) {
      hasPairUpdate[l] =
        index.has(`${prefix}.pair_update_layers.${l}.linear_x.weight`) ||
        index.has(`${prefix}.pair_update_layers.${l}.tri_mult_out.linear_a_p.weight`);
      hasPairToSingle[l] =
        index.has(`${prefix}.transformer_layers.${l}.mhba.mha.to_bias.weight`) ||
        index.has(`${prefix}.pair_to_single.${l}.linear.weight`) ||
        index.has(`${prefix}.pair_to_single.${l}.weight`);
    } else {
      hasPairUpdate[l] = Array.isArray(c.pair_update_layers)
        ? c.pair_update_layers.includes(l)
        : Boolean((c.update_pair_repr ?? true) && pairDim > 0 && l < nLayers - 1 && everyN > 0 && l % everyN === 0);
      hasPairToSingle[l] = Array.isArray(c.pair_to_single_layers)
        ? c.pair_to_single_layers.includes(l)
        : Boolean(pairDim > 0 && (c.use_attn_pair_bias ?? true));
    }
  }

  const useTriMult =
    c.use_tri_mult ??
    (hasWeights ? firstTriMultC(index, prefix, nLayers) != null : hasPairUpdate.some(Boolean));
  const useQkNorm =
    c.use_qkln ??
    (hasWeights ? index.has(`${prefix}.transformer_layers.0.mhba.mha.q_layer_norm.weight`) : true);
  const pairWrite = c.pair_write ?? 'sum';
  const triMultGate = c.tri_mult_gate ?? 'sigmoid';
  const inferredNorm = inferNormFromWeights(index, prefix, hasWeights);
  const normType = normalizeNormType(c.norm_type, inferredNorm);
  const hasPairCond =
    pairDim > 0 &&
    (hasWeights
      ? index.has(`${prefix}.pair_repr_builder.cond_factory.linear_out.weight`)
      : Array.isArray(c.feats_pair_cond)
        ? c.feats_pair_cond.length > 0
        : true);
  const recycleConditioningDim = Math.max(1, c.recycle?.conditioning_dim ?? c.recycle_conditioning_dim ?? 1);
  const op = c.output_parameterization ?? {};
  const outputParameterization = {
    bb_ca: op.bb_ca ?? 'v',
    local_latents: op.local_latents ?? 'v',
  };
  if (!VALID_OUTPUT_PARAM.has(outputParameterization.bb_ca)) {
    throw new RangeError(`Unsupported output_parameterization.bb_ca: ${outputParameterization.bb_ca}`);
  }
  if (!VALID_OUTPUT_PARAM.has(outputParameterization.local_latents)) {
    throw new RangeError(`Unsupported output_parameterization.local_latents: ${outputParameterization.local_latents}`);
  }

  validateCommon({ D, H, nLayers, pairWrite, triMultGate });

  const seqReadoutCfg =
    typeof c.sequence_readout === 'boolean'
      ? c.sequence_readout
      : (c.sequence_readout?.enabled ?? true);
  const recycleCfg =
    typeof c.recycle === 'boolean'
      ? c.recycle
      : (c.recycle?.enabled ?? true);
  const heads = {
    sequenceReadout: hasWeights
      ? index.has(`${prefix}.sequence_readout.1.weight`)
      : Boolean(seqReadoutCfg),
    insertion: hasWeights
      ? index.has(`${prefix}.insertion_q_proj.weight`) && index.has(`${prefix}.insertion_k_proj.weight`)
      : Boolean(c.insertion_head ?? c.use_insertion_head ?? false),
    recycling: hasWeights
      ? index.has(`${prefix}.s_cycle_proj.weight`) && (pairDim === 0 || index.has(`${prefix}.z_cycle_proj.weight`))
      : Boolean(recycleCfg),
  };

  return {
    D,
    H,
    headDim: D / H,
    C,
    pairDim,
    hasPairTrack: pairDim > 0,
    pairCondDim,
    hasPairCond,
    triMultC,
    latentDim,
    nResidueTypes,
    nTokenTypes,
    nLayers,
    hasPairUpdate,
    hasPairToSingle,
    useTriMult: Boolean(useTriMult),
    useQkNorm: Boolean(useQkNorm),
    pairWrite,
    triMultGate,
    normType,
    recycleConditioningDim,
    outputParameterization,
    hasBias: detectBiasFlags(index, c, prefix, nLayers),
    heads,
  };
}

/**
 * Resolve autoencoder (`decoder` or `encoder`) architecture specification from config, weights, and/or manifest.
 * When no AE pair track is present, `aePairDim` is `0`, `hasPairTrack` is `false`, and all per-layer pair
 * bitmasks are `false` (zero allocations and zero dispatches).
 *
 * @param {'decoder'|'encoder'} kind
 * @param {object} [cfg]
 * @param {object|null} [weights]
 * @param {object|null} [manifest]
 */
export function resolveAutoencoderSpec(kind, cfg = {}, weights = null, manifest = null) {
  if (kind !== 'decoder' && kind !== 'encoder') {
    throw new RangeError(`Invalid autoencoder component kind: ${kind}`);
  }
  const c = cfg ?? {};
  const index = buildTensorIndex(weights, manifest);
  const prefix = `autoencoder.${kind}`;
  const hasWeights = hasPrefix(index, `${prefix}.`);

  const detectedLayers = detectLayerCount(index, prefix);
  const nLayers = c.nlayers ?? (detectedLayers || 12);
  const D =
    c.token_dim ??
    shapeDim(index, `${prefix}.init_repr_factory.linear_out.weight`, 0) ??
    shapeDim(index, `${prefix}.transformer_layers.0.mhba.mha.to_out_node.weight`, 0) ??
    768;
  const H =
    c.nheads ??
    shapeDim(index, `${prefix}.transformer_layers.0.mhba.mha.to_bias.weight`, 0) ??
    12;
  const C =
    c.dim_cond ??
    shapeDim(index, `${prefix}.transition_c_1.linear_out.weight`, 0) ??
    shapeDim(index, `${prefix}.transformer_layers.0.mhba.adaln.norm_cond.weight`, 0) ??
    128;
  const latentDim =
    c.latent_z_dim ??
    c.latent_dim ??
    (kind === 'encoder'
      ? (() => {
          const out = shapeDim(index, `${prefix}.latent_decoder_mean_n_log_scale.1.weight`, 0);
          return out && out % 2 === 0 ? out / 2 : null;
        })()
      : null) ??
    32;
  const nResidueTypes =
    c.n_residue_types ??
    (kind === 'decoder' ? shapeDim(index, `${prefix}.logit_linear.1.weight`, 0) : null) ??
    147;
  const nTokenTypes = c.n_token_types ?? 7;

  // Determine whether this AE component actually carries a pair track.
  const detectedPairDim = detectPairDimFromWeights(index, prefix, nLayers);
  const hasAnyPairWeight =
    hasWeights &&
    (detectedPairDim != null ||
      hasPrefix(index, `${prefix}.pair_rep_factory.`) ||
      hasPrefix(index, `${prefix}.pair_update_layers.`) ||
      hasPrefix(index, `${prefix}.pair_to_single.`) ||
      hasPrefix(index, `${prefix}.init_pair_repr_factory.`) ||
      hasPrefix(index, `${prefix}.pair_repr_builder.`));

  const configPairActive = Boolean(
    c.use_attn_pair_bias === true ||
      c.update_pair_repr === true ||
      c.use_pair_repr === true ||
      (Number.isFinite(c.ae_pair_dim) && c.ae_pair_dim > 0) ||
      (Array.isArray(c.pair_update_layers) && c.pair_update_layers.length > 0) ||
      (Array.isArray(c.pair_to_single_layers) && c.pair_to_single_layers.length > 0),
  );

  const rawAePairDim = hasWeights
    ? (hasAnyPairWeight ? (detectedPairDim ?? c.ae_pair_dim ?? c.pair_repr_dim ?? 0) : 0)
    : (configPairActive ? (c.ae_pair_dim ?? c.pair_repr_dim ?? 0) : 0);
  const aePairDim = rawAePairDim > 0 ? rawAePairDim : 0;
  const hasPairTrack = aePairDim > 0;

  const hasPairUpdate = new Array(nLayers).fill(false);
  const hasPairToSingle = new Array(nLayers).fill(false);
  const everyN = c.update_pair_repr_every_n ?? 2;
  if (hasPairTrack) {
    for (let l = 0; l < nLayers; l += 1) {
      if (hasWeights) {
        hasPairUpdate[l] =
          index.has(`${prefix}.pair_update_layers.${l}.linear_x.weight`) ||
          index.has(`${prefix}.pair_update_layers.${l}.tri_mult_out.linear_a_p.weight`);
        hasPairToSingle[l] =
          index.has(`${prefix}.transformer_layers.${l}.mhba.mha.to_bias.weight`) ||
          index.has(`${prefix}.pair_to_single.${l}.linear.weight`) ||
          index.has(`${prefix}.pair_to_single.${l}.weight`);
      } else {
        hasPairUpdate[l] = Array.isArray(c.pair_update_layers)
          ? c.pair_update_layers.includes(l)
          : Boolean(c.update_pair_repr && l < nLayers - 1 && everyN > 0 && l % everyN === 0);
        hasPairToSingle[l] = Array.isArray(c.pair_to_single_layers)
          ? c.pair_to_single_layers.includes(l)
          : Boolean(c.use_attn_pair_bias ?? true);
      }
    }
  }

  const triMultC = hasPairTrack
    ? (c.tri_mult_c ?? firstTriMultC(index, prefix, nLayers) ?? aePairDim)
    : 0;
  const useTriMult = hasPairTrack
    ? Boolean(c.use_tri_mult ?? (hasWeights ? firstTriMultC(index, prefix, nLayers) != null : hasPairUpdate.some(Boolean)))
    : false;
  const useQkNorm =
    c.use_qkln ??
    (hasWeights ? index.has(`${prefix}.transformer_layers.0.mhba.mha.q_layer_norm.weight`) : true);
  const pairWrite = c.pair_write ?? 'sum';
  const triMultGate = c.tri_mult_gate ?? 'sigmoid';
  const inferredNorm = inferNormFromWeights(index, prefix, hasWeights);
  const normType = normalizeNormType(c.norm_type, inferredNorm);
  const absCoors = Boolean(c.abs_coors ?? true);

  validateCommon({ D, H, nLayers, pairWrite, triMultGate });

  return {
    kind,
    prefix,
    D,
    H,
    headDim: D / H,
    C,
    latentDim,
    nResidueTypes,
    nTokenTypes,
    nLayers,
    aePairDim,
    hasPairTrack,
    triMultC,
    hasPairUpdate,
    hasPairToSingle,
    useTriMult,
    useQkNorm: Boolean(useQkNorm),
    pairWrite,
    triMultGate,
    normType,
    absCoors,
    hasBias: detectBiasFlags(index, c, prefix, nLayers),
  };
}

/**
 * Resolve full RFD4-Proteina model specification (`trunk`, `decoder`, `encoder`) from generic
 * config, weights, and/or manifest metadata.
 *
 * @param {{config?: object|null, weights?: object|null, manifest?: object|null}} [src]
 */
export function resolveRfd4pModelSpec({ config = null, weights = null, manifest = null } = {}) {
  const root = config?.config ?? config ?? {};
  const nnCfg = root.nn ?? {};
  const aeRoot = root.autoencoder_config?.nn_ae ?? root.autoencoder_config ?? {};
  const sharedAe = {
    latent_z_dim: aeRoot.latent_z_dim,
    latent_dim: aeRoot.latent_dim,
    n_residue_types: aeRoot.n_residue_types,
    n_token_types: aeRoot.n_token_types,
  };
  const decCfg = { ...sharedAe, ...(aeRoot.decoder ?? {}) };
  const encCfg = { ...sharedAe, ...(aeRoot.encoder ?? {}) };

  return {
    trunk: resolveTrunkSpec(nnCfg, weights, manifest),
    decoder: resolveAutoencoderSpec('decoder', decCfg, weights, manifest),
    encoder: resolveAutoencoderSpec('encoder', encCfg, weights, manifest),
  };
}
