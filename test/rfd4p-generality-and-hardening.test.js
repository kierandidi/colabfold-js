/**
 * Regression & generality suite for RFD4P clean-room model spec resolution and hardened JS/GPU/exporter paths.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { execFileSync } from 'node:child_process';

import { resolveAutoencoderSpec, resolveRfd4pModelSpec, resolveTrunkSpec, toCpuNormType, toGpuNormType } from '../shared/rfd4p/model-spec.js';
import { noiseSchedule, scheduleTsrSafe, tsrRatio } from '../shared/rfd4p/flow.js';
import { fetchSafetensors, fetchShardedWeights, parseSafetensors } from '../shared/rfd4p/safetensors.js';
import { trunkSeqFeatures } from '../shared/rfd4p/features.js';
import { parseConditionSpecYaml } from '../shared/rfd4p/pipeline/spec.js';
import { parseCifBlock } from '../shared/rfd4p/pipeline/cif.js';
import { toCifString, toPdbString } from '../shared/rfd4p/output.js';
import { forwardTrunkCpu, pairReprUpdate, triangleMultiplicativeUpdate } from '../cpu/rfd4p/reference.js';
import { encodeLatentsCpu, encoderSeqFeatures } from '../cpu/rfd4p/encoder.js';
import { decodeLatentsCpu } from '../cpu/rfd4p/decoder.js';

function t(shape, fill = 0.05) {
  const len = shape.reduce((a, b) => a * b, 1);
  const data = new Float32Array(len);
  for (let i = 0; i < len; i += 1) data[i] = ((i % 7) - 3) * fill + 0.02;
  return { data, shape };
}

function addTokenLayer(w, p, { D, C, P = 0, H = 2 }) {
  const add = (k, sh, f = 0.05) => { w[`${p}.${k}`] = t(sh, f); };
  for (const q of ['mhba.adaln', 'transition.adaln']) {
    add(`${q}.norm_cond.weight`, [C], 0.1); add(`${q}.to_gamma.0.weight`, [D, C]); add(`${q}.to_beta.weight`, [D, C]);
  }
  add('mhba.mha.node_norm.weight', [D], 0.1); add('mhba.mha.to_qkv.weight', [3 * D, D]); add('mhba.mha.to_g.weight', [D, D]);
  add('mhba.mha.q_layer_norm.weight', [D], 0.1); add('mhba.mha.k_layer_norm.weight', [D], 0.1);
  if (P > 0) { add('mhba.mha.pair_norm.weight', [P], 0.1); add('mhba.mha.to_bias.weight', [H, P]); }
  add('mhba.mha.to_out_node.weight', [D, D]);
  add('mhba.scale_output.to_adaln_zero_gamma.0.weight', [D, C]); add('transition.scale_output.to_adaln_zero_gamma.0.weight', [D, C]);
  add('transition.transition.swish_linear.0.weight', [8 * D, D]); add('transition.transition.linear_out.weight', [D, 4 * D]);
}

function addPairUpdate(w, p, { D, P, TRI }) {
  const add = (k, sh, f = 0.05) => { w[`${p}.${k}`] = t(sh, f); };
  add('layer_norm_in.weight', [D], 0.1); add('linear_x.weight', [2 * P, D]);
  for (const d of ['tri_mult_out', 'tri_mult_in']) {
    add(`${d}.layer_norm_in.weight`, [P], 0.1); add(`${d}.layer_norm_out.weight`, [TRI], 0.1);
    for (const s of ['a_p', 'a_g', 'b_p', 'b_g']) add(`${d}.linear_${s}.weight`, [TRI, P]);
    add(`${d}.linear_z.weight`, [P, TRI]); add(`${d}.linear_g.weight`, [P, P]);
  }
  add('transition_out.layer_norm.weight', [P], 0.1);
  add('transition_out.linear_1.weight', [2 * P, P]); add('transition_out.linear_2.weight', [P, 2 * P]);
}

function addCondTransitions(w, prefix, C) {
  for (const k of [1, 2]) {
    w[`${prefix}.transition_c_${k}.swish_linear.0.weight`] = t([4 * C, C]);
    w[`${prefix}.transition_c_${k}.linear_out.weight`] = t([C, 2 * C]);
  }
}

test('model-spec resolves generic trunk & separate AE specs with optional pair track and heads', () => {
  const full = resolveRfd4pModelSpec({
    config: {
      nn: {
        token_dim: 64, pair_repr_dim: 32, dim_cond: 16, nheads: 4, nlayers: 3, tri_mult_c: 24,
        pair_write: 'sum', tri_mult_gate: 'silu', norm_type: 'layernorm', n_residue_types: 21, latent_z_dim: 12,
        update_pair_repr: true, update_pair_repr_every_n: 2,
      },
      autoencoder_config: {
        nn_ae: {
          encoder: { token_dim: 48, dim_cond: 12, nheads: 3, nlayers: 2, pair_repr_dim: 16, update_pair_repr: true, latent_z_dim: 12 },
          decoder: { token_dim: 32, dim_cond: 8, nheads: 2, nlayers: 2, pair_repr_dim: 0, n_residue_types: 21, latent_z_dim: 12 },
        },
      },
    },
    weights: {
      'nn.ca_linear.1.weight': t([3, 64]),
      'nn.pair_update_layers.0.linear_x.weight': t([64, 64]),
      'autoencoder.encoder.pair_update_layers.0.linear_x.weight': t([32, 48]),
      'autoencoder.encoder.pair_to_single.0.linear.weight': t([48, 16]),
    },
  });
  assert.equal(full.trunk.D, 64); assert.equal(full.trunk.pairDim, 32);
  assert.equal(full.trunk.pairWrite, 'sum'); assert.equal(full.trunk.triMultGate, 'silu');
  assert.equal(toCpuNormType(full.trunk.normType), 'layer_norm');
  assert.equal(toGpuNormType(full.trunk.normType), 'ln');
  assert.deepEqual(full.trunk.hasPairUpdate, [true, false, false]);
  assert.deepEqual(full.trunk.heads, { sequenceReadout: false, insertion: false, recycling: false });
  assert.equal(full.encoder.D, 48); assert.equal(full.encoder.hasPairTrack, true); assert.equal(full.encoder.aePairDim, 16);
  assert.deepEqual(full.encoder.hasPairUpdate, [true, false]); assert.deepEqual(full.encoder.hasPairToSingle, [true, false]);
  assert.equal(full.decoder.D, 32); assert.equal(full.decoder.hasPairTrack, false); assert.equal(full.decoder.aePairDim, 0);
  assert.equal(resolveTrunkSpec({}, {}).D, 768);
  assert.equal(resolveAutoencoderSpec('decoder', {}, {}).hasPairTrack, false);
});

test('CPU trunk, triMultGate (sigmoid vs silu), pairWrite (hadamard vs sum), and optional AE pair track', () => {
  const n = 2; const D = 8; const P = 4; const C = 4; const TRI = 4; const H = 2; const nTypes = 20; const lat = 6;
  const w = {}; addPairUpdate(w, 'p', { D, P, TRI });
  const x = t([n, D], 0.3).data; const z0 = t([n * n, P], 0.2).data; const mask = new Uint8Array([1, 1]);
  const triSigm = triangleMultiplicativeUpdate(z0, new Uint8Array(n * n).fill(1), n, P, TRI, 'outgoing', w, 'p.tri_mult_out', 1e-5, 'sigmoid');
  const triSilu = triangleMultiplicativeUpdate(z0, new Uint8Array(n * n).fill(1), n, P, TRI, 'outgoing', w, 'p.tri_mult_out', 1e-5, 'silu');
  assert.notDeepEqual(Array.from(triSigm), Array.from(triSilu));
  const pwHad = pairReprUpdate(x, z0, mask, n, D, P, TRI, false, 'hadamard', w, 'p', 1e-5, 'sigmoid');
  const pwSum = pairReprUpdate(x, z0, mask, n, D, P, TRI, false, 'sum', w, 'p', 1e-5, 'silu');
  assert.notDeepEqual(Array.from(pwHad), Array.from(pwSum));

  const tw = {
    'nn.cond_factory.linear_out.weight': t([C, 4]), 'nn.init_repr_factory.linear_out.weight': t([D, 4]),
    'nn.pair_repr_builder.init_repr_factory.linear_out.weight': t([P, 4]), 'nn.pair_repr_builder.init_repr_factory.ln_out.weight': t([P], 0.1),
    'nn.pair_repr_builder.cond_factory.linear_out.weight': t([C, 2]), 'nn.pair_repr_builder.cond_factory.ln_out.weight': t([C], 0.1),
    'nn.pair_repr_builder.adaln.norm_cond.weight': t([C], 0.1),
    'nn.pair_repr_builder.adaln.to_gamma.0.weight': t([P, C]), 'nn.pair_repr_builder.adaln.to_beta.weight': t([P, C]),
    'nn.ca_linear.0.weight': t([D], 0.1), 'nn.ca_linear.1.weight': t([3, D]),
    'nn.local_latents_linear.0.weight': t([D], 0.1), 'nn.local_latents_linear.1.weight': t([lat, D]),
  };
  addCondTransitions(tw, 'nn', C);
  addTokenLayer(tw, 'nn.transformer_layers.0', { D, C, P, H });
  addTokenLayer(tw, 'nn.transformer_layers.1', { D, C, P, H });
  addPairUpdate(tw, 'nn.pair_update_layers.0', { D, P, TRI });
  const trOut = forwardTrunkCpu(n, { cond0: t([n, 4]).data, seq: t([n, 4]).data, pair: t([n * n, 4]).data, pairCond: t([2]).data }, mask, tw, {
    token_dim: D, pair_repr_dim: P, dim_cond: C, pair_cond_factory_dim: C, tri_mult_c: TRI, nheads: H, nlayers: 2,
    latent_z_dim: lat, n_residue_types: nTypes, norm_type: 'layernorm', pair_write: 'sum', tri_mult_gate: 'silu',
    update_pair_repr: true, update_pair_repr_every_n: 2,
  });
  assert.equal(trOut.bb_ca.length, n * 3); assert.equal(trOut.local_latents.length, n * lat);
  assert.equal(trOut.logits, null); assert.equal(trOut.insertion, null); assert.ok(trOut.bb_ca.every(Number.isFinite));

  const batch = {
    padding_mask: new Uint8Array([1, 1]), is_in_context_conditioning: new Uint8Array([0, 0]),
    supports_local_latent: new Uint8Array([1, 1]), token_type: new Int32Array([0, 0]),
    atom37_mask: new Uint8Array(n * 37).fill(1), coords_nm: t([n * 37 * 3]).data,
  };
  for (const withPair of [false, true]) {
    const ew = {
      'autoencoder.encoder.init_repr_factory.linear_out.weight': t([D, 148]),
      'autoencoder.encoder.latent_decoder_mean_n_log_scale.0.weight': t([D], 0.1),
      'autoencoder.encoder.latent_decoder_mean_n_log_scale.1.weight': t([2 * lat, D]),
    };
    addCondTransitions(ew, 'autoencoder.encoder', C);
    addTokenLayer(ew, 'autoencoder.encoder.transformer_layers.0', { D, C, P: withPair ? P : 0, H });
    if (withPair) {
      addPairUpdate(ew, 'autoencoder.encoder.pair_update_layers.0', { D, P, TRI });
      ew['autoencoder.encoder.pair_to_single.0.linear.weight'] = t([D, P]);
    }
    const enc = encodeLatentsCpu(batch, {
      n, weights: ew, deterministic: true,
      cfg: { token_dim: D, dim_cond: C, nheads: H, nlayers: 1, latent_z_dim: lat, pair_repr_dim: withPair ? P : 0, tri_mult_c: TRI, feats_seq: ['x1_a37coors_nm'] },
    });
    assert.equal(enc.zLatent.length, n * lat); assert.ok(enc.zLatent.every(Number.isFinite));

    const dw = {
      'autoencoder.decoder.init_repr_factory.linear_out.weight': t([D, 3 + lat]),
      'autoencoder.decoder.logit_linear.0.weight': t([D], 0.1), 'autoencoder.decoder.logit_linear.1.weight': t([nTypes, D]),
      'autoencoder.decoder.struct_linear.0.weight': t([D], 0.1), 'autoencoder.decoder.struct_linear.1.weight': t([111, D]),
      'autoencoder.decoder.atom_presence_linear.0.weight': t([D], 0.1), 'autoencoder.decoder.atom_presence_linear.1.weight': t([37, D]),
    };
    addCondTransitions(dw, 'autoencoder.decoder', C);
    addTokenLayer(dw, 'autoencoder.decoder.transformer_layers.0', { D, C, P: withPair ? P : 0, H });
    if (withPair) addPairUpdate(dw, 'autoencoder.decoder.pair_update_layers.0', { D, P, TRI });
    const dec = decodeLatentsCpu(batch, {
      n, caNm: new Float32Array(n * 3), z: enc.zLatent, seq: new Int32Array([0, 0]), weights: dw,
      cfg: { token_dim: D, dim_cond: C, nheads: H, nlayers: 1, latent_z_dim: lat, n_residue_types: nTypes, pair_repr_dim: withPair ? P : 0, tri_mult_c: TRI, feats_seq: ['ca_coors_nm', 'z_latent_seq'] },
    });
    assert.equal(dec.residueType.length, n); assert.ok(dec.coorsNm.every(Number.isFinite));
  }
});

test('hardening regressions: flow, safetensors, features, yaml/cif, output, encoderSeqFeatures', async () => {
  assert.equal(tsrRatio(1.0, 1.0, 1.0), 1);
  assert.equal(scheduleTsrSafe({ mode: 'log', p: 2.0 }, 0).length, 0);
  const g = noiseSchedule(new Float64Array([0.5, 1.0, 1.0]), { mode: 'tan', p: 1, clamp_val: 10 }, { sampling_mode: 'vf_tsr', tsr_k: 1, tsr_sigma: 1 });
  assert.ok(Array.from(g).every(Number.isFinite));

  const badHdr = new ArrayBuffer(16); new DataView(badHdr).setBigUint64(0, 999999n, true);
  assert.throws(() => parseSafetensors(badHdr), /Invalid safetensors header length/);
  const oobHdr = new TextEncoder().encode(JSON.stringify({ x: { dtype: 'F32', shape: [4], data_offsets: [0, 999] } }));
  const oobBuf = new ArrayBuffer(8 + oobHdr.byteLength + 16);
  new DataView(oobBuf).setBigUint64(0, BigInt(oobHdr.byteLength), true);
  new Uint8Array(oobBuf, 8, oobHdr.byteLength).set(oobHdr);
  assert.throws(() => parseSafetensors(oobBuf), /out of bounds/);

  const origFetch = globalThis.fetch;
  try {
    const validHdr = new TextEncoder().encode(JSON.stringify({ a: { dtype: 'F32', shape: [1], data_offsets: [0, 4] } }));
    const valid = new Uint8Array(8 + validHdr.byteLength + 4);
    new DataView(valid.buffer).setBigUint64(0, BigInt(validHdr.byteLength), true);
    valid.set(validHdr, 8); new DataView(valid.buffer).setFloat32(8 + validHdr.byteLength, 3.5, true);
    globalThis.fetch = async () => new Response(new ReadableStream({
      start(c) { c.enqueue(valid.slice(0, 10)); c.enqueue(valid.slice(10)); c.close(); },
    }), { status: 200, headers: { 'content-length': '4' } });
    assert.equal((await fetchSafetensors('https://example.invalid/ok.safetensors', { useCache: false, onProgress: () => {} })).tensors.a.data[0], 3.5);

    let encCalls = 0;
    globalThis.fetch = async (u) => {
      const s = String(u);
      if (s.endsWith('manifest.json')) return new Response(JSON.stringify({ version: 1, bundle: { format: 'f16', bytes: 16 }, shards: [{ file: 'c.bin', bytes: 8, role: 'core' }, { file: 'e.bin', bytes: 8, role: 'encoder' }], tensors: {} }));
      if (s.endsWith('config.json')) return new Response(JSON.stringify({ nn: {} }));
      if (s.endsWith('e.bin')) { encCalls += 1; await new Promise((r) => setTimeout(r, 10)); }
      return new Response(new Uint8Array(8));
    };
    const sh = await fetchShardedWeights('https://example.invalid/w', { useCache: false });
    await Promise.all([sh.loadEncoder(), sh.loadEncoder()]);
    assert.equal(encCalls, 1);
  } finally { globalThis.fetch = origFetch; }

  const b = {
    padding_mask: new Uint8Array([1]), token_type: new Int32Array([3]), atom37_mask: new Uint8Array(37).fill(1),
    atom_mask: new Uint8Array(37).fill(1), chiral_frame_atoms: new Int32Array(12), chiral_frame_mask: new Uint8Array(3),
    condition_coordinate_1_atom: new Float32Array(37 * 3), charge: new Float32Array(37).fill(NaN), element: new Float32Array(37).fill(NaN),
  };
  b.condition_coordinate_1_atom[0] = Infinity; b.condition_coordinate_1_atom[1] = 1; b.condition_coordinate_1_atom[2] = 2;
  const fRes = trunkSeqFeatures(b, {
    n: 1, xt: { bb_ca: new Float32Array(3), local_latents: new Float32Array(32) },
    feats: ['chirality', 'cond_a37coors_nm', 'atom_charge', 'atomic_element'],
    weights: { 'nn.init_repr_factory.feat_creators.2.embedding.weight': t([11, 16], 0.1), 'nn.init_repr_factory.feat_creators.3.embedding.weight': t([128, 16], 0.1) },
  });
  assert.ok(fRes.data.every(Number.isFinite));
  const eRes = encoderSeqFeatures({ padding_mask: new Uint8Array([1]), token_type: new Int32Array([0]), atom37_mask: new Uint8Array(37).fill(1) }, { n: 1, feats: ['atom_coors'], weights: {} });
  assert.equal(eRes.dim, 148); assert.ok(eRes.data.every((v) => v === 0));

  assert.equal(parseConditionSpecYaml('note: "hello \\"world # keep"\n').note, 'hello "world # keep');
  const nums = parseConditionSpecYaml('a: 1e-5\nb: .5\nc: "\n');
  assert.equal(nums.a, 1e-5); assert.equal(nums.b, 0.5); assert.equal(nums.c, '"');
  assert.deepEqual(parseCifBlock('data_first\n_entry.id FIRST\ndata_second\n_entry.id SECOND\n').entry.id, ['FIRST']);
  assert.ok(parseCifBlock('data_t\n_entry.id T\n;unclosed\n_atom_site.id 1\n').atom_site);

  const atoms = [
    { atomName: 'CA', resName: 'ALA', chainId: 'A1', resId: 10000, insCode: '', element: 'C', x: -12345.678, y: 2, z: 3, bFactor: 0, occupancy: 1 },
    { atomName: 'CA', resName: 'GLY', chainId: 'A2', resId: 1, insCode: '', element: 'C', x: NaN, y: 0, z: 0, bFactor: 0, occupancy: 1 },
  ];
  const pdb = toPdbString(atoms);
  assert.ok(!pdb.includes('NaN') && !toCifString(atoms).includes('NaN'));
  for (const line of pdb.split('\n').filter((l) => l.startsWith('ATOM'))) assert.ok(line.length <= 80);
});

test('WebGPU, WebGL, and exporter hardening invariants', () => {
  const trunkSrc = fs.readFileSync('webgpu/rfd4p/trunk.js', 'utf8');
  assert.match(trunkSrc.slice(trunkSrc.indexOf('simStepProgram'), trunkSrc.indexOf('simStepProgram') + 2000), /if\s*\(t\s*>\s*0\.0\)/);
  const engineSrc = fs.readFileSync('webgpu/rfd4p/engine.js', 'utf8');
  assert.match(engineSrc, /vecAStock\s*=\s*!this\.noSubgroups/);
  assert.match(engineSrc, /vecBStock\s*=\s*!this\.noSubgroups/);
  assert.match(fs.readFileSync('webgpu/rfd4p/decoder.js', 'utf8'), /const padRows = this\.outPad - this\.outDim/);
  assert.match(fs.readFileSync('webgl/rfd4p/model.js', 'utf8'), /`to-zplanes-\$\{P\}`/);

  const pyRes = JSON.parse(execFileSync('python3', ['-c', `
import json, numpy as np, tools.export_rfd4p_model as m
qs, ss = m.quantise_int8(np.full((1, 64), 1e-6, dtype=np.float32))
qz, sz = m.quantise_int8(np.zeros((1, 64), dtype=np.float32))
print(json.dumps({
  "ae_dec_pair": bool(m.QUANTIZE_LAYER_RE.search("autoencoder.decoder.pair_update_layers.0.tri_mult_out.linear_a_p.weight")),
  "ae_enc_p2s": bool(m.QUANTIZE_LAYER_RE.search("autoencoder.encoder.pair_to_single.0.linear.weight")),
  "init_pair": bool(m.QUANTIZE_LAYER_RE.search("autoencoder.encoder.init_pair_repr_factory.linear_out.weight")),
  "small_nonzero": bool(float(ss[0]) > 0 and int(qs[0]) > 0),
  "zero_exact": bool(float(sz[0]) == 0.0 and int(qz[0]) == 0),
}))`], { encoding: 'utf8' }));
  assert.deepEqual(pyRes, { ae_dec_pair: true, ae_enc_p2s: true, init_pair: false, small_nonzero: true, zero_exact: true });
});
