import assert from 'node:assert/strict';
import test from 'node:test';
import { createPresetConfig } from '../src/lib/composerConfig.ts';
const defaults = { seq_len: 2048, loop_repeats: 2, mixer: 'gqa', ffn: 'swiglu', memory_aug: 'none', moe_balance: 'aux_loss' };
test('external and select loads share deterministic hybrid/URM normalization', () => {
  const hybrid = createPresetConfig({ name: 'hybrid_kda_mla', config_summary: { mixer: 'gqa', loop_repeats: 3, loop_share_global_kv: true } }, defaults);
  assert.equal(hybrid.mixer, 'hybrid_kda_mla');
  const urm = createPresetConfig({ name: 'loop_urm', config_summary: { mixer: 'gqa', ffn: 'conv_swiglu', loop_mode: 'fixed_recursive' } }, defaults);
  assert.equal(urm.loop_repeats, 4);
  assert.equal(urm.loop_share_global_kv, false);
  assert.equal(urm.moe_loop_router_mode, 'shared');
  assert.equal(urm.memory_aug, 'none');
});
test('loading a sparse config resets optional fields instead of leaking old preset state', () => {
  const previous = createPresetConfig({ name: 'custom', config_summary: { mixer: 'gqa', memory_aug: 'pkm', moe_balance: 'relu_routing', moe_loop_router_mode: 'per_step', loop_share_global_kv: true } }, defaults);
  const next = createPresetConfig({ name: 'dense', config_summary: { mixer: 'mha' } }, defaults);
  assert.equal(previous.memory_aug, 'pkm');
  assert.equal(next.memory_aug, 'none');
  assert.equal(next.moe_balance, 'aux_loss');
  assert.equal(next.loop_share_global_kv, false);
  assert.equal(next.moe_loop_router_mode, 'shared');
});

test('new hybrid names preserve the explicit mixer instead of guessing a topology', () => {
  assert.equal(createPresetConfig({ name: 'future_hybrid', config_summary: { mixer: 'hymba' } }, defaults).mixer, 'hymba');
});

test('new mode defaults reset and explicit preset modes survive loading', async () => {
  const { normalizeComposerConfig, COMPOSER_OPTIMIZERS } = await import('../src/lib/composerConfig.ts');
  assert.equal(COMPOSER_OPTIMIZERS.length, 24);
  assert.equal(new Set(COMPOSER_OPTIMIZERS).size, 24);
  assert.ok(COMPOSER_OPTIMIZERS.includes('anvil_hybrid'));
  assert.ok(COMPOSER_OPTIMIZERS.includes('streaming_muon'));
  const cfg = createPresetConfig({ name: 'custom', config_summary: {
    mixer: 'stable_gdn2', stable_gdn2_mode: 'j_proj', ffn: 'situ_glu',
    pe: 'half_truncated_rope', residual: 'mudd', paired_heads: true, n_heads: 4,
    softcap_mode: 'isru', logit_softcap: 15, lm_loss_mode: 'tsallis_fy', lm_loss_alpha: 1.7,
    use_value_embed: true, value_embed_pattern: 'ends',
  } }, defaults);
  assert.equal(cfg.stable_gdn2_mode, 'j_proj');
  assert.equal(cfg.pe, 'half_truncated_rope');
  assert.equal(cfg.ffn, 'situ_glu');
  assert.equal(cfg.residual, 'mudd');
  assert.equal(cfg.softcap_mode, 'isru');
  assert.equal(cfg.lm_loss_alpha, 1.7);
  assert.equal(cfg.value_embed_pattern, 'ends');
  const clean = createPresetConfig({ name: 'dense', config_summary: { mixer: 'gqa' } }, defaults);
  assert.equal(clean.softcap_mode, 'tanh');
  assert.equal(clean.key_offset, false);
  assert.equal(clean.paired_heads, false);
  assert.equal(clean.moe_renorm, true);
  assert.equal(clean.value_embed_pattern, 'all');
  const edited = normalizeComposerConfig({ ...cfg, mixer: 'gqa', n_heads: 3, lm_loss_mode: 'renyi', use_value_embed: false });
  assert.equal(edited.stable_gdn2_mode, 'symmetric');
  assert.equal(edited.paired_heads, false);
  assert.equal(edited.lm_loss_alpha, 0.5);
  assert.equal(edited.value_embed_pattern, 'all');
  assert.equal(normalizeComposerConfig({ ...cfg, lm_loss_alpha: 3 }).lm_loss_alpha, 1.5);
});

test('K3 preserves actual hybrid scheduling and latent expert controls', () => {
  const cfg = createPresetConfig({ name: 'k3', config_summary: {
    mixer: 'kda', hybrid_global_every: 4, hybrid_global_mixer: 'mla',
    hybrid_global_pe: 'nope', ffn: 'latent_moe', moe_expert_ffn: 'situ_glu',
    moe_bottleneck_norm: true, moe_renorm: false,
  } }, defaults);
  assert.equal(cfg.mixer, 'kda');
  assert.equal(cfg.hybrid_global_every, 4);
  assert.equal(cfg.moe_expert_ffn, 'situ_glu');
  assert.equal(cfg.moe_bottleneck_norm, true);
  assert.equal(cfg.moe_renorm, false);
});
