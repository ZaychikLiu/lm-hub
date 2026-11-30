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
