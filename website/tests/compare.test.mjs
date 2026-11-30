import test from 'node:test';
import assert from 'node:assert/strict';
import { addComparePreset, normalizeRadar, differingConfigKeys, amortizedStateBytes } from '../src/lib/compare.ts';
test('comparison pins are unique and capped at three', () => {
  assert.deepEqual(addComparePreset(['a', 'b', 'c'], 'd'), ['a', 'b', 'c']);
  assert.deepEqual(addComparePreset(['a'], 'a'), ['a']);
  assert.deepEqual(addComparePreset(['a'], 'b'), ['a', 'b']);
});
test('radar normalizes directions and leaves missing values explicit', () => {
  const a = { val_bpb: 1, mqar_acc: 0, induction_acc: 0.5, tokens_per_sec: 2, params_active: 10, kv_or_state_bytes_per_token: 8, fixed_state_bytes: 0 };
  const b = { ...a, val_bpb: 2, mqar_acc: 1, params_active: 20 };
  assert.deepEqual(normalizeRadar(a, [a,b]), [1,0,0.5,0.5,1,0.5]);
  assert.equal(normalizeRadar({...a, val_bpb: NaN}, [a,b])[0], null);
});
test('configuration diff includes only different values including missing fields', () => {
  assert.deepEqual(differingConfigKeys([{mixer:'gqa', norm:'rmsnorm'}, {mixer:'mla', norm:'rmsnorm', loop_repeats:2}]), ['mixer','loop_repeats']);
});

test('radar amortizes fixed state at 2048 tokens instead of treating it as free', () => {
  assert.equal(amortizedStateBytes({kv_or_state_bytes_per_token: 4, fixed_state_bytes: 4096}), 6);
  const state = {val_bpb: 1, mqar_acc: 0.5, induction_acc: 0.5, tokens_per_sec: 1, params_active: 1, kv_or_state_bytes_per_token: 0, fixed_state_bytes: 8192};
  const cache = {...state, kv_or_state_bytes_per_token: 2, fixed_state_bytes: 0};
  assert.equal(normalizeRadar(state, [state, cache])[5], 0);
  assert.equal(normalizeRadar(cache, [state, cache])[5], 1);
});
test('configuration differences show modular axes before dimensions', () => {
  assert.deepEqual(differingConfigKeys([{d_model: 32, mixer:'gqa', pe:'rope'}, {d_model: 64, mixer:'mla', pe:'none'}]), ['mixer','pe','d_model']);
});
