import assert from 'node:assert/strict';
import test from 'node:test';
import { HARDWARE, ceilingTflops, estimateRoofline, hardwareProfiles } from '../src/lib/roofline.ts';
const hw = HARDWARE.find((row) => row.id === 'h100_sxm');
const input = { precision: 'bf16', batch: 1, sequence: 8192, loops: 1, experts: 1, topK: 1 };
test('roofline joins bandwidth and compute bounds continuously at ridge', () => {
  const ridge = hw.bf16 / hw.bandwidthTb;
  assert.ok(Math.abs(ceilingTflops(ridge, hw.bandwidthTb, hw.bf16) - hw.bf16) < 1e-9);
  assert.equal(ceilingTflops(ridge * 2, hw.bandwidthTb, hw.bf16), hw.bf16);
  assert.ok(Math.abs(ceilingTflops(ridge / 2, hw.bandwidthTb, hw.bf16) - hw.bf16 / 2) < 1e-9);
});
test('prefill is more compute intensive; batching amortizes weight traffic', () => {
  const base = estimateRoofline(hw, input);
  const batched = estimateRoofline(hw, { ...input, batch: 16 });
  assert.ok(base.prefill.ai > base.decode.ai);
  assert.ok(batched.decode.ai > base.decode.ai);
  assert.equal(base.weightTraffic, batched.weightTraffic);
  assert.ok(batched.kvBytes > base.kvBytes);
});
test('loop repetition increases unshared cache and step work; expert pool consumes memory', () => {
  const base = estimateRoofline(hw, input);
  const loops = estimateRoofline(hw, { ...input, loops: 4 });
  const moe = estimateRoofline(hw, { ...input, experts: 8, topK: 2 });
  assert.equal(loops.kvBytes, 4 * base.kvBytes);
  assert.equal(loops.decode.flops, 4 * base.decode.flops);
  assert.ok(moe.residentBytes > base.residentBytes);
  assert.ok(moe.union >= 2 && moe.union <= 8);
  assert.equal(moe.fits, false);
});
test('unsupported precision falls back and all hardware estimates remain finite', () => {
  for (const item of HARDWARE) {
    const result = estimateRoofline(item, { ...input, precision: 'fp4' });
    assert.ok(Number.isFinite(result.decode.latencyMs) && result.decode.latencyMs > 0);
    if (!item.fp4) assert.equal(result.precision, 'bf16');
  }
});
test('supplied hardware specs override catalog and reject invalid new devices', () => {
  const profiles = hardwareProfiles([{ id: hw.id, hbm_bw_tb_s: 10 }, { id: 'invalid', memory_gb: 80 }]);
  assert.equal(profiles.find((row) => row.id === hw.id).bandwidthTb, 10);
  assert.equal(profiles.some((row) => row.id === 'invalid'), false);
});

test('14 hardware profiles include checked-in TPU and AMD devices', () => {
  assert.equal(HARDWARE.length, 14);
  for (const id of ['tpu_v5p', 'tpu_v6e', 'mi300x', 'mi355x']) assert.ok(HARDWARE.some((row) => row.id === id));
});

test('GQA explorer agrees with Python source for dense and looped MoE inputs', () => {
  // lmhub.systems.roofline.analyze_roofline, explicit GQA memory profile with
  // cache_repeats=loops, 32 layers/query heads, 8 KV heads, head_dim=128.
  const cases = [
    [input, [132282333528064, 18294967296, 23663676416, 15074921472, 205.7748052081574, 4.499976558805971]],
    [{ ...input, batch: 4, loops: 2, experts: 8, topK: 2 }, [1669928001557845.2, 221026405034.66666, 188053022981.6458, 119342983429.64583, 2597.6946434749093, 35.624771173028606]],
  ];
  for (const [config, expected] of cases) {
    const model = estimateRoofline(hw, config);
    const actual = [model.prefill.flops, model.decode.flops, model.prefill.traffic, model.decode.traffic, model.prefill.latencyMs, model.decode.latencyMs];
    actual.forEach((value, i) => assert.ok(Math.abs(value / expected[i] - 1) < 1e-12));
  }
});
