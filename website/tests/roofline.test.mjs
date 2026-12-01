import assert from 'node:assert/strict';
import test from 'node:test';
import {
  HARDWARE,
  HARDWARE_VENDORS,
  ceilingTflops,
  estimateRoofline,
  groupHardwareByVendor,
  hardwareProfiles,
  hardwareVendor,
} from '../src/lib/roofline.ts';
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
test('loop repetition increases unshared cache and step work; batch MoE widens expert union', () => {
  const base = estimateRoofline(hw, input);
  const loops = estimateRoofline(hw, { ...input, loops: 4 });
  const moe = estimateRoofline(hw, { ...input, experts: 8, topK: 2 });
  const batchedMoe = estimateRoofline(hw, { ...input, batch: 16, experts: 8, topK: 2 });
  assert.equal(loops.kvBytes, 4 * base.kvBytes);
  assert.equal(loops.decode.flops, 4 * base.decode.flops);
  assert.equal(moe.residentBytes, base.residentBytes);
  assert.ok(moe.union >= 2 && moe.union <= 8);
  assert.ok(batchedMoe.weightTraffic > moe.weightTraffic);
  assert.equal(moe.fits, true);
  const smallGpu = HARDWARE.find((row) => row.id === 'rtx_5090');
  assert.equal(estimateRoofline(smallGpu, { ...input, batch: 8, loops: 4 }).fits, false);
});
test('MoE active parameters never exceed total parameters and sparse routing lowers decode FLOPs', () => {
  const base = estimateRoofline(hw, input);
  for (const [experts, topK] of [[4, 1], [8, 2], [16, 2], [16, 4]]) {
    const moe = estimateRoofline(hw, { ...input, experts, topK });
    assert.ok(moe.activeParams <= moe.totalParams, `active <= total for ${topK}/${experts}`);
    assert.ok(moe.activeParams < base.activeParams, `active scales with topK/experts for ${topK}/${experts}`);
    assert.ok(moe.decode.flops < base.decode.flops * 1.1, `decode flops bounded for ${topK}/${experts}`);
  }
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

test('16 hardware profiles include Vera Rubin, TPU v7 Ironwood, and vendor groupings', () => {
  assert.equal(HARDWARE.length, 16);
  for (const id of ['vera_rubin_nvl72', 'tpu_v5p', 'tpu_v6e', 'tpu_v7_ironwood', 'mi300x', 'mi355x']) {
    assert.ok(HARDWARE.some((row) => row.id === id), id);
  }
  assert.equal(hardwareVendor('vera_rubin_nvl72'), 'NVIDIA');
  assert.equal(hardwareVendor('tpu_v7_ironwood'), 'Google');
  assert.equal(hardwareVendor('mi355x'), 'AMD');
  assert.equal(hardwareVendor('apple_m3_ultra'), 'Apple');
  const groups = groupHardwareByVendor(HARDWARE.map((row) => row.id));
  assert.deepEqual(groups.map((g) => g.vendor), [...HARDWARE_VENDORS]);
  assert.equal(groups.reduce((acc, g) => acc + g.items.length, 0), 16);
});

test('GQA explorer matches Python dense, looped MoE, MLA, YOCO-U, and L2-resident roofline math', () => {
  const b200 = HARDWARE.find((row) => row.id === 'b200_sxm');
  const cases = [
    [hw, input, [132282333528064, 18294967296, 23663676416, 15074921472, 205.7748052081574, 4.499976558805971], 'HBM', 'Weights HBM'],
    [hw, { ...input, batch: 4, loops: 2, experts: 8, topK: 2 }, [599506668224512, 90359738368, 99403161328, 30693121776, 1389.8456085743173, 9.162125903283581], 'HBM', 'Weights HBM'],
    [hw, { ...input, arch: 'mla' }, [132282333528064, 32253611008, 22891924480, 14303075328, 205.7748052081574, 4.2695747247761195], 'HBM', 'Weights HBM'],
    [hw, { ...input, arch: 'yoco_u', loops: 2 }, [181928678391808, 23281701376, 33985565184, 21672665600, 326.5422817713332, 6.469452417910448], 'HBM', 'Weights HBM'],
    [b200, { ...input, sequence: 2048, loops: 4, paramsTotalB: 0.04 }, [5055553994752, 4614967296, 9743676416, 1158460416, 19.098064213333334, 0.14480755199999998], 'L2', 'KV/State HBM'],
  ];
  for (const [device, config, expected, regime, bottleneck] of cases) {
    const model = estimateRoofline(device, config);
    const actual = [model.prefill.flops, model.decode.flops, model.prefill.traffic, model.decode.traffic, model.prefill.latencyMs, model.decode.latencyMs];
    actual.forEach((value, i) => assert.ok(Math.abs(value / expected[i] - 1) < 1e-12, `index ${i}: ${value} vs ${expected[i]}`));
    assert.equal(model.loopWeightRegime, regime);
    assert.equal(model.decode.bottleneck, bottleneck);
  }
});
