/** Analytical explorer: per-device peaks mirror lmhub/systems/hardware.py.
 * This deliberately simple model is not calibrated cluster telemetry. */
export interface HardwareProfile {
  id: string; memoryGb: number; bandwidthTb: number; bf16: number; fp8: number; fp4: number;
}
export const HARDWARE: HardwareProfile[] = [
  ['a100_80gb',80,2.04,312,0,0], ['h100_sxm',80,3.35,989,1979,0],
  ['h200_sxm',141,4.8,989,1979,0], ['h20_96gb',96,4,148,296,0],
  ['b200_sxm',192,8,2250,4500,9000], ['gb200_nvl72',192,8,2500,5000,10000],
  ['gb300_nvl144',288,8,2500,5000,15000], ['rtx_5090',32,1.79,209,419,838],
  ['tpu_v5p',95,2.76,459,0,0], ['tpu_v6e',32,1.64,918,0,0],
  ['mi300x',192,5.3,1307,2614,0], ['mi355x',288,8,2500,5000,10000],
  ['apple_m4_max',128,.546,45,0,0], ['apple_m3_ultra',512,.819,54,0,0],
].map(([id, memoryGb, bandwidthTb, bf16, fp8, fp4]) => ({
  id: String(id), memoryGb: Number(memoryGb), bandwidthTb: Number(bandwidthTb),
  bf16: Number(bf16), fp8: Number(fp8), fp4: Number(fp4),
}));
export type Precision = 'bf16' | 'fp8' | 'fp4';
export interface RooflineInputs {
  precision: Precision; batch: number; sequence: number; loops: number;
  experts: number; topK: number;
}
export function ceilingTflops(ai: number, bandwidthTb: number, peakTflops: number): number {
  return Math.min(Math.max(0, ai) * Math.max(0, bandwidthTb), Math.max(0, peakTflops));
}
export function estimateRoofline(hw: HardwareProfile, input: RooflineInputs) {
  const precision = hw[input.precision] > 0 ? input.precision : 'bf16';
  const bytes = precision === 'bf16' ? 2 : precision === 'fp8' ? 1 : .5;
  const peak = hw[precision];
  const batch = Math.max(1, Math.floor(input.batch));
  const sequence = Math.max(1, Math.floor(input.sequence));
  const loops = Math.max(1, Math.floor(input.loops));
  const experts = Math.max(1, Math.floor(input.experts));
  const topK = Math.max(1, Math.min(experts, Math.floor(input.topK)));
  // 7B active baseline: 1/3 shared, 2/3 expert pool. Loops tie weights.
  const shared = 7e9 / 3;
  const expertParams = 7e9 * 2 / 3;
  const activeParams = shared + expertParams * topK;
  const totalParams = shared + expertParams * experts;
  const union = experts * (1 - Math.pow(1 - topK / experts, batch * loops));
  const touchedParams = Math.max(activeParams, activeParams / 3 + totalParams * (2 / 3) * union / experts);
  const weightTraffic = touchedParams * bytes * loops;
  // 32 layers, 8 KV heads, head_dim 128; cache is unshared across loops.
  const kvBytes = batch * sequence * 32 * 2 * 8 * 128 * bytes * loops;
  const cacheWrite = batch * 32 * 2 * 8 * 128 * bytes * loops;
  const makePoint = (phase: 'prefill' | 'decode') => {
    const tokens = phase === 'prefill' ? sequence : 1;
    const denseFlops = 2 * activeParams * batch * tokens * loops;
    const pairs = phase === 'prefill' ? sequence * (sequence + 1) / 2 : sequence;
    const attentionFlops = 4 * batch * 32 * 4096 * pairs * loops;
    const flops = denseFlops + attentionFlops;
    const activationIo = 4 * batch * tokens * 32 * 4096 * bytes * loops;
    const traffic = weightTraffic + kvBytes + activationIo + (phase === 'decode' ? cacheWrite : 0);
    const ai = flops / traffic;
    const computeMs = flops / (peak * .65 * 1e12) * 1e3;
    const memoryMs = traffic / (hw.bandwidthTb * 1e12) * 1e3;
    const sfuOps = 5 * batch * 32 * 32 * pairs * loops;
    const sfuMs = sfuOps / (hw.bf16 * 1e12 * .001) * 1e3;
    const latencyMs = Math.max(computeMs, memoryMs, sfuMs);
    const tflops = flops / latencyMs / 1e9;
    return { phase, flops, traffic, ai, tflops, latencyMs, tokensPerSecond: batch * tokens / (latencyMs / 1e3), bottleneck: sfuMs > Math.max(computeMs, memoryMs) ? 'SFU' : computeMs >= memoryMs ? 'Tensor Core' : 'HBM bandwidth' };
  };
  const residentBytes = totalParams * bytes + kvBytes;
  return { precision, peak, ridge: peak / hw.bandwidthTb, residentBytes, kvBytes, weightTraffic, union,
    fits: residentBytes <= hw.memoryGb * 1e9, prefill: makePoint('prefill'), decode: makePoint('decode') };
}

/** Prefer a supplied catalog when it carries usable peak and bandwidth fields. */
export function hardwareProfiles(catalog: Array<Record<string, unknown>> = []): HardwareProfile[] {
  const profiles = new Map(HARDWARE.map((hw) => [hw.id, hw]));
  for (const row of catalog) {
    const id = String(row.id ?? row.hw_id ?? '');
    const base = profiles.get(id);
    const read = (keys: string[], fallback = 0) => { for (const key of keys) { const value = row[key]; if (typeof value === 'number' && Number.isFinite(value)) return value; } return fallback; };
    const profile = { id, memoryGb: read(['memory_gb', 'hbm_gb'], base?.memoryGb), bandwidthTb: read(['hbm_bw_tb_s', 'bandwidth_tb_s'], base?.bandwidthTb), bf16: read(['bf16_tflops', 'peak_bf16_tflops'], base?.bf16), fp8: read(['fp8_tflops', 'peak_fp8_tflops'], base?.fp8), fp4: read(['fp4_tflops', 'peak_fp4_tflops'], base?.fp4) };
    if (id && profile.memoryGb > 0 && profile.bandwidthTb > 0 && profile.bf16 > 0) profiles.set(id, profile);
  }
  return [...profiles.values()];
}
