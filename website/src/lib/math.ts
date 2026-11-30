import type { ConfigSummary, IsoFlopRow, LearningPoint } from './types';

export function fmtNum(n: number | undefined | null, digits = 3): string {
  if (n === undefined || n === null || !Number.isFinite(n)) return '—';
  return n.toFixed(digits);
}

export function fmtPct(n: number | undefined | null, digits = 1): string {
  if (n === undefined || n === null || !Number.isFinite(n)) return '—';
  return `${(n * 100).toFixed(digits)}%`;
}

export function fmtSigned(n: number | undefined | null, digits = 3): string {
  if (n === undefined || n === null || !Number.isFinite(n)) return '—';
  return `${n >= 0 ? '+' : ''}${n.toFixed(digits)}`;
}

export function fmtCount(n: number | undefined | null): string {
  if (n === undefined || n === null || !Number.isFinite(n)) return '—';
  if (Math.abs(n) >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (Math.abs(n) >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (Math.abs(n) >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(Math.round(n));
}

export function fmtBytes(bytes: number | undefined | null): string {
  if (bytes === undefined || bytes === null || !Number.isFinite(bytes)) return '—';
  if (bytes === 0) return '0 B';
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${Math.round(bytes)} B`;
}

export function fmtFlops(flops: number | undefined | null): string {
  if (flops === undefined || flops === null || !Number.isFinite(flops)) return '—';
  if (flops >= 1e12) return `${(flops / 1e12).toFixed(2)} TFLOP`;
  if (flops >= 1e9) return `${(flops / 1e9).toFixed(2)} GFLOP`;
  if (flops >= 1e6) return `${(flops / 1e6).toFixed(2)} MFLOP`;
  if (flops >= 1e3) return `${(flops / 1e3).toFixed(1)} KFLOP`;
  return `${Math.round(flops)} FLOP`;
}

export type CurveMetric = 'val_bpb' | 'val_loss' | 'mqar_acc' | 'induction_acc';

export function metricValueAtStep(
  row: IsoFlopRow,
  metric: CurveMetric,
  step?: number,
): number {
  const curve = row.learning_curve ?? [];
  if (step === undefined || !curve.length) {
    if (metric === 'val_bpb') return row.val_bpb;
    if (metric === 'val_loss') return row.val_loss;
    if (metric === 'mqar_acc') return row.mqar_acc;
    return row.induction_acc;
  }
  const exact = curve.find((p) => p.step === step);
  if (exact) return exact[metric];
  let nearest: LearningPoint = curve[0]!;
  let best = Math.abs(nearest.step - step);
  for (const pt of curve) {
    const d = Math.abs(pt.step - step);
    if (d < best) {
      nearest = pt;
      best = d;
    }
  }
  return nearest[metric];
}

export function deltaVsBaselineAtStep(
  row: IsoFlopRow,
  baseline: IsoFlopRow | undefined,
  metric: CurveMetric,
  step?: number,
): number {
  const val = metricValueAtStep(row, metric, step);
  if (!baseline) return 0;
  const baseVal = metricValueAtStep(baseline, metric, step);
  return val - baseVal;
}

export interface RankedRun {
  run: IsoFlopRow;
  rank: number;
  score: number;
}

/** Standard competition ranking (1, 1, 3) within tie tolerance. */
export function rankWithTies(
  rows: IsoFlopRow[],
  metric: 'val_bpb' | 'mqar_acc' | 'induction_acc',
  step?: number,
  tieTol = 1e-9,
): RankedRun[] {
  const lowerIsBetter = metric === 'val_bpb';
  const scored = rows.map((run) => ({
    run,
    score: metricValueAtStep(run, metric, step),
  }));
  scored.sort((a, b) => {
    const d = lowerIsBetter ? a.score - b.score : b.score - a.score;
    if (Math.abs(d) > tieTol) return d;
    return a.run.preset.localeCompare(b.run.preset);
  });
  let currentRank = 1;
  return scored.map((item, idx) => {
    if (idx > 0 && Math.abs(item.score - scored[idx - 1]!.score) > tieTol) {
      currentRank = idx + 1;
    }
    return { run: item.run, rank: currentRank, score: item.score };
  });
}

export function computeSharedDomain(
  rows: IsoFlopRow[],
  metric: CurveMetric,
  padFraction = 0.08,
): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const row of rows) {
    const curve = row.learning_curve ?? [];
    if (!curve.length) {
      const v = row[metric];
      if (Number.isFinite(v)) {
        lo = Math.min(lo, v);
        hi = Math.max(hi, v);
      }
    } else {
      for (const pt of curve) {
        const v = pt[metric];
        if (Number.isFinite(v)) {
          lo = Math.min(lo, v);
          hi = Math.max(hi, v);
        }
      }
    }
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [0, 1];
  const span = Math.max(1e-6, hi - lo);
  return [lo - span * padFraction, hi + span * padFraction];
}

export interface PlacedLabel {
  id: string;
  x: number;
  y: number;
  anchor: 'start' | 'end' | 'middle';
  text: string;
  leader?: { x1: number; y1: number; x2: number; y2: number };
}

interface Box {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

function boxesOverlap(a: Box, b: Box, pad = 4): boolean {
  return !(
    a.x2 + pad < b.x1 ||
    b.x2 + pad < a.x1 ||
    a.y2 + pad < b.y1 ||
    b.y2 + pad < a.y1
  );
}

/** 4-direction bounding-box label placement with leader-line offsets for tight clusters. */
export function placeScatterLabels(
  points: Array<{ id: string; px: number; py: number; r: number; label: string; priority: number }>,
  bounds: { minX: number; maxX: number; minY: number; maxY: number },
): Map<string, PlacedLabel> {
  const sorted = [...points].sort((a, b) => b.priority - a.priority);
  const placed: Box[] = points.map((pt) => ({
    x1: pt.px - pt.r - 2,
    y1: pt.py - pt.r - 2,
    x2: pt.px + pt.r + 2,
    y2: pt.py + pt.r + 2,
  }));

  const out = new Map<string, PlacedLabel>();
  const charW = 6.7;
  const labelH = 14;

  for (const pt of sorted) {
    const textW = Math.max(30, pt.label.length * charW);
    const gap = pt.r + 6;
    const candidates: Array<{
      x: number;
      y: number;
      anchor: 'start' | 'end' | 'middle';
      box: Box;
      leader?: { x1: number; y1: number; x2: number; y2: number };
    }> = [
      {
        x: pt.px + gap,
        y: pt.py + 4,
        anchor: 'start',
        box: { x1: pt.px + gap, y1: pt.py - 8, x2: pt.px + gap + textW, y2: pt.py + 6 },
      },
      {
        x: pt.px - gap,
        y: pt.py + 4,
        anchor: 'end',
        box: { x1: pt.px - gap - textW, y1: pt.py - 8, x2: pt.px - gap, y2: pt.py + 6 },
      },
      {
        x: pt.px,
        y: pt.py - gap,
        anchor: 'middle',
        box: { x1: pt.px - textW / 2, y1: pt.py - gap - labelH, x2: pt.px + textW / 2, y2: pt.py - gap + 2 },
      },
      {
        x: pt.px,
        y: pt.py + pt.r + 16,
        anchor: 'middle',
        box: { x1: pt.px - textW / 2, y1: pt.py + pt.r + 4, x2: pt.px + textW / 2, y2: pt.py + pt.r + 18 },
      },
      {
        x: pt.px + 18,
        y: pt.py - 22,
        anchor: 'start',
        box: { x1: pt.px + 18, y1: pt.py - 34, x2: pt.px + 18 + textW, y2: pt.py - 20 },
        leader: { x1: pt.px, y1: pt.py - pt.r, x2: pt.px + 16, y2: pt.py - 24 },
      },
      {
        x: pt.px - 18,
        y: pt.py - 22,
        anchor: 'end',
        box: { x1: pt.px - 18 - textW, y1: pt.py - 34, x2: pt.px - 18, y2: pt.py - 20 },
        leader: { x1: pt.px, y1: pt.py - pt.r, x2: pt.px - 16, y2: pt.py - 24 },
      },
      {
        x: pt.px + 22,
        y: pt.py - 40,
        anchor: 'start',
        box: { x1: pt.px + 22, y1: pt.py - 52, x2: pt.px + 22 + textW, y2: pt.py - 38 },
        leader: { x1: pt.px, y1: pt.py - pt.r, x2: pt.px + 20, y2: pt.py - 42 },
      },
    ];

    for (const cand of candidates) {
      if (
        cand.box.x1 < bounds.minX ||
        cand.box.x2 > bounds.maxX ||
        cand.box.y1 < bounds.minY ||
        cand.box.y2 > bounds.maxY
      ) {
        continue;
      }
      if (!placed.some((b) => boxesOverlap(b, cand.box))) {
        placed.push(cand.box);
        out.set(pt.id, {
          id: pt.id,
          x: cand.x,
          y: cand.y,
          anchor: cand.anchor,
          text: pt.label,
          leader: cand.leader,
        });
        break;
      }
    }
  }
  return out;
}

export interface ComposerEstimate {
  paramsTotal: number;
  paramsActive: number;
  paramsDenseEquiv: number;
  effectiveDepth: number;
  flopsPerToken: number;
  kvOrStateBytesPerToken: number;
  fixedStateBytes: number;
  decodeWeightReadBytes: number;
  decodeArithmeticIntensity: number;
  attnSharePct: number;
}

export const LINEAR_MIXERS = new Set([
  'deltanet',
  'deltaproduct',
  'deltaformer',
  'gdn',
  'gdn2',
  'stable_gdn2',
  'kda',
  'gla',
  'gsa',
  'retnet',
  'hgrn2',
  'mamba2',
  'mamba3',
  'rwkv7',
  'titans',
  'ttt_linear',
  'ttt_mlp',
  'lact',
  'comba',
  'mesanet',
  'path',
  'rodimus',
  'elu_linear',
  'elu_norm',
  'elu_qknorm',
  'log_linear',
  'mom',
  'ham',
  'cyfa',
  'kla',
  'eda',
  'lightning',
  'mlstm',
  'lfm2_conv',
  'gau_relu2',
]);

const MULTI_STREAM_RESIDUALS: Record<string, number> = {
  hc: 4,
  simple_hc: 4,
  mhc: 4,
  mhc_lite: 4,
  go_mhc: 4,
  xhc: 4,
  mhar: 4,
  msar: 3,
  moda: 2,
  attnres: 2,
  block_attnres: 2,
  lr_attnres: 2,
  unet_skip: 2,
  whitematter: 2,
};

/**
 * Analytical 5-axis estimator aligned with lmhub/protocol/compute.py & lmhub/models/lm.py.
 */
export function estimateArchitectureCost(
  cfg: Partial<ConfigSummary> & { seq_len?: number; loop_repeats?: number },
): ComposerEstimate {
  const d = Math.max(32, cfg.d_model ?? 768);
  const L = Math.max(1, cfg.n_layers ?? 12);
  const H = Math.max(1, cfg.n_heads ?? 12);
  const Hkv = Math.max(1, Math.min(H, cfg.n_kv_heads ?? H));
  const hd = Math.max(8, cfg.head_dim ?? Math.floor(d / H));
  const dff = Math.max(32, cfg.d_ff ?? Math.round((d * 8) / 3));
  const S = Math.max(96, cfg.seq_len ?? 2048);
  const vocab = 32000;
  const mixer = cfg.mixer ?? 'gqa';
  const ffn = cfg.ffn ?? 'swiglu';
  const E = Math.max(1, cfg.moe_num_experts ?? 8);
  const K = Math.max(1, Math.min(E, cfg.moe_top_k ?? 2));
  const dExp = Math.max(16, cfg.moe_expert_dim ?? dff);
  const dLat = Math.max(16, cfg.moe_latent_dim ?? Math.floor(d / 2));
  const loopMode = cfg.loop_mode ?? 'none';
  const repeats = loopMode === 'none' ? 1 : Math.max(1, cfg.loop_repeats ?? 2);
  const shareGlobalKv = Boolean(cfg.loop_share_global_kv) || loopMode === 'plt';
  const routerMode = cfg.moe_loop_router_mode ?? 'shared';

  let effectiveDepth = L;
  if (repeats > 1) {
    if ((loopMode === 'prc' || loopMode === 'fixed_recursive') && L >= 3) {
      effectiveDepth = 2 + (L - 2) * repeats;
    } else if (loopMode === 'yoco_u' && L >= 2) {
      const half = Math.floor(L / 2);
      effectiveDepth = half * repeats + (L - half);
    } else {
      effectiveDepth = L * repeats;
    }
  }

  const qProj = mixer === 'tpa' ? 0 : d * H * hd;
  const latentDim = Math.max(32, Math.floor(d / 4));
  const tpaRank = 4;
  const kvProj =
    mixer === 'tpa'
      ? 3 * d * (tpaRank * H + tpaRank * hd)
      : mixer === 'mla'
        ? d * latentDim + latentDim * 2 * H * hd
        : 2 * d * Hkv * hd;
  const outProj = H * hd * d;
  const mixerExtra =
    mixer === 'hymba'
      ? 3 * d * H + d * 4 + 2 * H
      : LINEAR_MIXERS.has(mixer)
        ? 3 * d * H + d * 4
        : 0;
  const mixerParamsLayer = qProj + kvProj + outProj + mixerExtra;

  const isMoe = ffn === 'moe' || ffn === 'latent_moe';
  const effK = isMoe && cfg.moe_balance === 'relu_routing' ? Math.min(E, K + 0.5) : K;
  const ffnMult = ffn === 'relu2' ? 2 : 3;
  const convExtra = ffn === 'conv_swiglu' ? 4 * dff : 0;
  let ffnParamsTotalLayer = ffnMult * d * dff + convExtra;
  let ffnParamsActiveLayer = ffnParamsTotalLayer;
  if (ffn === 'moe') {
    const singleExpert = 3 * d * dExp;
    const routerExtra = repeats > 1 && routerMode === 'per_step' ? repeats * d * E : d * E;
    const sharedExpert = singleExpert;
    ffnParamsTotalLayer = E * singleExpert + sharedExpert + routerExtra;
    ffnParamsActiveLayer = effK * singleExpert + sharedExpert + routerExtra;
  } else if (ffn === 'latent_moe') {
    const proj = 2 * d * dLat;
    const singleLatExpert = 3 * dLat * dExp;
    const routerExtra = repeats > 1 && routerMode === 'per_step' ? repeats * d * E : d * E;
    ffnParamsTotalLayer = proj + E * singleLatExpert + singleLatExpert + routerExtra;
    ffnParamsActiveLayer = proj + effK * singleLatExpert + singleLatExpert + routerExtra;
  }

  const residualMult = MULTI_STREAM_RESIDUALS[cfg.residual ?? 'prenorm'] ?? 1;
  const laurelRank = Math.max(16, Math.floor(d / 4));
  const laurelExtra = cfg.residual === 'laurel' ? 2 * d * laurelRank + 2 * d : 0;
  const norm = cfg.norm ?? 'rmsnorm';
  const normParamsLayer =
    norm === 'param_free_rmsnorm'
      ? 0
      : norm === 'derf' || norm === 'dyt'
        ? 4 * d * residualMult
        : norm === 'gated_norm'
          ? 2 * d * d
          : 2 * d * residualMult;
  const memParams = cfg.memory_aug && cfg.memory_aug !== 'none' ? 4 * d * 256 : 0;

  const embedTiedParams = vocab * d;
  const singleBlockTotal = mixerParamsLayer + ffnParamsTotalLayer + normParamsLayer + laurelExtra;
  const singleBlockActive = mixerParamsLayer + ffnParamsActiveLayer + normParamsLayer + laurelExtra;
  const paramsTotal = embedTiedParams + L * singleBlockTotal + memParams;
  const paramsActive = embedTiedParams + L * singleBlockActive + memParams;
  const paramsDenseEquiv = embedTiedParams + effectiveDepth * singleBlockActive + memParams;

  const depthFactor = effectiveDepth / L;
  const blockActiveTotal = effectiveDepth * singleBlockActive;
  const baseLinearFlops = 6 * (embedTiedParams + blockActiveTotal + memParams);

  let kernelFlops = 0;
  if (mixer === 'swa') {
    kernelFlops = effectiveDepth * 6 * H * hd * Math.min(S, 512);
  } else if (
    mixer === 'dsa' ||
    mixer === 'nsa' ||
    mixer === 'moba' ||
    mixer === 'qsa' ||
    mixer === 'seer' ||
    mixer === 'cobs' ||
    mixer === 'hysparse2'
  ) {
    kernelFlops = effectiveDepth * 6 * H * hd * Math.min(S, Math.max(64, Math.round(S * 0.25)));
  } else if (LINEAR_MIXERS.has(mixer)) {
    const chunk = Math.min(S, cfg.chunk_size ?? 16);
    kernelFlops = effectiveDepth * 6 * H * (hd * chunk + hd * hd);
  } else if (mixer === 'hybrid_3_1' || mixer === 'hybrid_kda_mla') {
    const fullLayers = Math.max(1, Math.round(L / 4));
    const linLayers = Math.max(0, L - fullLayers);
    const chunk = Math.min(S, cfg.chunk_size ?? 16);
    kernelFlops =
      depthFactor * (fullLayers * 6 * H * hd * S + linLayers * 6 * H * (hd * chunk + hd * hd));
  } else {
    kernelFlops = effectiveDepth * 6 * H * hd * S;
  }

  const flopsPerToken = baseLinearFlops + kernelFlops;

  let kvBytesPerToken = 0;
  let fixedStateBytes = 0;
  const recurrentPerLayer = H * hd * hd * 4;
  const kvLoopMult = shareGlobalKv ? 1 : depthFactor;

  if (mixer === 'mla') {
    kvBytesPerToken = L * kvLoopMult * (latentDim + 32) * 4;
  } else if (mixer === 'tpa') {
    kvBytesPerToken = L * kvLoopMult * 2 * tpaRank * (H + hd) * 4;
  } else if (mixer === 'hymba') {
    kvBytesPerToken = L * kvLoopMult * Hkv * hd * 4;
    fixedStateBytes = (effectiveDepth * recurrentPerLayer) / 2;
  } else if (mixer === 'yoco' || mixer === 'yoco_pp') {
    const half = Math.max(1, Math.floor(L / 2));
    kvBytesPerToken = 2 * Hkv * hd * 4;
    fixedStateBytes = half * (loopMode === 'yoco_u' ? repeats : depthFactor) * recurrentPerLayer;
  } else if (LINEAR_MIXERS.has(mixer)) {
    kvBytesPerToken = 0;
    fixedStateBytes = effectiveDepth * recurrentPerLayer;
  } else if (mixer === 'hybrid_kda_mla') {
    const fullLayers = Math.max(1, Math.round(L / 4));
    kvBytesPerToken = fullLayers * kvLoopMult * (latentDim + 32) * 4;
    fixedStateBytes = Math.max(0, L - fullLayers) * depthFactor * recurrentPerLayer;
  } else if (mixer === 'hybrid_3_1') {
    const fullLayers = Math.max(1, Math.round(L / 4));
    kvBytesPerToken = fullLayers * kvLoopMult * 2 * Hkv * hd * 4;
    fixedStateBytes = Math.max(0, L - fullLayers) * depthFactor * recurrentPerLayer;
  } else if (mixer === 'swa') {
    kvBytesPerToken = effectiveDepth * 2 * Hkv * hd * 4 * Math.min(1, 512 / S);
  } else {
    kvBytesPerToken = L * kvLoopMult * 2 * Hkv * hd * 4;
  }

  // Decode HBM traffic estimate (BF16 weights streamed per pass when macro loop exceeds L2)
  const decodeWeightReadBytes = blockActiveTotal * 2 + (isMoe ? d * vocab * 2 : 0);
  const decodeTotalBytes = Math.max(1, decodeWeightReadBytes + kvBytesPerToken);
  const decodeArithmeticIntensity = flopsPerToken / decodeTotalBytes;

  return {
    paramsTotal,
    paramsActive,
    paramsDenseEquiv,
    effectiveDepth,
    flopsPerToken,
    kvOrStateBytesPerToken: kvBytesPerToken,
    fixedStateBytes,
    decodeWeightReadBytes,
    decodeArithmeticIntensity,
    attnSharePct: flopsPerToken > 0 ? kernelFlops / flopsPerToken : 0,
  };
}
