import React, { useMemo, useState } from 'react';
import type {
  FixedTppCell,
  FixedTppLadderManifest,
  Lang,
  UniversalScalingReference,
  UniversalScheduleFit,
} from '../lib/types';
import { fmtCount, fmtNum } from '../lib/math';

interface UniversalScalingPanelProps {
  universalRef?: UniversalScalingReference;
  fixedTpp?: FixedTppLadderManifest;
  lang: Lang;
  onNavigateContribute: (cellId?: string) => void;
}

type ScheduleKey = 'cosine' | 'wsd_linear' | 'constant';
type HorizonRule = 'sqrt_t' | 'completep' | 'wd_only';

// Deterministic synthetic solver curves precomputed from lmhub/scaling/universal.py
// (make_synthetic_scaling_family + fit_universal_scaling_law + predict_early_stop_trajectory).
const FALLBACK_SCHEDULES: Record<ScheduleKey, UniversalScheduleFit> = {
  cosine: {
    schedule: 'cosine',
    L_star: 1.7596,
    alpha: 15.4643,
    beta: 0.08117,
    T_offset: 30.672,
    L_offset: 1.7598,
    collapse_r2: 0.999982,
    collapse_rmse: 0.001538,
    grid_x: [0.1, 0.145, 0.19, 0.235, 0.28, 0.325, 0.37, 0.415, 0.46, 0.505, 0.55, 0.595, 0.64, 0.685, 0.73, 0.775, 0.82, 0.865, 0.91, 0.955, 1.0],
    mean_phi: [2.345, 2.0252, 1.8146, 1.6624, 1.546, 1.4533, 1.3773, 1.3138, 1.2599, 1.2137, 1.174, 1.1398, 1.1103, 1.0852, 1.064, 1.0462, 1.0318, 1.0202, 1.0113, 1.0047, 1.0],
    early_stop_prefix_frac: 0.2,
    predicted_terminal_loss: 2.1605,
    early_stop_terminal_loss: 2.1578,
    scale_regime_guard: {
      min_params_threshold: 10_000_000,
      min_tpp_threshold: 10,
      extrapolation_valid: true,
      warnings: [],
    },
  },
  wsd_linear: {
    schedule: 'wsd_linear',
    L_star: 1.7517,
    alpha: 15.0129,
    beta: 0.0801,
    T_offset: 29.741,
    L_offset: 1.7519,
    collapse_r2: 0.999984,
    collapse_rmse: 0.001969,
    grid_x: [0.1, 0.145, 0.19, 0.235, 0.28, 0.325, 0.37, 0.415, 0.46, 0.505, 0.55, 0.595, 0.64, 0.685, 0.73, 0.775, 0.82, 0.865, 0.91, 0.955, 1.0],
    mean_phi: [2.9345, 2.5378, 2.2754, 2.0851, 1.939, 1.8222, 1.7261, 1.6452, 1.5759, 1.5156, 1.4626, 1.4155, 1.3732, 1.3351, 1.3004, 1.2666, 1.2211, 1.1562, 1.0982, 1.0463, 1.0],
    early_stop_prefix_frac: 0.2,
    predicted_terminal_loss: 2.1601,
    early_stop_terminal_loss: 2.1575,
    scale_regime_guard: {
      min_params_threshold: 10_000_000,
      min_tpp_threshold: 10,
      extrapolation_valid: true,
      warnings: [],
    },
  },
  constant: {
    schedule: 'constant',
    L_star: 1.7549,
    alpha: 15.1875,
    beta: 0.08052,
    T_offset: 30.151,
    L_offset: 1.7551,
    collapse_r2: 0.999983,
    collapse_rmse: 0.001714,
    grid_x: [0.1, 0.145, 0.19, 0.235, 0.28, 0.325, 0.37, 0.415, 0.46, 0.505, 0.55, 0.595, 0.64, 0.685, 0.73, 0.775, 0.82, 0.865, 0.91, 0.955, 1.0],
    mean_phi: [2.5795, 2.2294, 1.9979, 1.8301, 1.7014, 1.5985, 1.5138, 1.4425, 1.3815, 1.3284, 1.2817, 1.2401, 1.2029, 1.1693, 1.1388, 1.1108, 1.0851, 1.0615, 1.0395, 1.0191, 1.0],
    early_stop_prefix_frac: 0.2,
    predicted_terminal_loss: 2.1603,
    early_stop_terminal_loss: 2.1575,
    scale_regime_guard: {
      min_params_threshold: 10_000_000,
      min_tpp_threshold: 10,
      extrapolation_valid: false,
      warnings: [
        'Constant learning-rate schedule lacks an explicit decay phase; universal scaling collapse and terminal extrapolation are invalid under constant LR.',
      ],
    },
  },
};

const SCALE_RUNGS = [
  { label: '125M', active_params: 125_000_000, depth: 12, width: 768, n_heads: 6 },
  { label: '350M', active_params: 350_000_000, depth: 16, width: 1024, n_heads: 8 },
  { label: '1B', active_params: 1_000_000_000, depth: 24, width: 1536, n_heads: 12 },
  { label: '2.5B', active_params: 2_500_000_000, depth: 32, width: 2048, n_heads: 16 },
] as const;

const LADDER_MODELS: Array<{ family: string; preset: string; optimizer: string }> = [
  { family: 'dense', preset: 'dense_gqa', optimizer: 'muon_hybrid' },
  { family: 'moe', preset: 'moe_aux_free', optimizer: 'muon_hybrid' },
  { family: 'linear', preset: 'gdn', optimizer: 'muon_hybrid' },
  { family: 'linear', preset: 'kda', optimizer: 'muon_hybrid' },
  { family: 'linear', preset: 'mamba3', optimizer: 'muon_hybrid' },
  { family: 'hybrid', preset: 'hybrid_kda_mla_3_1', optimizer: 'muon_hybrid' },
  { family: 'looped', preset: 'loop_prc', optimizer: 'muon_hybrid' },
  { family: 'looped', preset: 'loop_prc_moe', optimizer: 'muon_hybrid' },
  { family: 'residual', preset: 'attnres_canon_abcd', optimizer: 'muonh' },
  { family: 'residual', preset: 'attnres_canon_abcd', optimizer: 'pion' },
];

function buildFallbackLadder(): FixedTppLadderManifest {
  const tracks = {
    tpp_20: { tpp_active: 20, protocol: 'fixed-tpp-20-v1', lr_schedule: 'cosine', horizon_rule: 'sqrt_t' },
    tpp_100: { tpp_active: 100, protocol: 'fixed-tpp-100-v1', lr_schedule: 'wsd_linear', horizon_rule: 'sqrt_t' },
  };
  const cells: FixedTppCell[] = [];
  for (const [trackKey, trackCfg] of Object.entries(tracks)) {
    for (const model of LADDER_MODELS) {
      const optSuffix = model.optimizer === 'muon_hybrid' ? '' : `_${model.optimizer}`;
      for (const rung of SCALE_RUNGS) {
        cells.push({
          id: `${trackKey}__${model.preset}${optSuffix}__${rung.label}`,
          track: trackKey,
          protocol: trackCfg.protocol,
          tpp_active: trackCfg.tpp_active,
          scale_label: rung.label,
          active_params_target: rung.active_params,
          tokens: rung.active_params * trackCfg.tpp_active,
          depth: rung.depth,
          width: rung.width,
          n_heads: rung.n_heads,
          head_dim: 128,
          aspect_ratio: 64,
          seq_len: 2048,
          family: model.family,
          preset: model.preset,
          optimizer: model.optimizer,
          lr_schedule: trackCfg.lr_schedule,
          horizon_rule: trackCfg.horizon_rule,
          status: 'open',
          val_loss: null,
          core_score: null,
        });
      }
    }
  }
  return {
    schema: 'lmhub-fixed-tpp-ladder-v1',
    status: 'open',
    aspect_ratio: 64,
    head_dim: 128,
    horizon_rule: 'sqrt_t',
    note: 'Fixed-TPP open extrapolation ladder covering 6 research families across 4 scale rungs; all cells remain open pending execution.',
    scale_rungs: [...SCALE_RUNGS],
    tracks,
    families: LADDER_MODELS.map((m) => m.family),
    cells,
  };
}

const FALLBACK_LADDER = buildFallbackLadder();

export const UniversalScalingPanel: React.FC<UniversalScalingPanelProps> = ({
  universalRef,
  fixedTpp,
  lang,
  onNavigateContribute,
}) => {
  const [schedule, setSchedule] = useState<ScheduleKey>('cosine');
  const [horizonRule, setHorizonRule] = useState<HorizonRule>('sqrt_t');
  const [horizonMult, setHorizonMult] = useState<1 | 2 | 4 | 8>(4);
  const [batchMult, setBatchMult] = useState<1 | 2 | 4>(1);
  const [tppTrack, setTppTrack] = useState<'tpp_20' | 'tpp_100'>('tpp_20');

  const activeFit: UniversalScheduleFit = useMemo(() => {
    const fallback = FALLBACK_SCHEDULES[schedule];
    const fromSchedules =
      universalRef?.schedules?.[schedule] ??
      (schedule === 'constant' ? universalRef?.schedules?.constant_contrast : undefined);
    const matchedFit =
      fromSchedules ??
      (universalRef?.fit && (universalRef.fit.schedule === schedule || (!universalRef.schedules && schedule === 'cosine'))
        ? universalRef.fit
        : undefined);
    if (!matchedFit) return fallback;
    const fittedPhi = matchedFit.parametric_phi?.fitted_phi;
    const derivedYs =
      matchedFit.mean_phi && matchedFit.mean_phi.length >= 2
        ? matchedFit.mean_phi
        : fittedPhi && fittedPhi.length >= 2
          ? fittedPhi
          : fallback.mean_phi!;
    const derivedXs =
      matchedFit.grid_x && matchedFit.grid_x.length === derivedYs.length
        ? matchedFit.grid_x
        : derivedYs.length === fallback.grid_x!.length
          ? fallback.grid_x!
          : derivedYs.map((_, idx) => 0.1 + (0.9 * idx) / Math.max(1, derivedYs.length - 1));
    return {
      ...fallback,
      ...matchedFit,
      grid_x: derivedXs,
      mean_phi: derivedYs,
      early_stop_terminal_loss:
        matchedFit.early_stop_20pct?.anchored_terminal_loss ??
        matchedFit.early_stop_terminal_loss ??
        fallback.early_stop_terminal_loss,
    };
  }, [universalRef, schedule]);

  // Exact scale_lr_wd_for_batch_and_horizon math matching lmhub/scaling/batch_lr.py
  const horizonCalc = useMemo(() => {
    const baseLr = 1e-3;
    const baseWd = 0.1;
    const baseBeta2 = 0.95;
    const batchRatio = batchMult;
    const batchLrScale = Math.sqrt(batchRatio);
    // Keeping tokens_target = horizonMult * tokens_base at scaled batch:
    // steps_target = (horizonMult * tokens_base) / (batchMult * batch_base) -> stepRatio = batchMult / horizonMult
    // horizonRatio = stepRatio / batchRatio = 1 / horizonMult
    const stepRatio = batchRatio / horizonMult;
    const horizonRatio = 1 / horizonMult;
    const horizonLrScale =
      horizonRule === 'wd_only'
        ? 1.0
        : horizonRule === 'sqrt_t'
          ? Math.sqrt(horizonRatio)
          : Math.pow(horizonRatio, 1 / 3);
    const lrScale = batchLrScale * horizonLrScale;
    const wdScale = stepRatio / lrScale;
    const scaledLr = baseLr * lrScale;
    const scaledWd = baseWd * wdScale;
    const scaledBeta2 = Math.pow(baseBeta2, batchRatio);
    // Cumulative exposure ratio = (scaledLr * scaledWd * targetSteps) / (baseLr * baseWd * baseSteps)
    const targetStepsRatio = horizonMult / batchRatio;
    const exposureRatio = (lrScale * wdScale * targetStepsRatio);
    return {
      baseLr,
      baseWd,
      scaledLr,
      scaledWd,
      scaledBeta2,
      lrScale,
      wdScale,
      horizonLrScale,
      exposureRatio,
      targetStepsRatio,
    };
  }, [horizonRule, horizonMult, batchMult]);

  const ladder = fixedTpp ?? FALLBACK_LADDER;
  const trackMeta = ladder.tracks?.[tppTrack];
  const trackCells = useMemo(
    () => (ladder.cells ?? []).filter((c) => c.track === tppTrack),
    [ladder.cells, tppTrack],
  );

  // Group track cells by (family, preset, optimizer) row across scale rungs
  const ladderRows = useMemo(() => {
    const map = new Map<string, { family: string; preset: string; optimizer: string; byScale: Record<string, FixedTppCell> }>();
    for (const cell of trackCells) {
      const key = `${cell.family}__${cell.preset}__${cell.optimizer}`;
      let row = map.get(key);
      if (!row) {
        row = { family: cell.family, preset: cell.preset, optimizer: cell.optimizer, byScale: {} };
        map.set(key, row);
      }
      row.byScale[cell.scale_label] = cell;
    }
    return Array.from(map.values());
  }, [trackCells]);

  // SVG Geometry for Φ(x) curve + 20% early-stop prefix
  const svgW = 540;
  const svgH = 228;
  const pad = { l: 54, r: 22, t: 20, b: 36 };
  const xs = activeFit.grid_x ?? [];
  const ys = activeFit.mean_phi ?? [];
  const minY = 0.9;
  const maxY = Math.max(3.0, ...(ys.length ? ys : [2.5])) + 0.12;
  const mapX = (x: number) => pad.l + ((x - 0.1) / 0.9) * (svgW - pad.l - pad.r);
  const mapY = (y: number) => svgH - pad.b - ((y - minY) / Math.max(1e-6, maxY - minY)) * (svgH - pad.t - pad.b);

  const curvePath = xs
    .map((x, idx) => `${idx === 0 ? 'M' : 'L'} ${mapX(x).toFixed(1)} ${mapY(ys[idx] ?? 1).toFixed(1)}`)
    .join(' ');
  const prefixPairs = xs
    .map((x, idx) => ({ x, y: ys[idx] ?? 1 }))
    .filter((pt) => pt.x <= 0.24);
  const prefixPath = prefixPairs
    .map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${mapX(pt.x).toFixed(1)} ${mapY(pt.y).toFixed(1)}`)
    .join(' ');
  const forecastCutoffX = mapX(0.235);
  const extrapolationValid = activeFit.scale_regime_guard?.extrapolation_valid ?? schedule !== 'constant';

  return (
    <div style={{ display: 'grid', gap: 18 }}>
      {/* Card A: Closed-Form Trajectory Collapse & 20% Early-Stop Forecast */}
      <div className="card">
        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginBottom: 12 }}>
          <div>
            <h2 style={{ margin: '0 0 4px', fontSize: 17, color: 'var(--ink-strong)' }}>
              {lang === 'zh'
                ? '通用缩放律轨迹坍缩 Φ(x) 与 20% 早期截断预测'
                : 'Closed-Form Trajectory Collapse Φ(x) & 20% Early-Stop Forecast'}
            </h2>
            <div className="mono" style={{ fontSize: 12, color: 'var(--muted)' }}>
              L(s, x) = L* + α·s⁻ᵝ·Φ(x) · arXiv:2611.35517 ·{' '}
              {extrapolationValid
                ? (lang === 'zh' ? '含显式衰减相（可坍缩）' : 'Explicit decay phase (collapsible)')
                : (lang === 'zh' ? '无衰减相（不满足坍缩外推条件）' : 'NO decay phase (non-collapsible)')}
            </div>
          </div>

          <div className="seg-group" role="group" aria-label={lang === 'zh' ? '学习率调度' : 'LR Schedule'}>
            {(['cosine', 'wsd_linear', 'constant'] as const).map((s) => (
              <button
                key={s}
                type="button"
                className={`seg-btn ${schedule === s ? 'active' : ''}`}
                onClick={() => setSchedule(s)}
              >
                {s}
              </button>
            ))}
          </div>
        </div>

        <div className="two-col" style={{ alignItems: 'start' }}>
          <div>
            <svg viewBox={`0 0 ${svgW} ${svgH}`} style={{ width: '100%', height: 'auto', display: 'block' }} role="img" aria-label="Universal scaling trajectory collapse">
              <rect
                x={pad.l}
                y={pad.t}
                width={Math.max(0, forecastCutoffX - pad.l)}
                height={svgH - pad.t - pad.b}
                fill="var(--blue-soft)"
                opacity={0.55}
              />
              <line x1={pad.l} y1={svgH - pad.b} x2={svgW - pad.r} y2={svgH - pad.b} stroke="var(--line)" />
              <line x1={pad.l} y1={pad.t} x2={pad.l} y2={svgH - pad.b} stroke="var(--line)" />
              <line x1={forecastCutoffX} y1={pad.t} x2={forecastCutoffX} y2={svgH - pad.b} stroke="var(--amber)" strokeDasharray="4 3" />
              <line x1={pad.l} y1={mapY(1.0)} x2={svgW - pad.r} y2={mapY(1.0)} stroke="var(--line)" strokeDasharray="3 3" />

              {curvePath && (
                <path
                  d={curvePath}
                  fill="none"
                  stroke={extrapolationValid ? 'var(--purple)' : 'var(--rose)'}
                  strokeWidth={2.2}
                  strokeDasharray={extrapolationValid ? '6 3' : '3 3'}
                />
              )}
              {prefixPath && (
                <path d={prefixPath} fill="none" stroke="var(--blue)" strokeWidth={3} />
              )}
              {prefixPairs.map((pt, idx) => (
                <circle key={idx} cx={mapX(pt.x)} cy={mapY(pt.y)} r={3.6} fill="var(--blue)" />
              ))}
              {xs.length > 0 && (
                <circle
                  cx={mapX(xs[xs.length - 1] ?? 1)}
                  cy={mapY(ys[ys.length - 1] ?? 1)}
                  r={4.2}
                  fill={extrapolationValid ? 'var(--sage)' : 'var(--rose)'}
                />
              )}

              <text x={forecastCutoffX + 5} y={pad.t + 12} fontSize={11} fill="var(--amber)" fontWeight={600}>
                {lang === 'zh' ? '20% 前缀截断' : '20% prefix cutoff'}
              </text>
              <text x={pad.l} y={svgH - 8} fontSize={11.5} fill="var(--muted)">x = 0.10</text>
              <text x={svgW / 2} y={svgH - 8} textAnchor="middle" fontSize={11.5} fill="var(--muted)">
                {lang === 'zh' ? '归一化步数坐标 x = (t + T_offset)/(T + T_offset)' : 'Normalized horizon x = (t + T_offset)/(T + T_offset)'}
              </text>
              <text x={svgW - pad.r} y={svgH - 8} textAnchor="end" fontSize={11.5} fill="var(--muted)">x = 1.00</text>
              <text x={pad.l - 6} y={mapY(1.0) + 4} textAnchor="end" fontSize={11} fill="var(--muted)">1.00</text>
              <text x={pad.l - 6} y={pad.t + 10} textAnchor="end" fontSize={11} fill="var(--muted)">{fmtNum(maxY, 1)}</text>
            </svg>

            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, marginTop: 8, fontSize: 12 }}>
              <span style={{ color: 'var(--blue)' }}>● {lang === 'zh' ? '前 20% 实测前缀' : 'Observed 20% prefix'}</span>
              <span style={{ color: extrapolationValid ? 'var(--purple)' : 'var(--rose)' }}>
                ● {extrapolationValid
                  ? (lang === 'zh' ? '闭合解 Φ(x) 外推轨迹' : 'Closed-form Φ(x) forecast')
                  : (lang === 'zh' ? 'constant 调度不具备坍缩外推性' : 'Constant LR fails collapse guard')}
              </span>
              <span style={{ color: extrapolationValid ? 'var(--sage)' : 'var(--rose)' }}>
                ● {lang === 'zh' ? '终点 Φ(1)=1.000' : 'Terminal Φ(1)=1.000'}
              </span>
            </div>
          </div>

          <div style={{ display: 'grid', gap: 10 }}>
            <div className="kv-grid">
              <div className="kv-item">
                <span>T_offset</span>
                <strong className="mono">{fmtNum(activeFit.T_offset, 2)}</strong>
              </div>
              <div className="kv-item">
                <span>L_offset</span>
                <strong className="mono">{fmtNum(activeFit.L_offset, 4)}</strong>
              </div>
              <div className="kv-item">
                <span>Collapse R²</span>
                <strong className="mono">{fmtNum(activeFit.collapse_r2, 5)}</strong>
              </div>
              <div className="kv-item">
                <span>α / β</span>
                <strong className="mono">{fmtNum(activeFit.alpha, 2)} / {fmtNum(activeFit.beta, 4)}</strong>
              </div>
              <div className="kv-item">
                <span>L*</span>
                <strong className="mono">{fmtNum(activeFit.L_star, 4)}</strong>
              </div>
              <div className="kv-item">
                <span>{lang === 'zh' ? '20% 预测终点' : '20% Forecast L(T)'}</span>
                <strong className="mono">
                  {activeFit.early_stop_terminal_loss != null ? fmtNum(activeFit.early_stop_terminal_loss, 4) : '—'}
                </strong>
              </div>
            </div>

            {!extrapolationValid && (
              <div className="scope-banner" style={{ borderColor: 'var(--rose)', background: 'var(--rose-soft)', color: 'var(--rose)' }}>
                <strong>{lang === 'zh' ? '非坍缩警告：' : 'Non-collapse warning:'}</strong>{' '}
                {activeFit.scale_regime_guard?.warnings?.[0] ??
                  (lang === 'zh'
                    ? 'Constant 学习率缺少显式退火衰减阶段，Φ(x) 轨迹坍缩与终点外推对 constant 调度不成立。'
                    : 'Constant LR lacks an explicit decay phase; trajectory collapse and terminal extrapolation are invalid under constant LR.')}
              </div>
            )}

            <div className="scope-banner">
              <strong>{lang === 'zh' ? 'T0-v2 边界声明（NO T0 cluster extrapolation）：' : 'T0-v2 Scope Guard (NO T0 cluster extrapolation):'}</strong>{' '}
              {lang === 'zh'
                ? 'T0-v2 仅运行纯 CPU 合成求解器自检（>=10M 参数与 >=10 TPP 门控）；通用缩放律绝不从 T0 微型 CPU 运行结果外推大集群分数。'
                : 'T0-v2 executes synthetic solver checks only (>=10M params & >=10 TPP guard); Universal Scaling Laws are NOT extrapolated from T0 micro-CPU runs.'}
            </div>
          </div>
        </div>
      </div>

      {/* Card B: Horizon & Batch LR/WD Scaling Calculator */}
      <div className="card">
        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginBottom: 12 }}>
          <div>
            <h2 style={{ margin: '0 0 4px', fontSize: 17, color: 'var(--ink-strong)' }}>
              {lang === 'zh'
                ? '时程与批大小 LR / WD 对称缩放计算器'
                : 'Horizon & Batch LR / WD Scaling Calculator'}
            </h2>
            <div className="mono" style={{ fontSize: 12, color: 'var(--muted)' }}>
              lmhub/scaling/batch_lr.py · {lang === 'zh' ? '保持累计衰减暴露量 η·λ·T = 1.000×' : 'Invariant cumulative decay exposure η · λ · T = 1.000×'}
            </div>
          </div>

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
            <div className="seg-group" role="group" aria-label={lang === 'zh' ? 'Horizon 规则' : 'Horizon rule'}>
              {([
                ['sqrt_t', lang === 'zh' ? 'sqrt_t (定理1)' : 'sqrt_t (Thm 1)'],
                ['completep', 'completep (T⁻¹/³)'],
                ['wd_only', 'wd_only'],
              ] as const).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  className={`seg-btn ${horizonRule === key ? 'active' : ''}`}
                  onClick={() => setHorizonRule(key)}
                >
                  {label}
                </button>
              ))}
            </div>

            <div className="seg-group" role="group" aria-label={lang === 'zh' ? '时程倍率' : 'Horizon multiplier'}>
              {([1, 2, 4, 8] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  className={`seg-btn ${horizonMult === m ? 'active' : ''}`}
                  onClick={() => setHorizonMult(m)}
                >
                  T×{m}
                </button>
              ))}
            </div>

            <div className="seg-group" role="group" aria-label={lang === 'zh' ? '批大小倍率' : 'Batch multiplier'}>
              {([1, 2, 4] as const).map((b) => (
                <button
                  key={b}
                  type="button"
                  className={`seg-btn ${batchMult === b ? 'active' : ''}`}
                  onClick={() => setBatchMult(b)}
                >
                  B×{b}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="kv-grid">
          <div className="kv-item">
            <span>{lang === 'zh' ? '缩放后学习率 η(T, B)' : 'Scaled LR η(T, B)'}</span>
            <strong className="mono">{horizonCalc.scaledLr.toExponential(3)}</strong>
          </div>
          <div className="kv-item">
            <span>{lang === 'zh' ? '缩放后权重衰减 λ(T, B)' : 'Scaled WD λ(T, B)'}</span>
            <strong className="mono">{horizonCalc.scaledWd.toFixed(4)}</strong>
          </div>
          <div className="kv-item">
            <span>{lang === 'zh' ? 'LR 倍率 / WD 倍率' : 'LR scale / WD scale'}</span>
            <strong className="mono">{horizonCalc.lrScale.toFixed(3)}× / {horizonCalc.wdScale.toFixed(3)}×</strong>
          </div>
          <div className="kv-item">
            <span>{lang === 'zh' ? '累计暴露量 η·λ·T' : 'Invariant η·λ·T'}</span>
            <strong className="mono" style={{ color: 'var(--sage)' }}>{horizonCalc.exposureRatio.toFixed(3)}×</strong>
          </div>
          <div className="kv-item">
            <span>{lang === 'zh' ? '调整后 Adam β₂' : 'Scaled Adam β₂'}</span>
            <strong className="mono">{horizonCalc.scaledBeta2.toFixed(4)}</strong>
          </div>
          <div className="kv-item">
            <span>{lang === 'zh' ? '有效步数比' : 'Step ratio'}</span>
            <strong className="mono">{horizonCalc.targetStepsRatio.toFixed(2)}×</strong>
          </div>
        </div>
      </div>

      {/* Card C: Fixed-TPP Open Extrapolation Ladder */}
      <div className="card">
        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginBottom: 12 }}>
          <div>
            <h2 style={{ margin: '0 0 4px', fontSize: 17, color: 'var(--ink-strong)' }}>
              {lang === 'zh'
                ? 'Fixed-TPP 开放外推阶梯（TPP_active = 20 / 100 · 全格子 OPEN）'
                : 'Fixed-TPP Open Extrapolation Ladder (TPP_active = 20 / 100 · All Cells OPEN)'}
            </h2>
            <div className="mono" style={{ fontSize: 12, color: 'var(--muted)' }}>
              {ladder.schema} · {trackMeta?.protocol ?? (tppTrack === 'tpp_20' ? 'fixed-tpp-20-v1' : 'fixed-tpp-100-v1')} ·{' '}
              {trackMeta?.lr_schedule ?? (tppTrack === 'tpp_20' ? 'cosine' : 'wsd_linear')} · horizon_rule={ladder.horizon_rule} ·{' '}
              {trackCells.filter((c) => c.status === 'open').length}/{trackCells.length} OPEN
            </div>
          </div>

          <div className="seg-group" role="group" aria-label={lang === 'zh' ? 'Fixed-TPP 赛道' : 'Fixed-TPP track'}>
            <button
              type="button"
              className={`seg-btn ${tppTrack === 'tpp_20' ? 'active' : ''}`}
              onClick={() => setTppTrack('tpp_20')}
            >
              TPP=20 (cosine)
            </button>
            <button
              type="button"
              className={`seg-btn ${tppTrack === 'tpp_100' ? 'active' : ''}`}
              onClick={() => setTppTrack('tpp_100')}
            >
              TPP=100 (wsd_linear)
            </button>
          </div>
        </div>

        <div className="table-wrap">
          <table className="ed-table">
            <thead>
              <tr>
                <th>{lang === 'zh' ? '研究家族' : 'Family'}</th>
                <th>{lang === 'zh' ? '预设 / 优化器' : 'Preset · Optimizer'}</th>
                {(ladder.scale_rungs ?? SCALE_RUNGS).map((rung) => (
                  <th key={rung.label}>
                    <div>{rung.label}</div>
                    <div className="mono" style={{ fontSize: 11, fontWeight: 400, color: 'var(--muted)' }}>
                      L{rung.depth}·d{rung.width} · {fmtCount(rung.active_params * (trackMeta?.tpp_active ?? (tppTrack === 'tpp_20' ? 20 : 100)))} tok
                    </div>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {ladderRows.map((row) => (
                <tr key={`${row.family}-${row.preset}-${row.optimizer}`}>
                  <td className="mono">{row.family}</td>
                  <td className="mono">
                    <strong>{row.preset}</strong>{' '}
                    <span style={{ color: 'var(--muted)', fontSize: 12 }}>· {row.optimizer}</span>
                  </td>
                  {(ladder.scale_rungs ?? SCALE_RUNGS).map((rung) => {
                    const cell = row.byScale[rung.label];
                    if (!cell) return <td key={rung.label} className="mono">—</td>;
                    return (
                      <td key={rung.label}>
                        <button
                          type="button"
                          className="btn-secondary"
                          style={{ padding: '4px 8px', fontSize: 11.5, display: 'inline-flex', alignItems: 'center', gap: 6 }}
                          onClick={() => onNavigateContribute(cell.id)}
                          title={`${cell.id} · val_loss=${cell.val_loss ?? 'OPEN'} · core_score=${cell.core_score ?? 'OPEN'}`}
                        >
                          <span className="status-badge open" style={{ padding: '1px 6px', fontSize: 10.5 }}>
                            {cell.status.toUpperCase()}
                          </span>
                          <span className="mono" style={{ color: 'var(--muted)' }}>
                            {cell.val_loss != null ? fmtNum(cell.val_loss, 3) : 'OPEN'}
                          </span>
                        </button>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="scope-banner" style={{ marginTop: 12 }}>
          <strong>{lang === 'zh' ? '零虚构外推承诺：' : 'Zero Fabricated Extrapolation:'}</strong>{' '}
          {lang === 'zh'
            ? '所有 Fixed-TPP（125M / 350M / 1B / 2.5B）单元均显式标注 OPEN（val_loss=null, core_score=null），点击任意格子即可跳转认领。'
            : 'Every Fixed-TPP (125M / 350M / 1B / 2.5B) cell remains explicitly OPEN (val_loss=null, core_score=null) with zero fabricated cluster scores; click any cell to claim it.'}
        </div>
      </div>
    </div>
  );
};
