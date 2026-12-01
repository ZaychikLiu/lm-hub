import React, { useMemo, useState } from 'react';
import type { IsoFlopRow, Lang, OptimizerRow, PresetRecord, Theme } from '../lib/types';
import { familyLabel, t } from '../lib/i18n';
import { FAMILY_ORDER, toneForFamily } from '../lib/palette';
import { COMPOSER_OPTIMIZERS } from '../lib/composerConfig';
import { fmtBytes, fmtNum, fmtPct } from '../lib/math';
import { inferRunFamily } from '../lib/tracks';

interface FamilyTradeoffChartProps {
  runs: IsoFlopRow[];
  presets: Map<string, PresetRecord>;
  optimizers: OptimizerRow[];
  lang: Lang;
  theme: Theme;
  onSelectRun?: (run: IsoFlopRow) => void;
}

type TradeoffMetric = 'val_bpb' | 'mqar_acc' | 'kv_bytes' | 'tokens_per_sec';
type OptYAxis = 'update_to_weight_rms' | 'effective_rank' | 'max_attn_logit';

function median(nums: number[]): number {
  if (!nums.length) return 0;
  const s = [...nums].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid]! : (s[mid - 1]! + s[mid]!) / 2;
}

export const FamilyTradeoffChart: React.FC<FamilyTradeoffChartProps> = ({
  runs,
  presets,
  optimizers,
  lang,
  theme,
  onSelectRun,
}) => {
  const [metric, setMetric] = useState<TradeoffMetric>('val_bpb');
  const [optY, setOptY] = useState<OptYAxis>('update_to_weight_rms');
  const [hoverFam, setHoverFam] = useState<string | null>(null);
  const [hoverOpt, setHoverOpt] = useState<string | null>(null);

  const familyStats = useMemo(() => {
    const groups = new Map<string, IsoFlopRow[]>();
    for (const r of runs) {
      const fam = inferRunFamily(r, presets);
      const arr = groups.get(fam) ?? [];
      arr.push(r);
      groups.set(fam, arr);
    }
    const order = FAMILY_ORDER.filter((f) => groups.has(f));
    const extras = Array.from(groups.keys()).filter((f) => !(FAMILY_ORDER as readonly string[]).includes(f));
    return [...order, ...extras].map((fam) => {
      const rows = groups.get(fam)!;
      const valFor = (r: IsoFlopRow) =>
        metric === 'val_bpb'
          ? r.val_bpb
          : metric === 'mqar_acc'
            ? r.mqar_acc
            : metric === 'kv_bytes'
              ? r.kv_or_state_bytes_per_token
              : r.tokens_per_sec;
      const lowerIsBetter = metric === 'val_bpb' || metric === 'kv_bytes';
      const vals = rows.map(valFor).filter(Number.isFinite);
      const bestRow = [...rows].sort((a, b) => (lowerIsBetter ? valFor(a) - valFor(b) : valFor(b) - valFor(a)))[0]!;
      return {
        family: fam,
        count: rows.length,
        bestRow,
        bestVal: valFor(bestRow),
        medVal: median(vals),
        minVal: Math.min(...vals),
        maxVal: Math.max(...vals),
      };
    });
  }, [runs, presets, metric]);

  const famDomain = useMemo<[number, number]>(() => {
    const vals = familyStats.flatMap((s) => [s.minVal, s.maxVal]).filter(Number.isFinite);
    if (!vals.length) return [0, 1];
    const lo = Math.min(...vals);
    const hi = Math.max(...vals);
    if (metric === 'mqar_acc') return [0, Math.max(0.1, hi)];
    if (metric === 'kv_bytes' || metric === 'tokens_per_sec') return [0, Math.max(1, hi * 1.08)];
    const pad = Math.max(0.02, (hi - lo) * 0.14);
    return [Math.max(0, lo - pad), hi + pad];
  }, [familyStats, metric]);

  const fw = 540;
  const fRowH = 26;
  const fh = Math.max(160, 44 + familyStats.length * fRowH);
  const fpad = { l: 124, r: 90, t: 18, b: 22 };
  const fMapX = (v: number) => {
    const [lo, hi] = famDomain;
    return fpad.l + ((v - lo) / Math.max(1e-6, hi - lo)) * (fw - fpad.l - fpad.r);
  };
  const fmtFamVal = (v: number) => {
    if (metric === 'val_bpb') return fmtNum(v, 3);
    if (metric === 'mqar_acc') return fmtPct(v, 1);
    if (metric === 'kv_bytes') return fmtBytes(v);
    return `${(v / 1000).toFixed(1)}k/s`;
  };

  // Optimizer Scatter coords
  const validOpts = useMemo(
    () => optimizers.filter((o) => Number.isFinite(o.val_bpb) && Number.isFinite(o[optY])),
    [optimizers, optY],
  );
  const ow = 540;
  const oh = 278;
  const opad = { l: 66, r: 22, t: 20, b: 38 };
  const oxVals = validOpts.map((o) => o.val_bpb);
  const oyVals = validOpts.map((o) => o[optY]);
  const oxMin = oxVals.length ? Math.min(...oxVals) - Math.max(0.01, (Math.max(...oxVals) - Math.min(...oxVals)) * 0.14) : 0;
  const oxMax = oxVals.length ? Math.max(...oxVals) + Math.max(0.01, (Math.max(...oxVals) - Math.min(...oxVals)) * 0.14) : 1;
  const oyMin = oyVals.length ? Math.min(...oyVals) - Math.max(1e-4, (Math.max(...oyVals) - Math.min(...oyVals)) * 0.14) : 0;
  const oyMax = oyVals.length ? Math.max(...oyVals) + Math.max(1e-4, (Math.max(...oyVals) - Math.min(...oyVals)) * 0.16) : 1;
  const oMapX = (v: number) => opad.l + ((v - oxMin) / Math.max(1e-6, oxMax - oxMin)) * (ow - opad.l - opad.r);
  const oMapY = (v: number) => oh - opad.b - ((v - oyMin) / Math.max(1e-6, oyMax - oyMin)) * (oh - opad.t - opad.b);

  const hoveredFamStat = hoverFam ? familyStats.find((s) => s.family === hoverFam) : null;
  const hoveredOptRow = hoverOpt ? validOpts.find((o) => o.optimizer === hoverOpt) : null;

  return (
    <div className="two-col" style={{ marginTop: 18 }}>
      {/* 10-Family Trade-off Comparison Chart */}
      <div className="card">
        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 10 }}>
          <div>
            <strong style={{ fontSize: 15, color: 'var(--ink-strong)' }}>
              {lang === 'zh' ? '十大家族权衡对比' : '10-Family Trade-off Comparison'} ({familyStats.length})
            </strong>
            <div style={{ fontSize: 12, color: 'var(--muted)' }}>
              {lang === 'zh' ? '竖线为家族区间，实心点为家族最优，空心环为中位数' : 'Whisker shows spread · solid dot = family best · ring = median'}
            </div>
          </div>
          <div className="seg-group" role="tablist" aria-label={lang === 'zh' ? '家族对比指标' : 'Family tradeoff metric'}>
            {([
              ['val_bpb', t(lang, 'valBpb')],
              ['mqar_acc', 'MQAR'],
              ['kv_bytes', 'KV/State'],
              ['tokens_per_sec', 'tok/s'],
            ] as Array<[TradeoffMetric, string]>).map(([id, label]) => (
              <button
                key={id}
                type="button"
                role="tab"
                aria-selected={metric === id}
                className={`seg-btn ${metric === id ? 'active' : ''}`}
                onClick={() => setMetric(id)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="plot-shell">
          <svg
            viewBox={`0 0 ${fw} ${fh}`}
            style={{ width: '100%', height: 'auto', display: 'block' }}
            role="img"
            aria-label={lang === 'zh' ? '10 家族性能权衡图' : '10-family tradeoff chart'}
            onMouseLeave={() => setHoverFam(null)}
          >
            {familyStats.map((st, idx) => {
              const y = fpad.t + idx * fRowH + 10;
              const tone = toneForFamily(st.family, theme);
              const x1 = fMapX(st.minVal);
              const x2 = fMapX(st.maxVal);
              const xBest = fMapX(st.bestVal);
              const xMed = fMapX(st.medVal);
              const dim = hoverFam !== null && hoverFam !== st.family;
              return (
                <g
                  key={st.family}
                  opacity={dim ? 0.3 : 1}
                  style={{ cursor: 'pointer', transition: 'opacity 140ms ease' }}
                  onMouseEnter={() => setHoverFam(st.family)}
                  onClick={() => onSelectRun?.(st.bestRow)}
                >
                  <text x={fpad.l - 8} y={y + 4} textAnchor="end" fontSize={11.5} fontWeight={600} fill={tone.ink}>
                    {familyLabel(st.family, lang)} ({st.count})
                  </text>
                  <line x1={fpad.l} y1={y} x2={fw - fpad.r} y2={y} stroke="var(--line)" strokeDasharray="2 3" opacity={0.55} />
                  <line x1={x1} y1={y} x2={x2} y2={y} stroke={tone.mid} strokeWidth={3} strokeLinecap="round" />
                  <circle cx={xMed} cy={y} r={4.2} fill="var(--surface)" stroke={tone.ink} strokeWidth={1.8} />
                  <circle cx={xBest} cy={y} r={5.4} fill={tone.ink} stroke="var(--surface)" strokeWidth={1.2} />
                  <text x={fw - 6} y={y + 4} textAnchor="end" fontSize={11} className="mono" fill="var(--ink-soft)">
                    {fmtFamVal(st.bestVal)}
                  </text>
                </g>
              );
            })}
          </svg>

          {hoveredFamStat && (
            <div className="plot-tooltip">
              <div style={{ fontWeight: 650, color: 'var(--ink-strong)' }}>
                {familyLabel(hoveredFamStat.family, lang)} ({hoveredFamStat.count})
              </div>
              <div className="plot-tooltip-row">
                <span>{lang === 'zh' ? '最优代表' : 'Best preset'}</span>
                <strong className="mono">{hoveredFamStat.bestRow.preset}</strong>
              </div>
              <div className="plot-tooltip-row">
                <span>{lang === 'zh' ? '最优 / 中位' : 'Best / Median'}</span>
                <strong className="mono">{fmtFamVal(hoveredFamStat.bestVal)} / {fmtFamVal(hoveredFamStat.medVal)}</strong>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* 28-Optimizer Geometry Scatter Chart */}
      <div className="card">
        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 10 }}>
          <div>
            <strong style={{ fontSize: 15, color: 'var(--ink-strong)' }}>
              {lang === 'zh' ? '优化器几何散点图' : 'Optimizer Geometry Scatter'} ({validOpts.length}/{COMPOSER_OPTIMIZERS.length})
            </strong>
            <div style={{ fontSize: 12, color: 'var(--muted)' }}>
              {lang === 'zh' ? '同构 Dense GQA 下验证 BPB 与几何指标关系' : 'Val BPB vs update geometry under matched Dense GQA'}
            </div>
          </div>
          <div className="seg-group" role="tablist" aria-label={lang === 'zh' ? '优化器散点 Y 轴' : 'Optimizer scatter Y axis'}>
            {([
              ['update_to_weight_rms', 'Upd/W RMS'],
              ['effective_rank', 'Eff Rank'],
              ['max_attn_logit', 'Max Logit'],
            ] as Array<[OptYAxis, string]>).map(([id, label]) => (
              <button
                key={id}
                type="button"
                role="tab"
                aria-selected={optY === id}
                className={`seg-btn ${optY === id ? 'active' : ''}`}
                onClick={() => setOptY(id)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="plot-shell">
          <svg
            viewBox={`0 0 ${ow} ${oh}`}
            style={{ width: '100%', height: 'auto', display: 'block' }}
            role="img"
            aria-label={lang === 'zh' ? '优化器几何散点图' : 'Optimizer geometry scatter chart'}
            onMouseLeave={() => setHoverOpt(null)}
          >
            <line x1={opad.l} y1={oh - opad.b} x2={ow - opad.r} y2={oh - opad.b} stroke="var(--line-strong)" />
            <line x1={opad.l} y1={opad.t} x2={opad.l} y2={oh - opad.b} stroke="var(--line-strong)" />
            {[0.25, 0.5, 0.75].map((f) => {
              const gx = opad.l + f * (ow - opad.l - opad.r);
              const gy = opad.t + f * (oh - opad.t - opad.b);
              return (
                <g key={f} stroke="var(--line)" strokeDasharray="3 4" opacity={0.7}>
                  <line x1={gx} y1={opad.t} x2={gx} y2={oh - opad.b} />
                  <line x1={opad.l} y1={gy} x2={ow - opad.r} y2={gy} />
                </g>
              );
            })}
            <text x={ow / 2} y={oh - 8} textAnchor="middle" fontSize={11} fill="var(--muted)">
              {t(lang, 'constellationX')}
            </text>
            <text x={opad.l} y={oh - opad.b + 14} fontSize={10.5} fill="var(--muted)" className="mono">{fmtNum(oxMin, 2)}</text>
            <text x={ow - opad.r} y={oh - opad.b + 14} textAnchor="end" fontSize={10.5} fill="var(--muted)" className="mono">{fmtNum(oxMax, 2)}</text>
            <text x={opad.l - 6} y={opad.t + 6} textAnchor="end" fontSize={10.5} fill="var(--muted)" className="mono">
              {optY === 'update_to_weight_rms' ? fmtNum(oyMax, 4) : fmtNum(oyMax, 1)}
            </text>
            <text x={opad.l - 6} y={oh - opad.b} textAnchor="end" fontSize={10.5} fill="var(--muted)" className="mono">
              {optY === 'update_to_weight_rms' ? fmtNum(oyMin, 4) : fmtNum(oyMin, 1)}
            </text>

            {validOpts.map((op) => {
              const cx = oMapX(op.val_bpb);
              const cy = oMapY(op[optY]);
              const isMuon = op.optimizer.includes('muon') || op.optimizer.includes('anvil') || op.optimizer.includes('scion') || op.optimizer.includes('echelon') || op.optimizer.includes('psgd') || op.optimizer.includes('shampoo') || op.optimizer.includes('polar');
              const fill = isMuon ? 'var(--purple)' : 'var(--blue)';
              const isHov = hoverOpt === op.optimizer;
              const dim = hoverOpt !== null && !isHov;
              return (
                <g
                  key={op.optimizer}
                  opacity={dim ? 0.28 : 1}
                  style={{ cursor: 'pointer' }}
                  tabIndex={0}
                  onFocus={() => setHoverOpt(op.optimizer)}
                  onBlur={() => setHoverOpt(null)}
                  onMouseEnter={() => setHoverOpt(op.optimizer)}
                >
                  <circle
                    cx={cx}
                    cy={cy}
                    r={isHov ? 7 : 5}
                    fill={fill}
                    stroke="var(--surface)"
                    strokeWidth={1.5}
                  />
                  {(isHov || validOpts.length <= 12) && (
                    <text x={cx} y={cy - 9} textAnchor="middle" fontSize={10.5} fontWeight={650} fill="var(--ink-strong)" className="mono">
                      {op.optimizer}
                    </text>
                  )}
                </g>
              );
            })}
          </svg>

          {hoveredOptRow && (
            <div className="plot-tooltip">
              <div className="mono" style={{ fontWeight: 650, color: 'var(--ink-strong)' }}>{hoveredOptRow.optimizer}</div>
              <div className="plot-tooltip-row"><span>{t(lang, 'valBpb')}</span><strong className="mono">{fmtNum(hoveredOptRow.val_bpb, 3)}</strong></div>
              <div className="plot-tooltip-row"><span>{t(lang, 'mqarAcc')}</span><strong className="mono">{fmtPct(hoveredOptRow.mqar_acc, 1)}</strong></div>
              <div className="plot-tooltip-row"><span>{lang === 'zh' ? '更新/权重 RMS' : 'Upd/W RMS'}</span><strong className="mono">{fmtNum(hoveredOptRow.update_to_weight_rms, 4)}</strong></div>
              <div className="plot-tooltip-row"><span>{lang === 'zh' ? '有效秩' : 'Eff Rank'}</span><strong className="mono">{fmtNum(hoveredOptRow.effective_rank, 1)}</strong></div>
            </div>
          )}
        </div>
        <div className="constellation-legend" style={{ marginTop: 4 }}>
          <span className="legend-dot"><i style={{ background: 'var(--purple)' }} /> {lang === 'zh' ? '矩阵正交 / 二阶预处理类' : 'Matrix-Orthogonal / Preconditioned'}</span>
          <span className="legend-dot"><i style={{ background: 'var(--blue)' }} /> {lang === 'zh' ? '自适应一阶类' : 'Adaptive First-Order'}</span>
        </div>
      </div>
    </div>
  );
};
