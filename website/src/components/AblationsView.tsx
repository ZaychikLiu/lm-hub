import { useElementWidth } from '../lib/useElementWidth';
import React, { useEffect, useMemo, useState } from 'react';
import type {
  AblationSuite,
  ConjectureLab,
  Lang,
  VerticalTracks,
} from '../lib/types';
import { configLabel, t } from '../lib/i18n';
import { fmtBytes, fmtCount, fmtNum, fmtPct, fmtSigned } from '../lib/math';
import {
  evalModeBadgeTone,
  extractCi95,
  extractNoiseFloor,
  extractProbeScore,
  resolveEvalMode,
} from '../lib/tracks';

function SourceProvenance({ source, lang }: { source: string; lang: Lang }) {
  return <div><strong>{t(lang, 'provenanceWord')}:</strong> {source.split(/(https?:\/\/[^\s;]+)/g).map((part, index) =>
    /^https?:\/\//.test(part)
      ? <a key={index} href={part} target="_blank" rel="noreferrer">{part}</a>
      : <React.Fragment key={index}>{part}</React.Fragment>,
  )}</div>;
}

interface AblationsViewProps {
  suitesInput: Record<string, AblationSuite> | AblationSuite[];
  labsInput: Record<string, ConjectureLab> | ConjectureLab[];
  verticalTracks: VerticalTracks;
  lang: Lang;
  initialSuiteId?: string | null;
  initialLabId?: string | null;
}

const LABS_PER_PAGE = 8;

function formatScalar(v: unknown): string {
  if (typeof v === 'number') {
    if (!Number.isFinite(v)) return '—';
    if (Number.isInteger(v)) return v.toLocaleString('en-US');
    return Math.abs(v) < 1e-3 && v !== 0 ? v.toExponential(2) : v.toFixed(4);
  }
  if (typeof v === 'boolean') return v ? 'true' : 'false';
  if (v === null || v === undefined) return '—';
  return String(v);
}

const Sparkline: React.FC<{ values: number[]; stroke?: string; lang: Lang }> = ({
  values,
  lang,
  stroke = 'var(--blue)',
}) => {
  const finite = values.filter(Number.isFinite);
  if (finite.length < 2) {
    return <span className="mono">{finite.map((x) => formatScalar(x)).join(', ') || '—'}</span>;
  }
  const w = 136;
  const h = 34;
  const lo = Math.min(...finite);
  const hi = Math.max(...finite);
  const span = Math.max(1e-9, hi - lo);
  const pts = finite
    .map((v, i) => {
      const x = 4 + (i / (finite.length - 1)) * (w - 8);
      const y = h - 5 - ((v - lo) / span) * (h - 10);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
      <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} aria-hidden="true" style={{ flexShrink: 0 }}>
        <polyline fill="none" stroke={stroke} strokeWidth={1.8} points={pts} />
      </svg>
      <span className="mono nowrap-num" style={{ fontSize: 11.5, color: 'var(--ink-soft)' }}>
        {formatScalar(finite[0])} → {formatScalar(finite[finite.length - 1])} ({finite.length} {lang === 'zh' ? '点' : 'pts'})
      </span>
    </div>
  );
};

/** Recursive formatter: guarantees ZERO literal "[object Object]" and ZERO float-CSV walls. */
const MetricValueNode: React.FC<{ value: unknown; depth?: number; lang: Lang }> = ({ value, depth = 0, lang }) => {
  if (value === null || value === undefined || typeof value === 'number' || typeof value === 'boolean' || typeof value === 'string') {
    return <span className="mono">{formatScalar(value)}</span>;
  }

  if (Array.isArray(value)) {
    if (value.every((x) => typeof x === 'number')) {
      const nums = value as number[];
      if (nums.length >= 4) return <Sparkline values={nums} lang={lang} />;
      return <span className="mono">[{nums.map((n) => formatScalar(n)).join(', ')}]</span>;
    }
    if (value.every((x) => Array.isArray(x) && (x as unknown[]).every((y) => typeof y === 'number'))) {
      const flat = (value as number[][]).flat();
      return (
        <span className="mono">
          {value.length}×{(value[0] as number[])?.length ?? 0} {lang === 'zh' ? '矩阵' : 'matrix'} ({formatScalar(Math.min(...flat))}..{formatScalar(Math.max(...flat))})
        </span>
      );
    }
    if (value.every((x) => typeof x === 'string' || typeof x === 'number')) {
      return <span className="mono">{value.map((x) => String(x)).join(' · ')}</span>;
    }
    if (value.length > 0 && value.every((x) => x && typeof x === 'object' && !Array.isArray(x))) {
      const rows = value as Array<Record<string, unknown>>;
      const cols = Object.keys(rows[0] ?? {}).slice(0, 4);
      return (
        <div className="lab-subpills">
          {rows.slice(0, 4).map((r, i) => (
            <span key={i} className="lab-subpill mono">
              {cols.map((c) => `${c}=${formatScalar(r[c])}`).join(' ')}
            </span>
          ))}
          {rows.length > 4 && <span className="lab-subpill">+{rows.length - 4} {lang === 'zh' ? '项' : 'more'}</span>}
        </div>
      );
    }
    return <span className="mono">{value.length} {lang === 'zh' ? '项' : 'items'}</span>;
  }

  if (typeof value === 'object') {
    const entries = Object.entries(value as Record<string, unknown>);
    if (!entries.length) return <span className="mono">{'{}'}</span>;
    if (depth >= 2) {
      return (
        <div className="lab-subpills">
          {entries.map(([k, v]) => (
            <span key={k} className="lab-subpill mono">
              {k}: <MetricValueNode lang={lang} value={v} depth={depth + 1} />
            </span>
          ))}
        </div>
      );
    }
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
        {entries.map(([k, v]) => (
          <div key={k} style={{ fontSize: 12, display: 'flex', flexWrap: 'wrap', gap: '4px 8px', alignItems: 'baseline' }}>
            <span className="mono" style={{ color: 'var(--muted)' }}>{k}:</span>
            <MetricValueNode lang={lang} value={v} depth={depth + 1} />
          </div>
        ))}
      </div>
    );
  }

  return <span className="mono">{String(value)}</span>;
};

export const AblationsView: React.FC<AblationsViewProps> = ({
  suitesInput,
  labsInput,
  verticalTracks,
  lang,
  initialSuiteId,
  initialLabId,
}) => {
  const suites = useMemo(
    () => (Array.isArray(suitesInput) ? suitesInput : Object.values(suitesInput)),
    [suitesInput],
  );
  const labs = useMemo(
    () => (Array.isArray(labsInput) ? labsInput : Object.values(labsInput)),
    [labsInput],
  );

  const [selectedSuiteId, setSelectedSuiteId] = useState<string>(initialSuiteId ?? suites[0]?.suite ?? '');
  const [labCategory, setLabCategory] = useState<string>('all');
  const [labSearch, setLabSearch] = useState(initialLabId ?? '');
  const [labPage, setLabPage] = useState(0);
  const [armSort, setArmSort] = useState<'default' | 'val_bpb' | 'mqar_acc' | 'induction_acc' | 'state_track_acc'>('default');
  const [hoverArm, setHoverArm] = useState<string | null>(null);

  useEffect(() => { if (initialSuiteId) setSelectedSuiteId(initialSuiteId); }, [initialSuiteId]);
  useEffect(() => {
    if (!initialLabId) return;
    setLabSearch(initialLabId); setLabCategory('all'); setLabPage(0);
  }, [initialLabId]);

  const [barWrapRef, barWidth] = useElementWidth<HTMLDivElement>(740);

  const activeSuite = suites.find((s) => s.suite === selectedSuiteId) ?? suites[0];

  const categories = useMemo(
    () => ['all', ...Array.from(new Set(labs.map((l) => l.category)))],
    [labs],
  );

  const filteredLabs = useMemo(() => {
    const q = labSearch.trim().toLowerCase();
    return labs.filter((l) => {
      if (labCategory !== 'all' && l.category !== labCategory) return false;
      if (!q) return true;
      return (
        l.id.toLowerCase().includes(q) ||
        l.title.toLowerCase().includes(q) ||
        l.hypothesis.toLowerCase().includes(q) ||
        l.verdict.toLowerCase().includes(q)
      );
    });
  }, [labs, labCategory, labSearch]);

  const labPageCount = Math.max(1, Math.ceil(filteredLabs.length / LABS_PER_PAGE));
  const safeLabPage = Math.min(labPage, labPageCount - 1);
  const visibleLabs = filteredLabs.slice(safeLabPage * LABS_PER_PAGE, (safeLabPage + 1) * LABS_PER_PAGE);

  const rawArms = activeSuite?.results ?? [];
  const arms = useMemo(() => {
    if (armSort === 'default') return rawArms;
    return [...rawArms].sort((a, b) => {
      if (armSort === 'val_bpb') return a.val_bpb - b.val_bpb;
      if (armSort === 'mqar_acc') return b.mqar_acc - a.mqar_acc;
      if (armSort === 'induction_acc') {
        const va = extractProbeScore(a.copy_induction, a.induction_acc) ?? -1;
        const vb = extractProbeScore(b.copy_induction, b.induction_acc) ?? -1;
        return vb - va;
      }
      const sa = extractProbeScore(a.state_tracking, a.state_track_acc) ?? -1;
      const sb = extractProbeScore(b.state_tracking, b.state_track_acc) ?? -1;
      return sb - sa;
    });
  }, [rawArms, armSort]);

  const armBounds = arms.flatMap((a) => {
    const ci = extractCi95(a, 'delta_val_bpb');
    const nf = extractNoiseFloor(a).floor;
    return [a.delta_val_bpb ?? 0, ...(ci ? [ci.low, ci.high] : []), ...(nf !== null ? [-nf, nf] : [])];
  });
  const suiteNf = activeSuite ? extractNoiseFloor(activeSuite).floor : null;
  if (suiteNf !== null) armBounds.push(-suiteNf, suiteNf);
  const minDelta = Math.min(0, ...armBounds);
  const maxDelta = Math.max(0, ...armBounds);
  const maxSpan = Math.max(0.005, maxDelta - minDelta);

  const svgW = Math.max(320, barWidth);
  const narrow = svgW < 540;
  const rowH = 32;
  const svgH = Math.max(120, 44 + arms.length * rowH);
  const padL = narrow ? 118 : 176;
  const padR = narrow ? 62 : 84;
  const plotW = Math.max(60, svgW - padL - padR);
  const zeroX = padL + (Math.abs(minDelta) / maxSpan) * plotW;
  const mapDeltaX = (v: number) => zeroX + (v / maxSpan) * plotW;
  const suiteNoiseBand = suiteNf ?? arms.map((a) => extractNoiseFloor(a).floor).find((v): v is number => v !== null && v > 0) ?? null;
  const suiteEvalMode = activeSuite ? resolveEvalMode(activeSuite) : null;

  const contrasts = useMemo<Array<Record<string, unknown>>>(() => {
    const raw = activeSuite?.single_factor_contrasts;
    if (!raw) return [];
    if (Array.isArray(raw)) return raw;
    return Object.entries(raw).map(([key, value]) => ({
      factor: key,
      ...(typeof value === 'object' && value !== null ? (value as Record<string, unknown>) : { value }),
    }));
  }, [activeSuite]);

  const hoveredArmObj = hoverArm ? arms.find((a) => a.arm === hoverArm) : null;

  // Render DLM multi-epoch curves cleanly if shaped as Record<string, DlmCurveSeries>
  const dlmChartData = useMemo(() => {
    const raw = verticalTracks.dlm_multiepoch?.curves;
    if (!raw || Array.isArray(raw)) return [];
    return Object.entries(raw).map(([name, obj], idx) => {
      const series = Array.isArray(obj?.val_loss)
        ? obj.val_loss
        : Array.isArray(obj?.train_loss)
          ? obj.train_loss
          : [];
      const colors = ['var(--ink-soft)', 'var(--blue)', 'var(--purple)', 'var(--sage)'];
      return { name, values: series, color: colors[idx % colors.length] };
    });
  }, [verticalTracks.dlm_multiepoch]);

  return (
    <section className="section-block">
      <div className="section-head">
        <div>
          <div className="section-eyebrow">{t(lang, 'ablEyebrow')}</div>
          <h1>
            {t(lang, 'ablTitlePrefix')}
            <em>{t(lang, 'ablTitleEm')}</em>
          </h1>
          <p className="section-desc">{t(lang, 'ablDesc')}</p>
        </div>
      </div>

      {/* 1. Ablation Suites */}
      <div style={{ marginBottom: 24 }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginBottom: 10 }}>
          <h2 style={{ margin: 0, fontSize: 17, fontWeight: 650, color: 'var(--ink-strong)' }}>
            {t(lang, 'suitesHeading')} ({suites.length})
          </h2>
          <div className="seg-group" role="group" aria-label={lang === 'zh' ? '消融组排序' : 'Sort ablation arms'}>
            <button type="button" className={`seg-btn ${armSort === 'default' ? 'active' : ''}`} onClick={() => setArmSort('default')}>
              {lang === 'zh' ? '默认顺序' : 'Order'}
            </button>
            <button type="button" className={`seg-btn ${armSort === 'val_bpb' ? 'active' : ''}`} onClick={() => setArmSort('val_bpb')}>
              {t(lang, 'valBpb')}
            </button>
            <button type="button" className={`seg-btn ${armSort === 'mqar_acc' ? 'active' : ''}`} onClick={() => setArmSort('mqar_acc')}>
              {t(lang, 'mqarAcc')}
            </button>
            <button type="button" className={`seg-btn ${armSort === 'induction_acc' ? 'active' : ''}`} onClick={() => setArmSort('induction_acc')}>
              {t(lang, 'inductionAcc')}
            </button>
            <button type="button" className={`seg-btn ${armSort === 'state_track_acc' ? 'active' : ''}`} onClick={() => setArmSort('state_track_acc')}>
              {t(lang, 'stateTrackWord')}
            </button>
          </div>
        </div>

        <div className="chip-list" role="tablist" aria-label={lang === 'zh' ? '消融套件' : 'Ablation suites'}>
          {suites.map((s) => (
            <button
              key={s.suite}
              type="button"
              role="tab"
              aria-selected={activeSuite?.suite === s.suite}
              className={`suite-chip ${activeSuite?.suite === s.suite ? 'active' : ''}`}
              onClick={() => setSelectedSuiteId(s.suite)}
            >
              {s.title}
            </button>
          ))}
        </div>

        {activeSuite && (
          <div className="card" ref={barWrapRef}>
            <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', gap: 12, marginBottom: 14 }}>
              <div>
                <h3 style={{ margin: '0 0 4px', fontSize: 17, color: 'var(--ink-strong)' }}>
                  {activeSuite.title}
                </h3>
                <div style={{ fontSize: 13.5, color: 'var(--ink-soft)' }}>{activeSuite.description}</div>
              </div>
              <div style={{ fontSize: 12.5, color: 'var(--muted)' }}>
                {suiteEvalMode && (
                  <div style={{ marginBottom: 4, display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                    <span>{t(lang, 'evalModeWord')}:</span>
                    <span className={`status-badge ${evalModeBadgeTone(suiteEvalMode)} mono`}>
                      {suiteEvalMode}
                    </span>
                    <span style={{ fontSize: 11.5 }}>{configLabel(suiteEvalMode, lang)}</span>
                  </div>
                )}
                <div>
                  {t(lang, 'anchorWord')}: <strong className="mono">{activeSuite.anchor_arm}</strong>
                </div>
                <SourceProvenance source={activeSuite.source_provenance} lang={lang} />
                {Boolean(activeSuite.comparison_basis) && (
                  <div className="mono" style={{ fontSize: 11.5 }}>
                    {String(activeSuite.comparison_basis)}
                  </div>
                )}
              </div>
            </div>

            <div className="plot-shell">
              <svg
                viewBox={`0 0 ${svgW} ${svgH}`}
                style={{ width: '100%', height: 'auto', display: 'block', marginBottom: 14 }}
                onMouseLeave={() => setHoverArm(null)}
              >
                {suiteNoiseBand !== null && suiteNoiseBand > 0 && (
                  <g aria-hidden="true">
                    <rect
                      x={Math.max(padL, mapDeltaX(-suiteNoiseBand))}
                      y={18}
                      width={Math.max(2, Math.min(svgW - padR, mapDeltaX(suiteNoiseBand)) - Math.max(padL, mapDeltaX(-suiteNoiseBand)))}
                      height={svgH - 30}
                      fill="var(--amber)"
                      opacity={0.12}
                    />
                    <line
                      x1={Math.max(padL, mapDeltaX(-suiteNoiseBand))}
                      y1={18}
                      x2={Math.max(padL, mapDeltaX(-suiteNoiseBand))}
                      y2={svgH - 12}
                      stroke="var(--amber)"
                      strokeDasharray="3 3"
                    />
                    <line
                      x1={Math.min(svgW - padR, mapDeltaX(suiteNoiseBand))}
                      y1={18}
                      x2={Math.min(svgW - padR, mapDeltaX(suiteNoiseBand))}
                      y2={svgH - 12}
                      stroke="var(--amber)"
                      strokeDasharray="3 3"
                    />
                  </g>
                )}
                <line x1={zeroX} y1={18} x2={zeroX} y2={svgH - 12} stroke="var(--line-strong)" />
                {zeroX > padL + 70 && (
                  <text x={zeroX - 6} y={13} textAnchor="end" fontSize={11.5} fill="var(--sage)">
                    {t(lang, 'betterBpb')}
                  </text>
                )}
                {zeroX < svgW - padR - 70 && (
                  <text x={zeroX + 6} y={13} textAnchor="start" fontSize={11.5} fill="var(--rose)">
                    {t(lang, 'worseBpb')}
                  </text>
                )}

                {arms.map((arm, idx) => {
                  const y = 26 + idx * rowH;
                  const d = arm.delta_val_bpb ?? 0;
                  const barW = Math.abs(d / maxSpan) * plotW;
                  const bx = d < 0 ? zeroX - barW : zeroX;
                  const isAnchor = arm.arm === activeSuite.anchor_arm;
                  const barColor = isAnchor ? 'var(--muted)' : d <= 0 ? 'var(--sage)' : 'var(--rose)';
                  const ci = extractCi95(arm, 'delta_val_bpb');
                  const ciX1 = ci ? Math.max(padL, mapDeltaX(ci.low)) : null;
                  const ciX2 = ci ? Math.min(svgW - padR, mapDeltaX(ci.high)) : null;
                  return (
                    <g key={arm.arm} onMouseEnter={() => setHoverArm(arm.arm)} style={{ cursor: 'pointer' }}>
                      <text
                        x={padL - 8}
                        y={y + 14}
                        textAnchor="end"
                        fontSize={narrow ? 10.5 : 12}
                        fontWeight={isAnchor ? 700 : 500}
                        fill="var(--ink-strong)"
                      >
                        {arm.arm.length > (narrow ? 16 : 24) ? `${arm.arm.slice(0, narrow ? 14 : 22)}…` : arm.arm}
                      </text>
                      <rect
                        x={bx}
                        y={y + 3}
                        width={Math.max(2, barW)}
                        height={14}
                        rx={4}
                        fill={barColor}
                        opacity={hoverArm && hoverArm !== arm.arm ? 0.45 : 0.88}
                      />
                      {ciX1 !== null && ciX2 !== null && (
                        <g aria-label="95% CI">
                          <line x1={ciX1} y1={y + 10} x2={ciX2} y2={y + 10} stroke="var(--ink-strong)" strokeWidth={1.6} />
                          <line x1={ciX1} y1={y + 6} x2={ciX1} y2={y + 14} stroke="var(--ink-strong)" strokeWidth={1.6} />
                          <line x1={ciX2} y1={y + 6} x2={ciX2} y2={y + 14} stroke="var(--ink-strong)" strokeWidth={1.6} />
                        </g>
                      )}
                      <text
                        x={svgW - 6}
                        y={y + 14}
                        textAnchor="end"
                        fontSize={narrow ? 10.5 : 12}
                        className="mono"
                        fill="var(--ink-soft)"
                      >
                        {fmtSigned(d, 4)}
                      </text>
                    </g>
                  );
                })}
              </svg>

              {hoveredArmObj && (() => {
                const hoverCi = extractCi95(hoveredArmObj, 'delta_val_bpb');
                const hoverNf = extractNoiseFloor(hoveredArmObj);
                const hoverInd = extractProbeScore(hoveredArmObj.copy_induction, hoveredArmObj.induction_acc);
                const hoverState = extractProbeScore(hoveredArmObj.state_tracking, hoveredArmObj.state_track_acc);
                return (
                  <div className="plot-tooltip">
                    <div className="mono" style={{ fontWeight: 650, color: 'var(--ink-strong)' }}>{hoveredArmObj.arm}</div>
                    <div className="plot-tooltip-row">
                      <span>{t(lang, 'valBpb')}</span>
                      <strong className="mono">
                        {fmtNum(hoveredArmObj.val_bpb, 4)} ({fmtSigned(hoveredArmObj.delta_val_bpb, 4)})
                      </strong>
                    </div>
                    {hoverCi && (
                      <div className="plot-tooltip-row">
                        <span>95% CI</span>
                        <strong className="mono">[{fmtSigned(hoverCi.low, 4)}, {fmtSigned(hoverCi.high, 4)}]</strong>
                      </div>
                    )}
                    <div className="plot-tooltip-row">
                      <span>{t(lang, 'mqarAcc')}</span>
                      <strong className="mono">{fmtPct(hoveredArmObj.mqar_acc, 1)}</strong>
                    </div>
                    {hoverInd !== undefined && (
                      <div className="plot-tooltip-row">
                        <span>{t(lang, 'inductionAcc')}</span>
                        <strong className="mono">{fmtPct(hoverInd, 1)}</strong>
                      </div>
                    )}
                    {hoverState !== undefined && (
                      <div className="plot-tooltip-row">
                        <span>{t(lang, 'stateTrackWord')}</span>
                        <strong className="mono">{fmtPct(hoverState, 1)}</strong>
                      </div>
                    )}
                    {hoverNf.above !== null && (
                      <div className="plot-tooltip-row">
                        <span>{lang === 'zh' ? '噪声检验' : 'Noise Floor'}</span>
                        <strong>{hoverNf.above ? t(lang, 'aboveNoiseLabel') : t(lang, 'withinNoiseLabel')}</strong>
                      </div>
                    )}
                  </div>
                );
              })()}
            </div>

            {contrasts.length > 0 && (
              <div
                className="card"
                style={{ padding: 14, marginBottom: 14, background: 'var(--surface-tint)' }}
              >
                <div style={{ fontSize: 13, fontWeight: 650, color: 'var(--ink-strong)', marginBottom: 8 }}>
                  {t(lang, 'contrastsHeading')} ({contrasts.length})
                </div>
                <div className="three-col">
                  {contrasts.map((c, idx) => (
                    <div key={idx} className="kv-item">
                      <span>{String(c.factor ?? `${lang === 'zh' ? '因子' : 'Factor'} ${idx + 1}`)}</span>
                      <div style={{ fontSize: 12, color: 'var(--muted)', marginBottom: 3 }}>
                        {String(c.arm ?? '')} {lang === 'zh' ? '对比' : 'vs'} {String(c.reference_arm ?? '')}
                      </div>
                      <strong className="mono" style={{ fontSize: 13 }}>
                        {typeof c.delta_val_bpb === 'number'
                          ? `ΔBPB ${fmtSigned(c.delta_val_bpb, 4)}`
                          : String(c.value ?? '')}
                      </strong>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="table-wrap">
              <table className="ed-table">
                <thead>
                  <tr>
                    <th>{t(lang, 'armWord')}</th>
                    <th className="num">{t(lang, 'valBpb')}</th>
                    <th className="num">{t(lang, 'deltaBpb')} (95% CI)</th>
                    <th className="num">{t(lang, 'mqarAcc')}</th>
                    <th className="num hide-mobile">{t(lang, 'inductionAcc')}</th>
                    <th className="num hide-mobile">{t(lang, 'stateTrackWord')}</th>
                    <th className="num hide-mobile">{t(lang, 'paramsActive')}</th>
                    <th className="num hide-mobile">{t(lang, 'kvPerTok')}</th>
                    <th>{t(lang, 'statusWord')}</th>
                  </tr>
                </thead>
                <tbody>
                  {arms.map((arm) => {
                    const ci = extractCi95(arm, 'delta_val_bpb');
                    const nf = extractNoiseFloor(arm);
                    const indVal = extractProbeScore(arm.copy_induction, arm.induction_acc);
                    const stateVal = extractProbeScore(arm.state_tracking, arm.state_track_acc);
                    const armEval = resolveEvalMode(arm, suiteEvalMode ?? undefined);
                    return (
                      <tr key={arm.arm}>
                        <td style={{ fontWeight: arm.arm === activeSuite.anchor_arm ? 700 : 500 }}>
                          {arm.arm}
                        </td>
                        <td className="num mono">{fmtNum(arm.val_bpb, 4)}</td>
                        <td className={`num mono ${arm.delta_val_bpb <= 0 ? 'delta-good' : 'delta-bad'}`}>
                          <div>{fmtSigned(arm.delta_val_bpb, 4)}</div>
                          {ci && (
                            <div style={{ fontSize: 10.5, color: 'var(--muted)' }}>
                              [{fmtSigned(ci.low, 4)}, {fmtSigned(ci.high, 4)}]
                            </div>
                          )}
                        </td>
                        <td className="num mono">{fmtPct(arm.mqar_acc, 1)}</td>
                        <td className="num mono hide-mobile">{indVal !== undefined ? fmtPct(indVal, 1) : '—'}</td>
                        <td className="num mono hide-mobile">{stateVal !== undefined ? fmtPct(stateVal, 1) : '—'}</td>
                        <td className="num hide-mobile">{fmtCount(arm.params_active)}</td>
                        <td className="num hide-mobile">{fmtBytes(arm.kv_or_state_bytes_per_token)}</td>
                        <td>
                          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                            <span className={`status-badge ${arm.admitted ? 'ok' : 'warn'}`}>
                              {arm.comparison_status ?? (arm.admitted ? t(lang, 'admittedLabel') : t(lang, 'checkLabel'))}
                            </span>
                            {nf.above !== null && (
                              <span
                                className={`status-badge ${nf.above ? 'ok' : 'warn'}`}
                                title={nf.floor !== null ? `${lang === 'zh' ? '噪声基底' : 'noise_floor'}=${fmtNum(nf.floor, 4)}` : undefined}
                              >
                                {nf.above ? t(lang, 'aboveNoiseLabel') : t(lang, 'withinNoiseLabel')}
                              </span>
                            )}
                            {armEval && armEval !== suiteEvalMode && (
                              <span className={`status-badge ${evalModeBadgeTone(armEval)} mono`}>
                                {armEval}
                              </span>
                            )}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      {/* 2. Verification Labs (36 Labs, Recursive Object/Sparkline Renderers + Pagination) */}
      <div style={{ marginBottom: 24 }}>
        <div className="section-head" style={{ marginBottom: 12 }}>
          <div>
            <h2 style={{ margin: 0, fontSize: 17, fontWeight: 650, color: 'var(--ink-strong)' }}>
              {t(lang, 'labsHeading')} ({labs.length})
            </h2>
          </div>
          <input
            type="search"
            className="search-input"
            placeholder={lang === 'zh' ? `筛选 ${labs.length} 个验证实验室（如 rope, fp4, muon）...` : `Filter ${labs.length} labs (e.g. rope, fp4, muon)...`}
            value={labSearch}
            onChange={(e) => {
              setLabSearch(e.target.value);
              setLabPage(0);
            }}
          />
        </div>

        <div className="chip-list" role="tablist" aria-label={lang === 'zh' ? '验证实验类别' : 'Verification lab categories'}>
          {categories.map((cat) => (
            <button
              key={cat}
              type="button"
              role="tab"
              aria-selected={labCategory === cat}
              className={`suite-chip ${labCategory === cat ? 'active' : ''}`}
              onClick={() => {
                setLabCategory(cat);
                setLabPage(0);
              }}
            >
              {cat === 'all' ? t(lang, 'categoryAll') : configLabel(cat, lang)}
            </button>
          ))}
        </div>

        {visibleLabs.length === 0 ? (
          <div className="empty-state">
            <p>{t(lang, 'noResults')}</p>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => {
                setLabCategory('all');
                setLabSearch('');
                setLabPage(0);
              }}
            >
              {t(lang, 'resetFilter')}
            </button>
          </div>
        ) : (
          <>
            <div className="two-col">
              {visibleLabs.map((lab) => {
                const verdictStr = String(lab.verdict);
                const verdictLower = verdictStr.toLowerCase();
                const isOk =
                  verdictLower.includes('confirm') ||
                  verdictLower.includes('support') ||
                  verdictLower.includes('pass') ||
                  verdictLower.includes('verified') ||
                  verdictLower.includes('demonstrated');
                const metricEntries = Object.entries(lab.metrics ?? {});
                return (
                  <article key={lab.id} id={`lab-${lab.id}`} className="card">
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 10, marginBottom: 8, flexWrap: 'wrap' }}>
                      <div>
                        <span className="status-badge info" style={{ marginBottom: 6 }}>
                          {configLabel(lab.category, lang)} · <span className="mono">{lab.id}</span>
                        </span>
                        <h3 style={{ margin: 0, fontSize: 15, color: 'var(--ink-strong)' }}>
                          {configLabel(lab.title, lang)}
                        </h3>
                      </div>
                      <span className={`status-badge ${isOk ? 'ok' : 'info'}`} style={{ whiteSpace: 'normal', textAlign: 'left' }}>
                        {configLabel(verdictStr, lang)}
                      </span>
                    </div>

                    <div style={{ fontSize: 13, color: 'var(--ink)', marginBottom: 6 }}>
                      <strong>{t(lang, 'hypothesisWord')}:</strong> {lab.hypothesis}
                    </div>
                    <div style={{ fontSize: 12.5, color: 'var(--ink-soft)', marginBottom: 6 }}>
                      <strong>{t(lang, 'controlsWord')}:</strong> {lab.controls}
                    </div>
                    <div style={{ fontSize: 12.5, color: 'var(--muted)', marginBottom: 10 }}>
                      <strong>{t(lang, 'caveatWord')}:</strong> {lab.caveat}
                    </div>

                    <SourceProvenance source={lab.source_provenance} lang={lang} />

                    {metricEntries.length > 0 && (
                      <div style={{ display: 'grid', gap: 8 }}>
                        {metricEntries.map(([k, v]) => (
                          <div key={k} className="lab-metric-card">
                            <div className="lab-metric-label">{k}</div>
                            <MetricValueNode lang={lang} value={v} />
                          </div>
                        ))}
                      </div>
                    )}
                  </article>
                );
              })}
            </div>

            {labPageCount > 1 && (
              <div className="pagination-bar">
                <span>
                  {t(lang, 'pageWord')} {safeLabPage + 1} / {labPageCount} · {filteredLabs.length} {lang === 'zh' ? '实验' : 'labs'}
                </span>
                <div className="page-nums">
                  <button
                    type="button"
                    className="btn-secondary"
                    disabled={safeLabPage === 0}
                    onClick={() => setLabPage((p) => Math.max(0, p - 1))}
                  >
                    {t(lang, 'prevPage')}
                  </button>
                  {Array.from({ length: labPageCount }, (_, idx) => (
                    <button
                      key={idx}
                      type="button"
                      className={`page-num-btn ${safeLabPage === idx ? 'active' : ''}`}
                      onClick={() => setLabPage(idx)}
                    >
                      {idx + 1}
                    </button>
                  ))}
                  <button
                    type="button"
                    className="btn-secondary"
                    disabled={safeLabPage >= labPageCount - 1}
                    onClick={() => setLabPage((p) => Math.min(labPageCount - 1, p + 1))}
                  >
                    {t(lang, 'nextPage')}
                  </button>
                </div>
              </div>
            )}
          </>
        )}
      </div>

      {/* 3. Vertical Tracks */}
      <details className="disclosure" open>
        <summary>
          <span>{t(lang, 'tracksHeading')}</span>
          <span style={{ fontSize: 12.5, fontWeight: 400, color: 'var(--muted)' }}>
            RLVR ({verticalTracks.rlvr_compare.length}) · DLM · {verticalTracks.multimodal_demo ? (lang === 'zh' ? '多模态 · ' : 'Multimodal · ') : ''}{lang === 'zh' ? '签名 Gym' : 'Gym'}
          </span>
        </summary>
        <div className="disclosure-body">
          {verticalTracks.multimodal_demo && (
            <div className="card" style={{ padding: 14, marginTop: 12, background: 'var(--surface-tint)' }}>
              <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 8 }}>
                <strong style={{ fontSize: 14.5, color: 'var(--ink-strong)' }}>
                  {lang === 'zh' ? '多模态前缀嵌入验证赛道' : 'Multimodal Prefix-Embedding Vertical Track'}
                </strong>
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                  <span className="status-badge info mono">{verticalTracks.multimodal_demo.tier ?? 'T0'}</span>
                  <span className={`status-badge ${verticalTracks.multimodal_demo.grads_finite ? 'ok' : 'warn'}`}>
                    {verticalTracks.multimodal_demo.status}
                  </span>
                </div>
              </div>
              <p style={{ fontSize: 13, color: 'var(--ink-soft)', margin: '0 0 10px' }}>
                {verticalTracks.multimodal_demo.note}
              </p>
              <div className="four-col">
                <div className="kv-item">
                  <span>{lang === 'zh' ? '主干预设 / PE' : 'Backbone / PE'}</span>
                  <strong className="mono">{verticalTracks.multimodal_demo.preset} · {verticalTracks.multimodal_demo.pe ?? 'rope'}</strong>
                </div>
                <div className="kv-item">
                  <span>{lang === 'zh' ? '视觉 / 文本词元' : 'Vision / Text Tokens'}</span>
                  <strong className="mono">{verticalTracks.multimodal_demo.vision_tokens} + {verticalTracks.multimodal_demo.text_tokens}</strong>
                </div>
                <div className="kv-item">
                  <span>{lang === 'zh' ? '前向损失' : 'Training Loss'}</span>
                  <strong className="mono">{fmtNum(verticalTracks.multimodal_demo.loss, 4)}</strong>
                </div>
                <div className="kv-item">
                  <span>{lang === 'zh' ? '梯度有限性' : 'Finite Gradients'}</span>
                  <strong className="mono">{String(verticalTracks.multimodal_demo.grads_finite)}</strong>
                </div>
              </div>
            </div>
          )}
          <div className="two-col" style={{ marginTop: 12, marginBottom: 14 }}>
            <div className="card" style={{ padding: 14 }}>
              <strong style={{ fontSize: 14, color: 'var(--ink-strong)' }}>
                {t(lang, 'dlmTitle')}
              </strong>
              <p style={{ fontSize: 13, color: 'var(--ink-soft)', margin: '6px 0' }}>
                {verticalTracks.dlm_multiepoch.interpretation}
              </p>
              {dlmChartData.length > 0 && (() => {
                const allVals = dlmChartData.flatMap((s) => s.values).filter(Number.isFinite);
                if (!allVals.length) return null;
                const lo = Math.min(...allVals);
                const hi = Math.max(...allVals);
                const span = Math.max(1e-6, hi - lo);
                const cw = 360;
                const ch = 120;
                return (
                  <div style={{ marginTop: 8 }}>
                    <svg viewBox={`0 0 ${cw} ${ch}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
                      <line x1={32} y1={ch - 20} x2={cw - 10} y2={ch - 20} stroke="var(--line)" />
                      <line x1={32} y1={10} x2={32} y2={ch - 20} stroke="var(--line)" />
                      {dlmChartData.map((s) => {
                        const d = s.values
                          .map((v, i) => {
                            const x = 32 + (i / Math.max(1, s.values.length - 1)) * (cw - 44);
                            const y = ch - 20 - ((v - lo) / span) * (ch - 32);
                            return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
                          })
                          .join(' ');
                        return <path key={s.name} d={d} fill="none" stroke={s.color} strokeWidth={2} />;
                      })}
                      <text x={28} y={16} textAnchor="end" fontSize={10} fill="var(--muted)">{hi.toFixed(2)}</text>
                      <text x={28} y={ch - 20} textAnchor="end" fontSize={10} fill="var(--muted)">{lo.toFixed(2)}</text>
                    </svg>
                    <div className="constellation-legend" style={{ marginTop: 4 }}>
                      {dlmChartData.map((s) => (
                        <span key={s.name} className="legend-dot">
                          <i style={{ background: s.color }} />
                          <span className="mono">{s.name}</span>
                        </span>
                      ))}
                    </div>
                  </div>
                );
              })()}
              <div className="mono" style={{ fontSize: 12, color: 'var(--muted)', marginTop: 8 }}>
                {t(lang, 'epochsLabel')}: {verticalTracks.dlm_multiepoch.epochs} · {t(lang, 'stepsPerEpochLabel')}:{' '}
                {verticalTracks.dlm_multiepoch.steps_per_epoch}
              </div>
            </div>

            <div className="card" style={{ padding: 14 }}>
              <strong style={{ fontSize: 14, color: 'var(--ink-strong)' }}>
                {t(lang, 'gymTitle')}
              </strong>
              <p style={{ fontSize: 13, color: 'var(--ink-soft)', margin: '6px 0' }}>
                {verticalTracks.gym_demo.note}
              </p>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 10 }}>
                <span className={`status-badge ${verticalTracks.gym_demo.smoke_passed ? 'ok' : 'warn'}`}>
                  {t(lang, 'smokeLabel')}: {verticalTracks.gym_demo.status}
                </span>
                <span className={`status-badge ${verticalTracks.gym_demo.evidence_verified ? 'ok' : 'warn'}`}>
                  {t(lang, 'hmacLabel')}: {String(verticalTracks.gym_demo.evidence_verified)}
                </span>
              </div>
              <MetricValueNode lang={lang} value={verticalTracks.gym_demo.budget_after} />
            </div>
          </div>

          <div className="table-wrap">
            <table className="ed-table">
              <thead>
                <tr>
                  <th>{t(lang, 'algorithmWord')}</th>
                  <th>{t(lang, 'taskWord')}</th>
                  <th className="num">{t(lang, 'noiseWord')}</th>
                  <th>{t(lang, 'tisWord')}</th>
                  <th className="num">{t(lang, 'rewardWord')}</th>
                  <th className="num hide-mobile">{t(lang, 'klWord')}</th>
                  <th className="hide-mobile">{t(lang, 'notesWord')}</th>
                </tr>
              </thead>
              <tbody>
                {verticalTracks.rlvr_compare.map((r, i) => (
                  <tr key={`${r.algorithm}-${r.mismatch_noise}-${i}`}>
                    <td className="mono" style={{ fontWeight: 600 }}>{r.algorithm}</td>
                    <td>{r.task}</td>
                    <td className="num mono">{fmtNum(r.mismatch_noise, 1)}</td>
                    <td>
                      <span className={`status-badge ${r.use_tis ? 'ok' : 'info'}`}>
                        {r.use_tis ? t(lang, 'tisOn') : t(lang, 'tisOff')}
                      </span>
                    </td>
                    <td className="num mono">
                      {fmtNum(r.final_metrics?.reward ?? r.final_metrics?.mean_reward, 3)}
                    </td>
                    <td className="num mono hide-mobile">
                      {fmtNum(r.final_metrics?.kl ?? r.final_metrics?.kl_div, 4)}
                    </td>
                    <td className="hide-mobile" style={{ fontSize: 12.5, color: 'var(--muted)' }}>
                      {r.note}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </details>
    </section>
  );
};
