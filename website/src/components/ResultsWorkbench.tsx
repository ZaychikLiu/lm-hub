import { useStepReplay } from '../lib/useStepReplay';
import React, { useEffect, useMemo, useState } from 'react';
import type {
  IsoFlopRow,
  Lang,
  OptimizerRow,
  ParityRow,
  PresetRecord,
  Theme,
  TrackId,
} from '../lib/types';
import { familyLabel, t } from '../lib/i18n';
import { inferRunFamily, matchesTrack, TRACK_ORDER, trackLabel } from '../lib/tracks';
import { shadeHex, toneForFamily } from '../lib/palette';
import {
  computeSharedDomain,
  deltaVsBaselineAtStep,
  fmtBytes,
  fmtCount,
  fmtNum,
  fmtPct,
  fmtSigned,
  metricValueAtStep,
  type CurveMetric,
} from '../lib/math';
import { LearningChart } from './LearningChart';
import { FamilyTradeoffChart } from './FamilyTradeoffChart';
import { paretoFrontier } from '../lib/pareto';

interface ResultsWorkbenchProps {
  runs: IsoFlopRow[];
  baseline?: IsoFlopRow;
  presets: Map<string, PresetRecord>;
  optimizers: OptimizerRow[];
  parity: ParityRow[];
  precisionScope?: string;
  precision?: Record<string, unknown>;
  onPinPreset?: (name: string) => void;
  activeFamily: string;
  costScope?: string;
  initialRunId?: string | null;
  lang: Lang;
  theme: Theme;
  onSelectRun: (run: IsoFlopRow) => void;
  onOpenDrawer: (presetName: string) => void;
  onResetFamily: () => void;
}

type ViewMode = 'multiples' | 'vs_dense' | 'all' | 'delta';
const PAGE_SIZE = 6;
function precisionMeasurements(source: Record<string, unknown>, path = '', depth = 0): Array<{ name: string; values: Record<string, unknown> }> {
  if (depth > 5) return [];
  if (['max_abs_diff', 'cosine_sim', 'top1_flip_rate'].some(key => typeof source[key] === 'number')) return [{ name: path, values: source }];
  return Object.entries(source).flatMap(([key, value]) => value && typeof value === 'object' && !Array.isArray(value)
    ? precisionMeasurements(value as Record<string, unknown>, path ? `${path} / ${key}` : key, depth + 1) : []);
}

export const ResultsWorkbench: React.FC<ResultsWorkbenchProps> = ({
  runs,
  baseline,
  presets,
  optimizers,
  parity,
  precisionScope,
  precision,
  onPinPreset,
  activeFamily,
  costScope,
  initialRunId,
  lang,
  theme,
  onSelectRun,
  onOpenDrawer,
  onResetFamily,
}) => {
  const extraPrecision = precisionMeasurements(precision ?? {});
  const precisionValue = (value: unknown) => typeof value === 'number' && Number.isFinite(value) ? fmtNum(value, 5) : '—';
  const [view, setView] = useState<ViewMode>(initialRunId ? 'vs_dense' : 'all');
  const [track, setTrack] = useState<TrackId>('all');
  const [metric, setMetric] = useState<CurveMetric>('val_bpb');
  const [page, setPage] = useState(0);
  const [hovered, setHovered] = useState<string | null>(null);
  const [pinned, setPinned] = useState<string | null>(initialRunId ?? null);
  const [allRange, setAllRange] = useState(true);
  const [showAllCurves, setShowAllCurves] = useState(false);
  const [hiddenRuns, setHiddenRuns] = useState<Set<string>>(() => new Set());
  const [speed, setSpeed] = useState<1 | 2 | 4>(1);

  useEffect(() => {
    if (initialRunId && runs.some((r) => r.preset === initialRunId)) {
      setPinned(initialRunId);
      setView('vs_dense');
    }
  }, [initialRunId, runs]);

  const steps = useMemo(() => {
    const first = runs.find((r) => r.learning_curve?.length);
    return first ? first.learning_curve.map((p) => p.step) : [1];
  }, [runs]);

  const { activeStepIdx, setStepIdx, playing, setPlaying } = useStepReplay(steps.length, speed === 4 ? 260 : speed === 2 ? 480 : 850);
  const currentStep = steps[activeStepIdx] ?? 1;

  const filtered = useMemo(() => {
    return runs.filter((r) => {
      if (activeFamily !== 'all' && inferRunFamily(r, presets) !== activeFamily) return false;
      if (!matchesTrack(r, track, presets)) return false;
      return true;
    });
  }, [runs, activeFamily, track, presets]);

  const pageCount = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const safePage = Math.min(page, pageCount - 1);
  const visibleMultiples = filtered.slice(safePage * PAGE_SIZE, (safePage + 1) * PAGE_SIZE);

  const sharedDomain = useMemo(() => {
    const scopeRows = baseline ? Array.from(new Set([baseline, ...filtered])) : filtered;
    return computeSharedDomain(scopeRows, metric);
  }, [filtered, baseline, metric]);

  const focusedPreset = pinned ?? hovered;
  const compareTarget =
    focusedPreset ?? filtered.find((r) => r.preset !== 'dense_gqa')?.preset ?? filtered[0]?.preset ?? null;
  const focusedRun = filtered.find((r) => r.preset === compareTarget) ?? filtered[0];

  const colorMap = useMemo(() => {
    const byFamily = new Map<string, string[]>();
    for (const r of runs) {
      const fam = inferRunFamily(r, presets);
      const arr = byFamily.get(fam) ?? [];
      arr.push(r.preset);
      byFamily.set(fam, arr);
    }
    const out = new Map<string, string>();
    for (const r of runs) {
      const fam = inferRunFamily(r, presets);
      const siblings = byFamily.get(fam) ?? [r.preset];
      out.set(r.preset, shadeHex(toneForFamily(fam, theme).ink, siblings.indexOf(r.preset), siblings.length));
    }
    return out;
  }, [runs, presets, theme]);

  const metricName = (m: CurveMetric) => {
    if (m === 'val_bpb') return t(lang, 'valBpb');
    if (m === 'val_loss') return t(lang, 'valLoss');
    if (m === 'mqar_acc') return t(lang, 'mqarAcc');
    return t(lang, 'inductionAcc');
  };

  const formatMetric = (v: number, m: CurveMetric) =>
    m === 'mqar_acc' || m === 'induction_acc' ? fmtPct(v, 1) : fmtNum(v, 3);

  const toggleVisibility = (presetName: string) => {
    setHiddenRuns((prev) => {
      const next = new Set(prev);
      if (next.has(presetName)) next.delete(presetName);
      else next.add(presetName);
      return next;
    });
  };

  const topParetoRuns = useMemo(() => {
    const frontier = paretoFrontier(filtered, (r) => r.val_bpb, (r) => r.mqar_acc);
    const byBpb = [...filtered].sort((a, b) => a.val_bpb - b.val_bpb);
    const picked: IsoFlopRow[] = [];
    const seen = new Set<string>();
    const add = (row: IsoFlopRow | undefined) => {
      if (row && !seen.has(row.preset)) {
        seen.add(row.preset);
        picked.push(row);
      }
    };
    add(baseline);
    for (const row of frontier) {
      if (picked.length >= 9) break;
      add(row);
    }
    for (const row of byBpb) {
      if (picked.length >= 9) break;
      add(row);
    }
    if (focusedPreset) {
      add(filtered.find((r) => r.preset === focusedPreset));
    }
    return picked;
  }, [filtered, baseline, focusedPreset]);

  const visibleOverlayRuns = useMemo(() => {
    if (view === 'vs_dense') {
      return Array.from(new Set([baseline, focusedRun].filter((x): x is IsoFlopRow => Boolean(x))));
    }
    const basePool = showAllCurves || filtered.length <= 9 ? filtered : topParetoRuns;
    const baseSet = Array.from(new Set([...basePool, ...(baseline ? [baseline] : [])]));
    const shown = baseSet.filter((r) => !hiddenRuns.has(r.preset));
    return shown.length ? shown : baseSet.slice(0, 1);
  }, [view, baseline, focusedRun, filtered, topParetoRuns, showAllCurves, hiddenRuns]);

  const replayBar = (
    <div className="scrub-bar">
      <button
        type="button"
        className="btn-secondary"
        onClick={() => {
          if (!playing && activeStepIdx >= steps.length - 1) setStepIdx(0);
          setPlaying((p) => !p);
        }}
      >
        {playing ? t(lang, 'pauseLabel') : t(lang, 'playLabel')}
      </button>
      <div className="seg-group" role="group" aria-label={lang === 'zh' ? '回放速度' : 'Replay speed'}>
        {([1, 2, 4] as const).map((sp) => (
          <button
            key={sp}
            type="button"
            className={`seg-btn ${speed === sp ? 'active' : ''}`}
            onClick={() => setSpeed(sp)}
          >
            {sp}×
          </button>
        ))}
      </div>
      <span style={{ fontSize: 12.5, color: 'var(--muted)' }}>
        {t(lang, 'stepLabel')} <strong className="mono">{currentStep}</strong>
      </span>
      <input
        type="range"
        min={0}
        max={Math.max(0, steps.length - 1)}
        value={activeStepIdx}
        onChange={(e) => {
          setPlaying(false);
          setStepIdx(Number(e.target.value));
        }}
        aria-label={lang === 'zh' ? '训练步数' : 'Training step scrubber'}
      />
      <button
        type="button"
        className="btn-secondary"
        disabled={activeStepIdx >= steps.length - 1}
        onClick={() => {
          setPlaying(false);
          setStepIdx(steps.length - 1);
        }}
      >
        {t(lang, 'latestLabel')}
      </button>
    </div>
  );

  return (
    <section className="section-block">
      <div className="section-head">
        <div>
          <div className="section-eyebrow">{t(lang, 'resEyebrow')}</div>
          <h2>
            {t(lang, 'resTitlePrefix')}
            <em>{t(lang, 'resTitleEm')}</em>
          </h2>
          <p className="section-desc">{t(lang, 'resDesc')}</p>
        </div>
      </div>

      <div className="t0-scope-banner" role="note">
        <strong>{t(lang, 't0ScopeTitle')}</strong>
        <span>{t(lang, 't0ScopeBody')}</span>
      </div>

      <div className="track-filters" role="group" aria-label={t(lang, 'trackFilterLabel')}>
        <span className="track-filter-label">{t(lang, 'trackFilterLabel')}</span>
        {TRACK_ORDER.map((trk) => {
          const count = runs.filter(
            (r) =>
              (activeFamily === 'all' || inferRunFamily(r, presets) === activeFamily) &&
              matchesTrack(r, trk, presets),
          ).length;
          return (
            <button
              key={trk}
              type="button"
              className={`seg-btn ${track === trk ? 'active' : ''}`}
              aria-pressed={track === trk}
              onClick={() => {
                setTrack(trk);
                setPage(0);
              }}
            >
              {trackLabel(trk, lang)}
              <span className="pill-count">{count}</span>
            </button>
          );
        })}
      </div>

      <div className="sub-toolbar">
        <div className="seg-group" role="tablist" aria-label={lang === 'zh' ? '结果视图' : 'Results view mode'}>
          {([
            ['all', t(lang, 'viewAll')],
            ['multiples', t(lang, 'viewMultiples')],
            ['vs_dense', t(lang, 'viewVsDense')],
            ['delta', t(lang, 'viewDelta')],
          ] as Array<[ViewMode, string]>).map(([id, label]) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={view === id}
              className={`seg-btn ${view === id ? 'active' : ''}`}
              onClick={() => setView(id)}
            >
              {label}
            </button>
          ))}
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
          <div className="seg-group" role="tablist" aria-label={lang === 'zh' ? '指标选择' : 'Metric selector'}>
            {(['val_bpb', 'val_loss', 'mqar_acc', 'induction_acc'] as CurveMetric[]).map((m) => (
              <button
                key={m}
                type="button"
                role="tab"
                aria-selected={metric === m}
                className={`seg-btn ${metric === m ? 'active' : ''}`}
                onClick={() => setMetric(m)}
              >
                {metricName(m)}
              </button>
            ))}
          </div>

          {view !== 'multiples' && (
            <button
              type="button"
              className="btn-secondary"
              aria-pressed={allRange}
              onClick={() => setAllRange((v) => !v)}
            >
              {allRange ? t(lang, 'fullRange') : t(lang, 'zoomRange')}
            </button>
          )}
        </div>
      </div>

      {filtered.length === 0 ? (
        <div className="empty-state">
          <p>{t(lang, 'noResults')}</p>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => {
              setTrack('all');
              onResetFamily();
            }}
          >
            {t(lang, 'resetFilter')}
          </button>
        </div>
      ) : (
        <>
          {(view === 'all' || view === 'vs_dense') && (
            <div className="overlay-shell">
              <div className="card">
                <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 10 }}>
                  <div>
                    <strong style={{ fontSize: 15, color: 'var(--ink-strong)' }}>
                      {view === 'vs_dense'
                        ? `${focusedRun?.preset ?? ''} ${lang === 'zh' ? '对比' : 'vs'} Dense GQA`
                        : `${metricName(metric)} (${visibleOverlayRuns.length} ${t(lang, 'runsWord')})`}
                    </strong>
                    <div style={{ fontSize: 12.5, color: 'var(--muted)' }}>
                      {t(lang, 'stepLabel')} {currentStep} · {metricName(metric)}
                    </div>
                  </div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                    {view === 'all' && filtered.length > 9 && (
                      <button
                        type="button"
                        className="btn-secondary"
                        aria-pressed={showAllCurves}
                        onClick={() => setShowAllCurves((v) => !v)}
                      >
                        {showAllCurves
                          ? (lang === 'zh' ? 'Top-8 帕累托 + Dense' : 'Top-8 Pareto + Dense')
                          : (lang === 'zh' ? `全部曲线 (${filtered.length})` : `All Curves (${filtered.length})`)}
                      </button>
                    )}
                    {pinned && (
                      <button type="button" className="btn-secondary" onClick={() => setPinned(null)}>
                        {t(lang, 'clearFocus')}
                      </button>
                    )}
                    {focusedRun && (
                      <button type="button" className="btn-secondary" onClick={() => onSelectRun(focusedRun)}>
                        {t(lang, 'detailsWord')} ↗
                      </button>
                    )}
                  </div>
                </div>

                <LearningChart
                  runs={visibleOverlayRuns}
                  baseline={baseline}
                  metric={metric}
                  cursorStep={currentStep}
                  colorMap={colorMap}
                  focusedPreset={view === 'vs_dense' ? compareTarget : focusedPreset}
                  allRange={allRange}
                  gapFill={view === 'vs_dense'}
                  lang={lang}
                  onHoverPreset={setHovered}
                  onSelectRun={onSelectRun}
                />

                {replayBar}
              </div>

              <aside className="method-rail">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '2px 4px 6px' }}>
                  <span style={{ fontSize: 12, fontWeight: 600, color: 'var(--muted)' }}>
                    {t(lang, 'pinMethod')}
                  </span>
                  {hiddenRuns.size > 0 && (
                    <button
                      type="button"
                      className="sort-btn"
                      style={{ fontSize: 11.5, color: 'var(--blue)' }}
                      onClick={() => setHiddenRuns(new Set())}
                    >
                      {lang === 'zh' ? '显示全部' : 'Show all'}
                    </button>
                  )}
                </div>
                {filtered.map((row) => {
                  const val = metricValueAtStep(row, metric, currentStep);
                  const active = (view === 'vs_dense' ? compareTarget : focusedPreset) === row.preset;
                  const hidden = hiddenRuns.has(row.preset);
                  return (
                    <div key={row.preset} style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                      <button
                        type="button"
                        className={`rail-item ${active ? 'active' : ''}`}
                        aria-pressed={active}
                        style={{ opacity: hidden ? 0.45 : 1 }}
                        onMouseEnter={() => setHovered(row.preset)}
                        onMouseLeave={() => setHovered(null)}
                        onClick={() => setPinned((p) => (p === row.preset ? null : row.preset))}
                      >
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7, overflow: 'hidden' }}>
                          <i
                            style={{
                              width: 8,
                              height: 8,
                              borderRadius: 99,
                              background: colorMap.get(row.preset) ?? 'var(--blue)',
                              flexShrink: 0,
                            }}
                          />
                          <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                            {row.preset}
                          </span>
                        </span>
                        <span className="mono nowrap-num" style={{ fontWeight: 600 }}>
                          {formatMetric(val, metric)}
                        </span>
                      </button>
                      {onPinPreset && <button type="button" className="sort-btn" style={{ padding: '4px 6px', flexShrink: 0 }} onClick={() => onPinPreset(row.preset)} aria-label={`${lang === 'zh' ? '加入对比' : 'Pin to compare'}: ${row.preset}`} title={lang === 'zh' ? '加入对比' : 'Pin to compare'}>＋</button>}
                      {view === 'all' && (
                        <button
                          type="button"
                          className="sort-btn"
                          title={lang === 'zh' ? (hidden ? '显示曲线' : '隐藏曲线') : (hidden ? 'Show curve' : 'Hide curve')}
                          style={{ padding: '4px 6px', fontSize: 11, color: 'var(--muted)' }}
                          onClick={() => toggleVisibility(row.preset)}
                        >
                          {hidden ? '○' : '●'}
                        </button>
                      )}
                    </div>
                  );
                })}
              </aside>
            </div>
          )}

          {view === 'multiples' && (
            <>
              <div className="multiples-grid">
                {visibleMultiples.map((row) => {
                  const meta = presets.get(row.preset);
                  const family = inferRunFamily(row, presets);
                  const tone = toneForFamily(family, theme);
                  const dBpb = deltaVsBaselineAtStep(row, baseline, 'val_bpb');
                  const dMqar = deltaVsBaselineAtStep(row, baseline, 'mqar_acc');
                  const curve = row.learning_curve ?? [];
                  const baseCurve = baseline?.learning_curve ?? [];
                  const mw = 280;
                  const mh = 96;
                  const [lo, hi] = sharedDomain;
                  const maxS = Math.max(1, ...curve.map((p) => p.step));
                  const mx = (s: number) => 8 + (s / maxS) * (mw - 16);
                  const my = (v: number) => mh - 10 - ((v - lo) / Math.max(1e-6, hi - lo)) * (mh - 20);
                  const toPath = (pts: typeof curve) =>
                    pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${mx(p.step).toFixed(1)} ${my(p[metric]).toFixed(1)}`).join(' ');

                  return (
                    <article
                      key={row.preset}
                      className="multiple-card"
                      role="button"
                      tabIndex={0}
                      onClick={() => onSelectRun(row)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          onSelectRun(row);
                        }
                      }}
                    >
                      <div className="multiple-head">
                        <div>
                          <div className="multiple-title">{meta?.title ?? row.preset}</div>
                          <div className="multiple-sub mono">{row.preset}</div>
                        </div>
                        <span className="family-tag" style={{ background: tone.soft, color: tone.ink }}>
                          {familyLabel(family, lang)}
                        </span>
                      </div>

                      <svg viewBox={`0 0 ${mw} ${mh}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
                        <line x1={8} y1={mh - 10} x2={mw - 8} y2={mh - 10} stroke="var(--line)" />
                        {baseCurve.length > 1 && row.preset !== 'dense_gqa' && (
                          <path
                            d={toPath(baseCurve)}
                            fill="none"
                            stroke="var(--muted)"
                            strokeDasharray="3 3"
                            strokeWidth={1.3}
                            opacity={0.65}
                          />
                        )}
                        {curve.length > 1 && (
                          <path d={toPath(curve)} fill="none" stroke={tone.ink} strokeWidth={2.2} />
                        )}
                      </svg>

                      <div className="multiple-kpis">
                        <div className="kpi-cell">
                          <span>{t(lang, 'valBpb')}</span>
                          <strong className="nowrap-num">
                            {fmtNum(row.val_bpb, 3)}{' '}
                            <small className={dBpb <= 0 ? 'delta-good' : 'delta-bad'}>
                              ({fmtSigned(dBpb, 3)})
                            </small>
                          </strong>
                        </div>
                        <div className="kpi-cell">
                          <span>{t(lang, 'mqarAcc')}</span>
                          <strong className="nowrap-num">
                            {fmtPct(row.mqar_acc, 0)}{' '}
                            <small className={dMqar >= 0 ? 'delta-good' : 'delta-bad'}>
                              ({dMqar >= 0 ? '+' : ''}
                              {(dMqar * 100).toFixed(0)}pp)
                            </small>
                          </strong>
                        </div>
                        <div className="kpi-cell">
                          <span>{t(lang, 'kvPerTok')}</span>
                          <strong className="nowrap-num">{fmtBytes(row.kv_or_state_bytes_per_token)}</strong>
                        </div>
                      </div>
                    </article>
                  );
                })}
              </div>

              <div className="pagination-bar">
                <span>
                  {t(lang, 'pageWord')} {safePage + 1} / {pageCount} · {filtered.length} {t(lang, 'runsWord')}
                </span>
                <div className="page-nums">
                  <button
                    type="button"
                    className="btn-secondary"
                    disabled={safePage === 0}
                    onClick={() => setPage((p) => Math.max(0, p - 1))}
                  >
                    {t(lang, 'prevPage')}
                  </button>
                  {Array.from({ length: pageCount }, (_, idx) => (
                    <button
                      key={idx}
                      type="button"
                      className={`page-num-btn ${safePage === idx ? 'active' : ''}`}
                      onClick={() => setPage(idx)}
                    >
                      {idx + 1}
                    </button>
                  ))}
                  <button
                    type="button"
                    className="btn-secondary"
                    disabled={safePage >= pageCount - 1}
                    onClick={() => setPage((p) => Math.min(pageCount - 1, p + 1))}
                  >
                    {t(lang, 'nextPage')}
                  </button>
                </div>
              </div>
            </>
          )}

          {view === 'delta' && (
            <div style={{ display: 'grid', gap: 16 }}>
              <div className="card">
                <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 10 }}>
                  <strong style={{ fontSize: 15, color: 'var(--ink-strong)' }}>
                    {metricName(metric)} · {lang === 'zh' ? '相对 Dense GQA 差值' : 'Δ vs Dense GQA'} ({t(lang, 'stepLabel')} {currentStep})
                  </strong>
                  {pinned && (
                    <button type="button" className="btn-secondary" onClick={() => setPinned(null)}>
                      {t(lang, 'clearFocus')}
                    </button>
                  )}
                </div>
                <LearningChart
                  runs={filtered}
                  baseline={baseline}
                  metric={metric}
                  cursorStep={currentStep}
                  colorMap={colorMap}
                  focusedPreset={focusedPreset}
                  allRange={allRange}
                  deltaMode
                  height={300}
                  lang={lang}
                  onHoverPreset={setHovered}
                  onSelectRun={onSelectRun}
                />
                {replayBar}
              </div>

              <div className="table-wrap">
                <table className="ed-table">
                  <thead>
                    <tr>
                      <th>{t(lang, 'modelWord')}</th>
                      <th>{t(lang, 'familyWord')}</th>
                      <th className="num">{t(lang, 'deltaBpb')}</th>
                      <th className="num">{t(lang, 'deltaMqar')}</th>
                      <th className="num hide-mobile">{t(lang, 'paramsActive')}</th>
                      <th className="num hide-mobile">{t(lang, 'kvPerTok')}</th>
                      <th className="num">{t(lang, 'relErrWord')}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filtered.map((row) => {
                      const fam = inferRunFamily(row, presets);
                      const tone = toneForFamily(fam, theme);
                      const dBpb = deltaVsBaselineAtStep(row, baseline, 'val_bpb', currentStep);
                      const dMqar = deltaVsBaselineAtStep(row, baseline, 'mqar_acc', currentStep);
                      return (
                        <tr
                          key={row.preset}
                          className="clickable"
                          role="button"
                          tabIndex={0}
                          onClick={() => onSelectRun(row)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.preventDefault();
                              onSelectRun(row);
                            }
                          }}
                        >
                          <td>
                            <strong>{presets.get(row.preset)?.title ?? row.preset}</strong>
                            <div className="mono" style={{ fontSize: 12, color: 'var(--muted)' }}>
                              {row.preset}
                            </div>
                          </td>
                          <td>
                            <span className="family-tag" style={{ background: tone.soft, color: tone.ink }}>
                              {familyLabel(fam, lang)}
                            </span>
                          </td>
                          <td className={`num mono ${dBpb <= 0 ? 'delta-good' : 'delta-bad'}`}>
                            {fmtSigned(dBpb, 3)}
                          </td>
                          <td className={`num mono ${dMqar >= 0 ? 'delta-good' : 'delta-bad'}`}>
                            {dMqar >= 0 ? '+' : ''}
                            {(dMqar * 100).toFixed(1)}pp
                          </td>
                          <td className="num hide-mobile">{fmtCount(row.params_active)}</td>
                          <td className="num hide-mobile">{fmtBytes(row.kv_or_state_bytes_per_token)}</td>
                          <td className="num mono">{fmtPct(row.rel_flops_err, 2)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}

      {(costScope || runs[0]?.throughput_scope) && (
        <div className="scope-banner">
          {costScope && <div><strong>{lang === 'zh' ? '计算范围：' : 'Compute scope:'}</strong> {costScope}</div>}
          {runs[0]?.throughput_scope && <div><strong>{lang === 'zh' ? '吞吐范围：' : 'Throughput scope:'}</strong> {runs[0].throughput_scope}</div>}
        </div>
      )}

      <FamilyTradeoffChart
        runs={filtered.length ? filtered : runs}
        presets={presets}
        optimizers={optimizers}
        lang={lang}
        theme={theme}
        onSelectRun={onSelectRun}
      />

      <details className="disclosure">
        <summary>{lang === 'zh' ? '精度方案 · 数值模拟' : 'Precision regimes · numerical simulation'}</summary>
        <div className="disclosure-body">
          <p>{precisionScope ?? (lang === 'zh' ? '仅数值模拟，不代表低精度内核速度。' : 'Numerical simulation only; no low-precision kernel speed claims.')}</p>
          <div className="table-wrap"><table className="ed-table"><thead><tr><th>{lang === 'zh' ? '预设' : 'Preset'}</th><th>{lang === 'zh' ? '精度方案' : 'Regime'}</th><th>{lang === 'zh' ? '最大 |Δ|' : 'Max |Δ|'}</th><th>{lang === 'zh' ? '余弦相似度' : 'Cosine'}</th><th>{lang === 'zh' ? '首选项翻转率' : 'Top-1 flip'}</th></tr></thead><tbody>
            {parity.flatMap(row => Object.entries(row.precision ?? {}).map(([regime, values]) => <tr key={`${row.preset}-${regime}`}><td>{row.preset}</td><td>{regime}</td><td>{values.max_abs_diff == null ? '—' : fmtNum(values.max_abs_diff, 5)}</td><td>{values.cosine_sim == null ? '—' : fmtNum(values.cosine_sim, 5)}</td><td>{values.top1_flip_rate == null ? '—' : fmtPct(values.top1_flip_rate, 2)}</td></tr>))}
            {extraPrecision.map(({ name, values }) => <tr key={`extra-${name}`}><td>{lang === 'zh' ? '汇总导出' : 'Summary export'}</td><td>{name}</td><td>{precisionValue(values.max_abs_diff)}</td><td>{precisionValue(values.cosine_sim)}</td><td>{typeof values.top1_flip_rate === 'number' && Number.isFinite(values.top1_flip_rate) ? fmtPct(values.top1_flip_rate, 2) : '—'}</td></tr>)}
          </tbody></table></div>
          {precision && !extraPrecision.length && <p>{lang === 'zh' ? '精度汇总中没有可识别的数值测量；上表展示每次运行的可用结果。' : 'The precision summary has no recognized numerical measurements; the table shows available per-run results.'}</p>}
        </div>
      </details>

      <details className="disclosure">
        <summary>
          <span>{t(lang, 'optimTitle')}</span>
          <span style={{ fontSize: 12.5, fontWeight: 400, color: 'var(--muted)' }}>
            {optimizers.length} {lang === 'zh' ? '种优化器' : 'optimizers'}
          </span>
        </summary>
        <div className="disclosure-body">
          <p style={{ fontSize: 13.5, color: 'var(--ink-soft)', margin: '10px 0 14px' }}>
            {t(lang, 'optimSub')}
          </p>
          <div className="table-wrap">
            <table className="ed-table">
              <thead>
                <tr>
                  <th>{lang === 'zh' ? '优化器' : 'Optimizer'}</th>
                  <th className="num">{t(lang, 'valBpb')}</th>
                  <th className="num">{t(lang, 'mqarAcc')}</th>
                  <th className="num">{t(lang, 'inductionAcc')}</th>
                  <th className="num hide-mobile">{lang === 'zh' ? '最大 Logit' : 'Max Logit'}</th>
                  <th className="num hide-mobile">{lang === 'zh' ? '更新/权重 RMS' : 'Update/W RMS'}</th>
                  <th className="num hide-mobile">{lang === 'zh' ? '有效秩' : 'Eff Rank'}</th>
                </tr>
              </thead>
              <tbody>
                {[...optimizers]
                  .sort((a, b) => a.val_bpb - b.val_bpb)
                  .map((op) => (
                    <tr key={op.optimizer}>
                      <td className="mono" style={{ fontWeight: 600 }}>{op.optimizer}</td>
                      <td className="num mono">{fmtNum(op.val_bpb, 3)}</td>
                      <td className="num mono">{fmtPct(op.mqar_acc, 1)}</td>
                      <td className="num mono">{fmtPct(op.induction_acc, 1)}</td>
                      <td className="num mono hide-mobile">{fmtNum(op.max_attn_logit, 2)}</td>
                      <td className="num mono hide-mobile">{fmtNum(op.update_to_weight_rms, 4)}</td>
                      <td className="num mono hide-mobile">{fmtNum(op.effective_rank, 1)}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        </div>
      </details>

      <details className="disclosure">
        <summary>
          <span>{t(lang, 'parityHealthTitle')}</span>
          <span style={{ fontSize: 12.5, fontWeight: 400, color: 'var(--muted)' }}>
            {parity.length} {lang === 'zh' ? '项一致性检查 · 14 项健康信号' : 'parity checks · 14 health signals'}
          </span>
        </summary>
        <div className="disclosure-body">
          <p style={{ fontSize: 13.5, color: 'var(--ink-soft)', margin: '10px 0 14px' }}>
            {t(lang, 'parityHealthSub')}
          </p>

          <div className="table-wrap" style={{ marginBottom: 16 }}>
            <table className="ed-table">
              <thead>
                <tr>
                  <th>{t(lang, 'modelWord')}</th>
                  <th>{lang === 'zh' ? '分块 vs 递归一致性' : 'Chunk vs Recurrent'}</th>
                  <th className="num">{lang === 'zh' ? '最大误差' : 'Max Diff'}</th>
                  <th>{lang === 'zh' ? '批不变性' : 'Batch Invariance'}</th>
                </tr>
              </thead>
              <tbody>
                {parity.map((p) => {
                  const skipped = Boolean(p.chunk_vs_recurrent?.skipped);
                  const chunkOk = Boolean(p.chunk_vs_recurrent?.passed);
                  const batchOk =
                    p.batch_invariance?.passed ??
                    (p.batch_invariance?.finite !== false && (p.batch_invariance?.max_abs_diff ?? 1) < 1e-4);

                  return (
                    <tr
                      key={p.preset}
                      className="clickable"
                      role="button"
                      tabIndex={0}
                      onClick={() => onOpenDrawer(p.preset)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          onOpenDrawer(p.preset);
                        }
                      }}
                    >
                      <td className="mono" style={{ fontWeight: 600 }}>{p.preset}</td>
                      <td title={p.chunk_vs_recurrent?.reason ?? ''}>
                        <span className={`status-badge ${skipped ? 'info' : chunkOk ? 'ok' : 'warn'}`}>
                          {skipped
                            ? t(lang, 'skippedLabel')
                            : chunkOk
                              ? `${t(lang, 'passLabel')} (<1e-4)`
                              : t(lang, 'checkLabel')}
                        </span>
                      </td>
                      <td className="num mono">
                        {p.chunk_vs_recurrent?.max_abs_diff !== undefined
                          ? p.chunk_vs_recurrent.max_abs_diff.toExponential(2)
                          : '—'}
                      </td>
                      <td>
                        <span className={`status-badge ${batchOk ? 'ok' : 'warn'}`}>
                          {batchOk ? t(lang, 'passLabel') : t(lang, 'driftLabel')}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="table-wrap">
            <table className="ed-table">
              <thead>
                <tr>
                  <th>{t(lang, 'modelWord')}</th>
                  <th className="num">{lang === 'zh' ? '梯度范数' : 'Grad Norm'}</th>
                  <th className="num">{lang === 'zh' ? '输出头梯度' : 'Head Grad'}</th>
                  <th className="num">{lang === 'zh' ? '更新/权重 RMS' : 'Upd/W RMS'}</th>
                  <th className="num">{lang === 'zh' ? '最大 Logit' : 'Max Logit'}</th>
                  <th className="num">{lang === 'zh' ? '熵' : 'Entropy'}</th>
                  <th className="num hide-mobile">{lang === 'zh' ? '隐藏状态 RMS' : 'Hidden RMS'}</th>
                  <th className="num hide-mobile">{lang === 'zh' ? '绝对峰值/RMS' : 'Abs/RMS'}</th>
                  <th className="num hide-mobile">{lang === 'zh' ? 'MoE 负载偏差' : 'MoE Vio'}</th>
                  <th className="num hide-mobile">{lang === 'zh' ? 'MoE 变异系数' : 'MoE CV'}</th>
                  <th className="num hide-mobile">{lang === 'zh' ? 'MoE 闲置比例' : 'MoE Dead'}</th>
                  <th className="num hide-mobile">{lang === 'zh' ? 'MoE 并列比例' : 'MoE Tie'}</th>
                  <th className="num">{lang === 'zh' ? '有效秩' : 'Eff Rank'}</th>
                  <th className="num">{lang === 'zh' ? 'NLL 第 99 百分位' : 'NLL P99'}</th>
                  <th>{lang === 'zh' ? '告警' : 'Alerts'}</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((row) => {
                  const hl = row.health;
                  return (
                    <tr key={row.preset}>
                      <td className="mono" style={{ fontWeight: 600 }}>{row.preset}</td>
                      <td className="num mono">{fmtNum(hl?.grad_norm, 2)}</td>
                      <td className="num mono">{fmtNum(hl?.lm_head_grad_norm, 2)}</td>
                      <td className="num mono">{fmtNum(hl?.update_to_weight_rms, 4)}</td>
                      <td className="num mono">{fmtNum(hl?.max_attn_logit, 2)}</td>
                      <td className="num mono">{fmtNum(hl?.attn_entropy, 2)}</td>
                      <td className="num mono hide-mobile">{fmtNum(hl?.hidden_rms_max, 2)}</td>
                      <td className="num mono hide-mobile">{fmtNum(hl?.absmax_to_rms, 2)}</td>
                      <td className="num mono hide-mobile">{fmtNum(hl?.moe_max_vio, 3)}</td>
                      <td className="num mono hide-mobile">{fmtNum(hl?.moe_load_cv, 3)}</td>
                      <td className="num mono hide-mobile">{fmtNum(hl?.moe_dead_frac, 3)}</td>
                      <td className="num mono hide-mobile">{fmtNum(hl?.moe_tie_ratio, 3)}</td>
                      <td className="num mono">{fmtNum(hl?.effective_rank, 1)}</td>
                      <td className="num mono">{fmtNum(hl?.nll_p99, 2)}</td>
                      <td>
                        <span className={`status-badge ${hl?.alerts?.length ? 'warn' : 'ok'}`}>
                          {hl?.alerts?.length ? hl.alerts.join(', ') : t(lang, 'nominalLabel')}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </details>
    </section>
  );
};
