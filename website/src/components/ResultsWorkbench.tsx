import React, { useMemo, useState } from 'react';
import type {
  IsoFlopRow,
  Lang,
  OptimizerRow,
  ParityRow,
  PresetRecord,
  Theme,
} from '../lib/types';
import { familyLabel, t } from '../lib/i18n';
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

interface ResultsWorkbenchProps {
  runs: IsoFlopRow[];
  baseline?: IsoFlopRow;
  presets: Map<string, PresetRecord>;
  optimizers: OptimizerRow[];
  parity: ParityRow[];
  activeFamily: string;
  lang: Lang;
  theme: Theme;
  onSelectRun: (run: IsoFlopRow) => void;
  onOpenDrawer: (presetName: string) => void;
}

type ViewMode = 'multiples' | 'vs_dense' | 'all' | 'delta';
const PAGE_SIZE = 6;

export const ResultsWorkbench: React.FC<ResultsWorkbenchProps> = ({
  runs,
  baseline,
  presets,
  optimizers,
  parity,
  activeFamily,
  lang,
  theme,
  onSelectRun,
  onOpenDrawer,
}) => {
  const [view, setView] = useState<ViewMode>('multiples');
  const [metric, setMetric] = useState<CurveMetric>('val_bpb');
  const [page, setPage] = useState(0);
  const [hovered, setHovered] = useState<string | null>(null);
  const [pinned, setPinned] = useState<string | null>(null);

  const steps = useMemo(() => {
    const first = runs.find((r) => r.learning_curve?.length);
    return first ? first.learning_curve.map((p) => p.step) : [1];
  }, [runs]);

  const [stepIdx, setStepIdx] = useState<number>(-1);
  const activeStepIdx = stepIdx >= 0 && stepIdx < steps.length ? stepIdx : steps.length - 1;
  const currentStep = steps[activeStepIdx] ?? steps[steps.length - 1];

  // Strict family filter for counts/tables; comparison overlay still overlays baseline ghost line
  const filtered = useMemo(() => {
    if (activeFamily === 'all') return runs;
    return runs.filter((r) => (presets.get(r.preset)?.family ?? 'others') === activeFamily);
  }, [runs, activeFamily, presets]);

  const pageCount = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const safePage = Math.min(page, pageCount - 1);
  const visibleMultiples = filtered.slice(safePage * PAGE_SIZE, (safePage + 1) * PAGE_SIZE);

  const sharedDomain = useMemo(() => {
    const scopeRows = baseline ? Array.from(new Set([baseline, ...filtered])) : filtered;
    return computeSharedDomain(scopeRows, metric);
  }, [filtered, baseline, metric]);

  const focusedPreset =
    pinned ?? hovered ?? filtered.find((r) => r.preset !== 'dense_gqa')?.preset ?? filtered[0]?.preset;
  const focusedRun = filtered.find((r) => r.preset === focusedPreset) ?? filtered[0];

  const colorMap = useMemo(() => {
    const byFamily = new Map<string, string[]>();
    for (const r of runs) {
      const fam = presets.get(r.preset)?.family ?? 'others';
      const arr = byFamily.get(fam) ?? [];
      arr.push(r.preset);
      byFamily.set(fam, arr);
    }
    const out = new Map<string, string>();
    for (const r of runs) {
      const fam = presets.get(r.preset)?.family ?? 'others';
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

  const renderOverlayChart = (highlightOnly: boolean) => {
    const w = 740;
    const h = 340;
    const pad = { l: 56, r: 22, t: 20, b: 36 };
    const [yMin, yMax] = sharedDomain;
    const maxS = Math.max(1, steps[steps.length - 1] ?? 1);
    const mapX = (s: number) => pad.l + (s / maxS) * (w - pad.l - pad.r);
    const mapY = (v: number) =>
      h - pad.b - ((v - yMin) / Math.max(1e-6, yMax - yMin)) * (h - pad.t - pad.b);

    const rowsToDraw = highlightOnly
      ? Array.from(new Set([baseline, focusedRun].filter((x): x is IsoFlopRow => Boolean(x))))
      : Array.from(new Set([...filtered, ...(baseline ? [baseline] : [])]));

    return (
      <div className="overlay-shell">
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
            <div>
              <strong style={{ fontSize: 15, color: 'var(--ink-strong)' }}>
                {highlightOnly ? `${focusedRun?.preset ?? ''} vs Dense GQA` : metricName(metric)}
              </strong>
              <div style={{ fontSize: 12.5, color: 'var(--muted)' }}>
                {t(lang, 'stepLabel')} {currentStep} · {metricName(metric)}
              </div>
            </div>
            {focusedRun && (
              <button
                type="button"
                className="btn-secondary"
                onClick={() => onSelectRun(focusedRun)}
              >
                {t(lang, 'detailsWord')} ↗
              </button>
            )}
          </div>

          <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
            {[0, 0.25, 0.5, 0.75, 1].map((f) => {
              const y = pad.t + f * (h - pad.t - pad.b);
              const val = yMax - f * (yMax - yMin);
              return (
                <g key={f}>
                  <line x1={pad.l} y1={y} x2={w - pad.r} y2={y} stroke="var(--line)" strokeDasharray="3 4" />
                  <text x={pad.l - 8} y={y + 4} textAnchor="end" fontSize={12} fill="var(--muted)">
                    {formatMetric(val, metric)}
                  </text>
                </g>
              );
            })}

            <line
              x1={mapX(currentStep)}
              y1={pad.t}
              x2={mapX(currentStep)}
              y2={h - pad.b}
              stroke="var(--purple)"
              strokeDasharray="4 3"
              opacity={0.7}
            />

            {rowsToDraw.map((row) => {
              const isBase = row.preset === 'dense_gqa';
              const isActive = row.preset === focusedRun?.preset;
              const stroke = isBase ? 'var(--ink-soft)' : colorMap.get(row.preset) ?? 'var(--blue)';
              const dim = !highlightOnly && focusedPreset !== undefined && !isActive && !isBase;
              const pts = (row.learning_curve ?? []).filter((p) => p.step <= currentStep);
              const d = pts
                .map((p, i) => `${i === 0 ? 'M' : 'L'} ${mapX(p.step).toFixed(1)} ${mapY(p[metric]).toFixed(1)}`)
                .join(' ');
              const lastPt = pts[pts.length - 1];
              return (
                <g
                  key={row.preset}
                  opacity={dim ? 0.13 : 1}
                  style={{ transition: 'opacity 140ms ease', cursor: 'pointer' }}
                  onMouseEnter={() => setHovered(row.preset)}
                  onMouseLeave={() => setHovered(null)}
                  onClick={() => onSelectRun(row)}
                >
                  <path
                    d={d}
                    fill="none"
                    stroke={stroke}
                    strokeWidth={isActive ? 2.8 : isBase ? 2 : 1.7}
                    strokeDasharray={isBase ? '5 4' : undefined}
                  />
                  {lastPt && (
                    <circle
                      cx={mapX(lastPt.step)}
                      cy={mapY(lastPt[metric])}
                      r={isActive || isBase ? 4.5 : 3}
                      fill={stroke}
                    />
                  )}
                </g>
              );
            })}

            <text x={pad.l} y={h - 10} fontSize={12} fill="var(--muted)">
              Step {steps[0]}
            </text>
            <text x={w - pad.r} y={h - 10} textAnchor="end" fontSize={12} fill="var(--muted)">
              Step {steps[steps.length - 1]}
            </text>
          </svg>

          <div className="scrub-bar">
            <span style={{ fontSize: 12.5, color: 'var(--muted)' }}>
              {t(lang, 'stepLabel')} {currentStep}
            </span>
            <input
              type="range"
              min={0}
              max={Math.max(0, steps.length - 1)}
              value={activeStepIdx}
              onChange={(e) => setStepIdx(Number(e.target.value))}
              aria-label="Training step scrubber"
            />
          </div>
        </div>

        <aside className="method-rail">
          <div style={{ fontSize: 12, fontWeight: 600, color: 'var(--muted)', padding: '2px 4px 6px' }}>
            {t(lang, 'pinMethod')}
          </div>
          {filtered.map((row) => {
            const val = metricValueAtStep(row, metric, currentStep);
            const active = focusedRun?.preset === row.preset;
            return (
              <button
                key={row.preset}
                type="button"
                className={`rail-item ${active ? 'active' : ''}`}
                aria-pressed={active}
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
                <span className="mono" style={{ fontWeight: 600 }}>
                  {formatMetric(val, metric)}
                </span>
              </button>
            );
          })}
        </aside>
      </div>
    );
  };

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

      <div className="sub-toolbar">
        <div className="seg-group" role="tablist" aria-label="Results view mode">
          {([
            ['multiples', t(lang, 'viewMultiples')],
            ['vs_dense', t(lang, 'viewVsDense')],
            ['all', t(lang, 'viewAll')],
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

        <div className="seg-group" role="tablist" aria-label="Metric selector">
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
      </div>

      {view === 'multiples' && (
        <>
          <div className="multiples-grid">
            {visibleMultiples.map((row) => {
              const meta = presets.get(row.preset);
              const family = meta?.family ?? 'others';
              const tone = toneForFamily(family, theme);
              const dBpb = deltaVsBaselineAtStep(row, baseline, 'val_bpb');
              const dMqar = deltaVsBaselineAtStep(row, baseline, 'mqar_acc');
              const curve = row.learning_curve ?? [];
              const baseCurve = baseline?.learning_curve ?? [];

              const mw = 280;
              const mh = 96;
              const [lo, hi] = sharedDomain;
              const maxS = Math.max(1, ...(curve.map((p) => p.step)));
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
                      <strong>
                        {fmtNum(row.val_bpb, 3)}{' '}
                        <small className={dBpb <= 0 ? 'delta-good' : 'delta-bad'}>
                          ({fmtSigned(dBpb, 3)})
                        </small>
                      </strong>
                    </div>
                    <div className="kpi-cell">
                      <span>{t(lang, 'mqarAcc')}</span>
                      <strong>
                        {fmtPct(row.mqar_acc, 0)}{' '}
                        <small className={dMqar >= 0 ? 'delta-good' : 'delta-bad'}>
                          ({dMqar >= 0 ? '+' : ''}
                          {(dMqar * 100).toFixed(0)}pp)
                        </small>
                      </strong>
                    </div>
                    <div className="kpi-cell">
                      <span>{t(lang, 'kvPerTok')}</span>
                      <strong>{fmtBytes(row.kv_or_state_bytes_per_token)}</strong>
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
            <div style={{ display: 'flex', gap: 8 }}>
              <button
                type="button"
                className="btn-secondary"
                disabled={safePage === 0}
                onClick={() => setPage((p) => Math.max(0, p - 1))}
              >
                {t(lang, 'prevPage')}
              </button>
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

      {view === 'vs_dense' && renderOverlayChart(true)}
      {view === 'all' && renderOverlayChart(false)}

      {view === 'delta' && (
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
                const fam = presets.get(row.preset)?.family ?? 'others';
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
      )}

      {/* Optimizer Shootout */}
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
                  <th className="num hide-mobile">Max Logit</th>
                  <th className="num hide-mobile">Update/W RMS</th>
                  <th className="num hide-mobile">Eff Rank</th>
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

      {/* Parity + All 14 Health Telemetry Metrics */}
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
                  <th className="num">Grad Norm</th>
                  <th className="num">Head Grad</th>
                  <th className="num">Upd/W RMS</th>
                  <th className="num">Max Logit</th>
                  <th className="num">Entropy</th>
                  <th className="num hide-mobile">Hidden RMS</th>
                  <th className="num hide-mobile">Abs/RMS</th>
                  <th className="num hide-mobile">MoE Vio</th>
                  <th className="num hide-mobile">MoE CV</th>
                  <th className="num hide-mobile">MoE Dead</th>
                  <th className="num hide-mobile">MoE Tie</th>
                  <th className="num">Eff Rank</th>
                  <th className="num">NLL P99</th>
                  <th>Alerts</th>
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
