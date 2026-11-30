import React, { useMemo, useState } from 'react';
import type { IsoFlopRow, Lang, PresetRecord, Theme } from '../lib/types';
import { familyLabel, t } from '../lib/i18n';
import { shadeHex, toneForFamily } from '../lib/palette';
import { fmtBytes, fmtCount, fmtNum, fmtPct, metricValueAtStep } from '../lib/math';

interface LeaderboardViewProps {
  runs: IsoFlopRow[];
  presets: Map<string, PresetRecord>;
  activeFamily: string;
  lang: Lang;
  theme: Theme;
  onSelectRun: (run: IsoFlopRow) => void;
  onOpenDrawer: (presetName: string) => void;
}

type RankMetric = 'val_bpb' | 'mqar_acc' | 'induction_acc';

export const LeaderboardView: React.FC<LeaderboardViewProps> = ({
  runs,
  presets,
  activeFamily,
  lang,
  theme,
  onSelectRun,
  onOpenDrawer,
}) => {
  const [metric, setMetric] = useState<RankMetric>('val_bpb');
  const steps = useMemo(() => {
    const first = runs.find((r) => r.learning_curve?.length);
    return first ? first.learning_curve.map((p) => p.step) : [1];
  }, [runs]);
  const [stepIdx, setStepIdx] = useState<number>(-1);
  const activeStepIdx = stepIdx >= 0 && stepIdx < steps.length ? stepIdx : steps.length - 1;
  const activeStep = steps[activeStepIdx] ?? steps[steps.length - 1];

  const pool = useMemo(
    () =>
      activeFamily === 'all'
        ? runs
        : runs.filter((r) => (presets.get(r.preset)?.family ?? 'others') === activeFamily),
    [runs, activeFamily, presets],
  );

  const ranked = useMemo(() => {
    const lowerIsBetter = metric === 'val_bpb';
    return [...pool].sort((a, b) => {
      const va = metricValueAtStep(a, metric, activeStep);
      const vb = metricValueAtStep(b, metric, activeStep);
      return lowerIsBetter ? va - vb : vb - va;
    });
  }, [pool, metric, activeStep]);

  const top3 = ranked.slice(0, 3);
  const topLines = ranked.slice(0, 8);

  const raceData = useMemo(() => {
    const lowerIsBetter = metric === 'val_bpb';
    return topLines.map((row, lineIdx) => {
      const ranks = steps.map((st) => {
        const sortedAtStep = [...pool].sort((a, b) => {
          const va = metricValueAtStep(a, metric, st);
          const vb = metricValueAtStep(b, metric, st);
          return lowerIsBetter ? va - vb : vb - va;
        });
        return sortedAtStep.findIndex((x) => x.preset === row.preset) + 1;
      });
      const fam = presets.get(row.preset)?.family ?? 'others';
      const color = shadeHex(toneForFamily(fam, theme).ink, lineIdx, topLines.length);
      return { row, ranks, color };
    });
  }, [topLines, steps, pool, metric, presets, theme]);

  const w = 780;
  const h = 264;
  const pad = { l: 44, r: 152, t: 20, b: 32 };
  const observedMaxRank = raceData.length
    ? Math.max(8, ...raceData.flatMap((d) => d.ranks))
    : 8;
  const maxRank = Math.max(4, Math.min(pool.length || 8, observedMaxRank));
  const mapX = (i: number) => pad.l + (i / Math.max(1, steps.length - 1)) * (w - pad.l - pad.r);
  const mapY = (rk: number) =>
    pad.t + ((Math.min(rk, maxRank) - 1) / Math.max(1, maxRank - 1)) * (h - pad.t - pad.b);

  // De-overlap right-edge rank labels vertically
  const rightLabelY = useMemo(() => {
    const sorted = [...raceData].sort(
      (a, b) => (a.ranks[a.ranks.length - 1] ?? 1) - (b.ranks[b.ranks.length - 1] ?? 1),
    );
    const out = new Map<string, number>();
    let prevY = -Infinity;
    for (const item of sorted) {
      const rk = item.ranks[item.ranks.length - 1] ?? 1;
      const desired = mapY(rk) + 4;
      const clamped = Math.max(desired, prevY + 14);
      out.set(item.row.preset, Math.min(h - pad.b + 4, clamped));
      prevY = clamped;
    }
    return out;
  }, [raceData, maxRank]);

  const formatScore = (val: number) =>
    metric === 'val_bpb' ? fmtNum(val, 3) : fmtPct(val, 1);

  return (
    <section className="section-block">
      <div className="section-head">
        <div>
          <div className="section-eyebrow">{t(lang, 'lbEyebrow')}</div>
          <h1>
            {t(lang, 'lbTitlePrefix')}
            <em>{t(lang, 'lbTitleEm')}</em>
          </h1>
          <p className="section-desc">{t(lang, 'lbDesc')}</p>
        </div>

        <div className="seg-group" role="tablist" aria-label="Ranking metric">
          {([
            ['val_bpb', t(lang, 'valBpb')],
            ['mqar_acc', t(lang, 'mqarAcc')],
            ['induction_acc', t(lang, 'inductionAcc')],
          ] as Array<[RankMetric, string]>).map(([id, label]) => (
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

      {/* Top 3 Podium */}
      <div className="podium-grid">
        {top3.map((row, idx) => {
          const fam = presets.get(row.preset)?.family ?? 'others';
          const tone = toneForFamily(fam, theme);
          const val = metricValueAtStep(row, metric, activeStep);
          return (
            <article
              key={row.preset}
              className="podium-card"
              role="button"
              tabIndex={0}
              onClick={() => onOpenDrawer(row.preset)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  onOpenDrawer(row.preset);
                }
              }}
            >
              <span className={`podium-rank r${idx + 1}`}>#{idx + 1}</span>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                <strong style={{ fontSize: 16, color: 'var(--ink-strong)' }}>
                  {presets.get(row.preset)?.title ?? row.preset}
                </strong>
                <span className="family-tag" style={{ background: tone.soft, color: tone.ink }}>
                  {familyLabel(fam, lang)}
                </span>
              </div>
              <div className="mono" style={{ fontSize: 12.5, color: 'var(--muted)', margin: '4px 0 12px' }}>
                {row.preset}
              </div>
              <div className="multiple-kpis">
                <div className="kpi-cell">
                  <span>
                    {metric === 'val_bpb'
                      ? t(lang, 'valBpb')
                      : metric === 'mqar_acc'
                        ? t(lang, 'mqarAcc')
                        : t(lang, 'inductionAcc')}
                  </span>
                  <strong>{formatScore(val)}</strong>
                </div>
                <div className="kpi-cell">
                  <span>{t(lang, 'paramsActive')}</span>
                  <strong>{fmtCount(row.params_active)}</strong>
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

      {/* Rank Trajectory */}
      <div className="card" style={{ marginBottom: 18 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
          <strong style={{ fontSize: 14.5, color: 'var(--ink-strong)' }}>
            {t(lang, 'rankRaceTitle')} (Top {topLines.length})
          </strong>
          <span className="mono" style={{ fontSize: 12.5, color: 'var(--muted)' }}>
            {t(lang, 'stepLabel')} {activeStep}
          </span>
        </div>

        <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
          {[1, 4, 8, maxRank]
            .filter((rk, i, a) => rk <= maxRank && a.indexOf(rk) === i)
            .map((rk) => (
              <g key={rk}>
                <line x1={pad.l} y1={mapY(rk)} x2={w - pad.r} y2={mapY(rk)} stroke="var(--line)" strokeDasharray="3 4" />
                <text x={pad.l - 8} y={mapY(rk) + 4} textAnchor="end" fontSize={12} fill="var(--muted)">
                  #{rk}
                </text>
              </g>
            ))}

          <line
            x1={mapX(activeStepIdx)}
            y1={pad.t}
            x2={mapX(activeStepIdx)}
            y2={h - pad.b}
            stroke="var(--purple)"
            strokeDasharray="4 3"
          />

          {raceData.map(({ row, ranks, color }) => {
            const d = ranks
              .map((rk, i) => `${i === 0 ? 'M' : 'L'} ${mapX(i).toFixed(1)} ${mapY(rk).toFixed(1)}`)
              .join(' ');
            const labelY = rightLabelY.get(row.preset) ?? mapY(ranks[ranks.length - 1] ?? 1) + 4;
            return (
              <g
                key={row.preset}
                role="button"
                tabIndex={0}
                style={{ cursor: 'pointer' }}
                onClick={() => onSelectRun(row)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    onSelectRun(row);
                  }
                }}
              >
                <path d={d} fill="none" stroke={color} strokeWidth={2.2} />
                <circle cx={mapX(activeStepIdx)} cy={mapY(ranks[activeStepIdx])} r={4.2} fill={color} />
                <text x={w - pad.r + 8} y={labelY} fontSize={12} fontWeight={600} fill={color}>
                  {row.preset}
                </text>
              </g>
            );
          })}
        </svg>

        <div className="scrub-bar">
          <span style={{ fontSize: 12.5, color: 'var(--muted)' }}>
            {t(lang, 'stepLabel')} {activeStep}
          </span>
          <input
            type="range"
            min={0}
            max={Math.max(0, steps.length - 1)}
            value={activeStepIdx}
            onChange={(e) => setStepIdx(Number(e.target.value))}
            aria-label="Rank trajectory step"
          />
        </div>
      </div>

      {/* Full Leaderboard Table */}
      <div className="table-wrap">
        <table className="ed-table">
          <thead>
            <tr>
              <th>{t(lang, 'rankWord')}</th>
              <th>{t(lang, 'modelWord')}</th>
              <th className="hide-mobile">{t(lang, 'familyWord')}</th>
              <th className="num">
                {metric === 'val_bpb'
                  ? t(lang, 'valBpb')
                  : metric === 'mqar_acc'
                    ? t(lang, 'mqarAcc')
                    : t(lang, 'inductionAcc')}
              </th>
              <th className="num hide-mobile">{t(lang, 'mqarAcc')}</th>
              <th className="num hide-mobile">{t(lang, 'inductionAcc')}</th>
              <th className="num hide-mobile">{t(lang, 'paramsActive')}</th>
              <th className="num hide-mobile">{t(lang, 'relErrWord')}</th>
              <th className="hide-mobile">{t(lang, 'admittedWord')}</th>
            </tr>
          </thead>
          <tbody>
            {ranked.map((row, idx) => {
              const fam = presets.get(row.preset)?.family ?? 'others';
              const tone = toneForFamily(fam, theme);
              const score = metricValueAtStep(row, metric, activeStep);
              const mqarStep = metricValueAtStep(row, 'mqar_acc', activeStep);
              const indStep = metricValueAtStep(row, 'induction_acc', activeStep);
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
                  <td className="mono" style={{ fontWeight: 700 }}>#{idx + 1}</td>
                  <td>
                    <strong>{presets.get(row.preset)?.title ?? row.preset}</strong>
                    <div className="mono" style={{ fontSize: 12, color: 'var(--muted)' }}>{row.preset}</div>
                  </td>
                  <td className="hide-mobile">
                    <span className="family-tag" style={{ background: tone.soft, color: tone.ink }}>
                      {familyLabel(fam, lang)}
                    </span>
                  </td>
                  <td className="num mono" style={{ fontWeight: 600 }}>{formatScore(score)}</td>
                  <td className="num mono hide-mobile">{fmtPct(mqarStep, 1)}</td>
                  <td className="num mono hide-mobile">{fmtPct(indStep, 1)}</td>
                  <td className="num hide-mobile">{fmtCount(row.params_active)}</td>
                  <td className="num mono hide-mobile">{fmtPct(row.rel_flops_err, 2)}</td>
                  <td className="hide-mobile">
                    <span className={`status-badge ${row.admitted ? 'ok' : 'warn'}`}>
                      {row.admitted ? t(lang, 'admittedLabel') : t(lang, 'checkLabel')}
                    </span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
};
