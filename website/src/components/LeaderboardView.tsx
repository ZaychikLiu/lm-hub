import { useStepReplay } from '../lib/useStepReplay';
import { useElementWidth } from '../lib/useElementWidth';
import React, { useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { IsoFlopRow, Lang, PresetRecord, Theme, TrackId } from '../lib/types';
import { familyLabel, t } from '../lib/i18n';
import {
  extractMds6Scores,
  extractNoiseFloor,
  extractSeedStd,
  inferRunFamily,
  matchesTrack,
  resolveFairnessDisplay,
  TRACK_ORDER,
  trackLabel,
} from '../lib/tracks';
import { shadeHex, toneForFamily } from '../lib/palette';
import {
  fmtBytes,
  fmtCount,
  fmtNum,
  fmtPct,
  metricValueAtStep,
  rankWithTies,
} from '../lib/math';
import { CoreBreakdownPanel } from './CoreBreakdownPanel';

interface LeaderboardViewProps {
  runs: IsoFlopRow[];
  presets: Map<string, PresetRecord>;
  activeFamily: string;
  lang: Lang;
  theme: Theme;
  onSelectRun: (run: IsoFlopRow) => void;
  onOpenDrawer: (presetName: string) => void;
  onCompareRun: (presetName: string) => void;
  onResetFamily: () => void;
}

type RankMetric = 'val_bpb' | 'mqar_acc' | 'induction_acc';
type SortKey = 'preset' | 'family' | 'admitted' | 'fairness' | 'mds6' | 'rank' | 'val_bpb' | 'mqar_acc' | 'induction_acc' | 'params_active' | 'rel_flops_err';

export const LeaderboardView: React.FC<LeaderboardViewProps> = ({
  runs,
  presets,
  activeFamily,
  lang,
  theme,
  onSelectRun,
  onOpenDrawer,
  onCompareRun,
  onResetFamily,
}) => {
  const [track, setTrack] = useState<TrackId>('all');
  const [metric, setMetric] = useState<RankMetric>('val_bpb');
  const [replayMode, setReplayMode] = useState<'final' | 'replay'>('final');
  const [raceTopN, setRaceTopN] = useState<8 | 12>(8);
  const [hoveredLine, setHoveredLine] = useState<string | null>(null);
  const [sortKey, setSortKey] = useState<SortKey>('rank');
  const [sortAsc, setSortAsc] = useState(true);

  const [chartWrapRef, chartWidth] = useElementWidth<HTMLDivElement>(780);
  const rowRefs = useRef<Map<string, HTMLTableRowElement>>(new Map());
  const prevTopRef = useRef<Map<string, number>>(new Map());



  const steps = useMemo(() => {
    const first = runs.find((r) => r.learning_curve?.length);
    return first ? first.learning_curve.map((p) => p.step) : [1];
  }, [runs]);

  const { stepIdx, setStepIdx, activeStepIdx, playing, setPlaying } = useStepReplay(steps.length, 820, replayMode === 'replay');
  const effectiveIdx = replayMode === 'final' ? steps.length - 1 : activeStepIdx;
  const activeStep = steps[effectiveIdx] ?? 1;

  const pool = useMemo(
    () =>
      runs.filter((r) => {
        if (activeFamily !== 'all' && inferRunFamily(r, presets) !== activeFamily) return false;
        if (!matchesTrack(r, track, presets)) return false;
        return true;
      }),
    [runs, activeFamily, track, presets],
  );

  const ranked = useMemo(() => rankWithTies(pool, metric, activeStep), [pool, metric, activeStep]);

  const sortedTableRows = useMemo(() => {
    if (sortKey === 'rank') {
      return sortAsc ? ranked : [...ranked].reverse();
    }
    const statusOrder: Record<'admitted' | 'provisional' | 'disqualified', number> = {
      admitted: 0,
      provisional: 1,
      disqualified: 2,
    };
    return [...ranked].sort((a, b) => {
      if (sortKey === 'fairness' || sortKey === 'admitted') {
        const fa = statusOrder[resolveFairnessDisplay(a.run, lang).status];
        const fb = statusOrder[resolveFairnessDisplay(b.run, lang).status];
        const diff = fa - fb;
        if (diff !== 0) return sortAsc ? diff : -diff;
        return a.rank - b.rank;
      }
      if (sortKey === 'mds6') {
        const ma = extractMds6Scores(a.run.mds6)?.composite ?? -1;
        const mb = extractMds6Scores(b.run.mds6)?.composite ?? -1;
        return sortAsc ? ma - mb : mb - ma;
      }
      if (sortKey === 'preset' || sortKey === 'family') {
        const value = (r: IsoFlopRow) => sortKey === 'preset' ? (presets.get(r.preset)?.title ?? r.preset) : inferRunFamily(r, presets);
        const order = value(a.run).localeCompare(value(b.run));
        return sortAsc ? order : -order;
      }
      const valA =
        sortKey === 'params_active'
          ? a.run.params_active
          : sortKey === 'rel_flops_err'
            ? a.run.rel_flops_err
            : metricValueAtStep(a.run, sortKey, activeStep);
      const valB =
        sortKey === 'params_active'
          ? b.run.params_active
          : sortKey === 'rel_flops_err'
            ? b.run.rel_flops_err
            : metricValueAtStep(b.run, sortKey, activeStep);
      return sortAsc ? valA - valB : valB - valA;
    });
  }, [ranked, sortKey, sortAsc, activeStep, presets, lang]);

  // FLIP animation on step changes in replay mode
  useLayoutEffect(() => {
    const nextTop = new Map<string, number>();
    for (const [id, el] of rowRefs.current.entries()) {
      nextTop.set(id, el.getBoundingClientRect().top);
    }
    const reduced =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    if (!reduced && replayMode === 'replay' && prevTopRef.current.size) {
      for (const [id, el] of rowRefs.current.entries()) {
        const prev = prevTopRef.current.get(id);
        const cur = nextTop.get(id);
        if (prev !== undefined && cur !== undefined) {
          const dy = prev - cur;
          if (Math.abs(dy) > 1 && typeof el.animate === 'function') {
            el.animate(
              [{ transform: `translateY(${dy}px)` }, { transform: 'translateY(0)' }],
              { duration: 260, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' },
            );
          }
        }
      }
    }
    prevTopRef.current = nextTop;
  }, [sortedTableRows, replayMode]);

  const top3 = ranked.slice(0, 3);
  const topLines = ranked.slice(0, raceTopN);

  const raceData = useMemo(() => {
    return topLines.map((item, lineIdx) => {
      const ranks = steps.map((st) => {
        const atStep = rankWithTies(pool, metric, st);
        return atStep.find((x) => x.run.preset === item.run.preset)?.rank ?? 1;
      });
      const startRank = ranks[0] ?? 1;
      const curRank = ranks[effectiveIdx] ?? startRank;
      const rankDelta = startRank - curRank; // >0 means climbed places
      const fam = inferRunFamily(item.run, presets);
      const color = shadeHex(toneForFamily(fam, theme).ink, lineIdx, topLines.length);
      return { row: item.run, ranks, startRank, curRank, rankDelta, color };
    });
  }, [topLines, steps, pool, metric, presets, theme, effectiveIdx]);

  const w = Math.max(320, chartWidth);
  const narrow = w < 540;
  const maxRank = Math.max(4, ...raceData.flatMap((d) => d.ranks), Math.min(pool.length || raceTopN, raceTopN));
  const h = Math.max(230, 56 + maxRank * (narrow ? 19 : 22));
  const pad = { l: 38, r: narrow ? 116 : 196, t: 24, b: 34 };
  const mapX = (i: number) => pad.l + (i / Math.max(1, steps.length - 1)) * (w - pad.l - pad.r);
  const mapY = (rk: number) =>
    pad.t + ((Math.min(rk, maxRank) - 1) / Math.max(1, maxRank - 1)) * (h - pad.t - pad.b);

  const rightLabelY = useMemo(() => {
    const sorted = [...raceData].sort((a, b) => (a.ranks[effectiveIdx] ?? 1) - (b.ranks[effectiveIdx] ?? 1));
    const out = new Map<string, number>();
    let prevY = -Infinity;
    for (const item of sorted) {
      const rk = item.ranks[effectiveIdx] ?? 1;
      const desired = mapY(rk) + 4;
      const clamped = Math.max(desired, prevY + 14);
      out.set(item.row.preset, Math.min(h - pad.b + 4, clamped));
      prevY = clamped;
    }
    return out;
  }, [raceData, effectiveIdx, maxRank, h]);

  const formatScore = (val: number) =>
    metric === 'val_bpb' ? fmtNum(val, 3) : fmtPct(val, 1);

  const meritPct = (score: number): number => {
    if (!ranked.length) return 0;
    const scores = ranked.map((r) => r.score);
    const lo = Math.min(...scores);
    const hi = Math.max(...scores);
    const span = Math.max(1e-6, hi - lo);
    return metric === 'val_bpb' ? ((hi - score) / span) * 100 : ((score - lo) / span) * 100;
  };

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) setSortAsc((v) => !v);
    else {
      setSortKey(key);
      setSortAsc(key === 'rank' || key === 'val_bpb' || key === 'rel_flops_err' || key === 'fairness' || key === 'admitted');
    }
  };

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

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'center' }}>
          <div className="seg-group" role="tablist" aria-label={lang === 'zh' ? '榜单模式' : 'Leaderboard mode'}>
            <button
              type="button"
              role="tab"
              aria-selected={replayMode === 'final'}
              className={`seg-btn ${replayMode === 'final' ? 'active' : ''}`}
              onClick={() => {
                setPlaying(false);
                setReplayMode('final');
              }}
            >
              {t(lang, 'modeFinal')}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={replayMode === 'replay'}
              className={`seg-btn ${replayMode === 'replay' ? 'active' : ''}`}
              onClick={() => {
                setReplayMode('replay');
                if (stepIdx < 0) setStepIdx(0);
              }}
            >
              {t(lang, 'modeReplay')}
            </button>
          </div>

          <div className="seg-group" role="tablist" aria-label={lang === 'zh' ? '排序指标' : 'Ranking metric'}>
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
              onClick={() => setTrack(trk)}
            >
              {trackLabel(trk, lang)}
              <span className="pill-count">{count}</span>
            </button>
          );
        })}
      </div>

      {pool.length === 0 ? (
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
          <div className="podium-grid">
            {top3.map(({ run: row, rank, score }, idx) => {
              const fam = inferRunFamily(row, presets);
              const tone = toneForFamily(fam, theme);
              const fair = resolveFairnessDisplay(row, lang);
              const nf = extractNoiseFloor(row);
              const mds = extractMds6Scores(row.mds6);
              const std = extractSeedStd(row, metric);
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
                  <span className={`podium-rank r${Math.min(3, idx + 1)}`}>#{rank}</span>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                    <strong style={{ fontSize: 16, color: 'var(--ink-strong)' }}>
                      {presets.get(row.preset)?.title ?? row.preset}
                    </strong>
                    <span className="family-tag" style={{ background: tone.soft, color: tone.ink }}>
                      {familyLabel(fam, lang)}
                    </span>
                  </div>
                  <div className="mono" style={{ fontSize: 12.5, color: 'var(--muted)', margin: '4px 0 8px' }}>
                    {row.preset}
                  </div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5, marginBottom: 10 }}>
                    <span className={`status-badge ${fair.tone}`} title={fair.tooltip}>
                      {fair.label}
                    </span>
                    {nf.above !== null && (
                      <span className={`status-badge ${nf.above ? 'ok' : 'warn'}`}>
                        {nf.above ? t(lang, 'aboveNoiseLabel') : t(lang, 'withinNoiseLabel')}
                      </span>
                    )}
                    {mds?.composite !== null && mds?.composite !== undefined && (
                      <span className="status-badge info">
                        MDS-6 {fmtNum(mds.composite, 3)}
                      </span>
                    )}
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
                      <strong className="nowrap-num">
                        {formatScore(score)}
                        {std !== null && (
                          <small style={{ marginLeft: 4, fontWeight: 500, color: 'var(--muted)' }}>
                            ±{metric === 'val_bpb' ? fmtNum(std, 3) : fmtPct(std, 1)}
                          </small>
                        )}
                      </strong>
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

          <div className="card" style={{ marginBottom: 18 }} ref={chartWrapRef}>
            <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 8 }}>
              <strong style={{ fontSize: 14.5, color: 'var(--ink-strong)' }}>
                {t(lang, 'rankRaceTitle')} ({lang === 'zh' ? `前 ${topLines.length} 名` : `Top ${topLines.length}`})
              </strong>
              <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 8 }}>
                <div className="seg-group" role="group" aria-label={lang === 'zh' ? '轨迹线数量' : 'Trajectory lines count'}>
                  {([8, 12] as const).map((n) => (
                    <button
                      key={n}
                      type="button"
                      className={`seg-btn ${raceTopN === n ? 'active' : ''}`}
                      style={{ padding: '3px 9px', fontSize: 11.5 }}
                      onClick={() => setRaceTopN(n)}
                    >
                      {lang === 'zh' ? `前 ${n}` : `Top ${n}`}
                    </button>
                  ))}
                </div>
                <span className="mono" style={{ fontSize: 12.5, color: 'var(--muted)' }}>
                  {t(lang, 'stepLabel')} {activeStep}
                </span>
              </div>
            </div>

            {hoveredLine && (() => {
              const info = raceData.find((d) => d.row.preset === hoveredLine);
              if (!info) return null;
              const score = metricValueAtStep(info.row, metric, activeStep);
              const deltaTxt = info.rankDelta > 0 ? `↑+${info.rankDelta}` : info.rankDelta < 0 ? `↓${info.rankDelta}` : '—';
              return (
                <div className="rank-hover-strip mono">
                  <strong>{presets.get(info.row.preset)?.title ?? info.row.preset}</strong>
                  <span>#{info.startRank} → #{info.curRank} ({deltaTxt})</span>
                  <span>{metric}: {formatScore(score)}</span>
                </div>
              );
            })()}

            <svg
              viewBox={`0 0 ${w} ${h}`}
              style={{ width: '100%', height: 'auto', display: 'block' }}
              onMouseLeave={() => setHoveredLine(null)}
            >
              {[1, 4, 8, maxRank]
                .filter((rk, i, a) => rk <= maxRank && a.indexOf(rk) === i)
                .map((rk) => (
                  <g key={rk}>
                    <line x1={pad.l} y1={mapY(rk)} x2={w - pad.r} y2={mapY(rk)} stroke="var(--line)" strokeDasharray="3 4" />
                    <text x={pad.l - 8} y={mapY(rk) + 4} textAnchor="end" fontSize={11.5} fill="var(--muted)">
                      #{rk}
                    </text>
                  </g>
                ))}

              {steps.map((s, idx) => (
                <text
                  key={s}
                  x={mapX(idx)}
                  y={h - 10}
                  textAnchor="middle"
                  fontSize={11}
                  fill={idx === effectiveIdx ? 'var(--ink-strong)' : 'var(--muted)'}
                >
                  {s}
                </text>
              ))}

              <line
                x1={mapX(effectiveIdx)}
                y1={pad.t - 6}
                x2={mapX(effectiveIdx)}
                y2={h - pad.b + 4}
                stroke="var(--purple)"
                strokeDasharray="4 3"
              />

              {raceData.map(({ row, ranks, rankDelta, color }) => {
                const shownRanks = ranks.slice(0, effectiveIdx + 1);
                const d = shownRanks
                  .map((rk, i) => `${i === 0 ? 'M' : 'L'} ${mapX(i).toFixed(1)} ${mapY(rk).toFixed(1)}`)
                  .join(' ');
                const labelY = rightLabelY.get(row.preset) ?? mapY(ranks[effectiveIdx] ?? 1) + 4;
                const dim = hoveredLine !== null && hoveredLine !== row.preset;
                const deltaTag = rankDelta > 0 ? ` ↑+${rankDelta}` : rankDelta < 0 ? ` ↓${rankDelta}` : '';
                return (
                  <g
                    key={row.preset}
                    role="button"
                    tabIndex={0}
                    opacity={dim ? 0.18 : 1}
                    style={{ cursor: 'pointer', transition: 'opacity 140ms ease' }}
                    onMouseEnter={() => setHoveredLine(row.preset)}
                    onClick={() => onSelectRun(row)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        onSelectRun(row);
                      }
                    }}
                  >
                    <path d={d} fill="none" stroke={color} strokeWidth={hoveredLine === row.preset ? 3 : 2.1} />
                    <circle cx={mapX(effectiveIdx)} cy={mapY(ranks[effectiveIdx] ?? 1)} r={4.3} fill={color} />
                    <text x={w - pad.r + 8} y={labelY} fontSize={narrow ? 10.5 : 12} fontWeight={600} fill={color}>
                      #{ranks[effectiveIdx]} {row.preset}{deltaTag}
                    </text>
                  </g>
                );
              })}
            </svg>

            <div className="scrub-bar">
              {replayMode === 'replay' && (
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={() => {
                    if (!playing && effectiveIdx >= steps.length - 1) setStepIdx(0);
                    setPlaying((p) => !p);
                  }}
                >
                  {playing ? t(lang, 'pauseLabel') : t(lang, 'playLabel')}
                </button>
              )}
              <span style={{ fontSize: 12.5, color: 'var(--muted)' }}>
                {t(lang, 'stepLabel')} <strong className="mono">{activeStep}</strong>
              </span>
              <input
                type="range"
                min={0}
                max={Math.max(0, steps.length - 1)}
                value={effectiveIdx}
                onChange={(e) => {
                  setReplayMode('replay');
                  setPlaying(false);
                  setStepIdx(Number(e.target.value));
                }}
                aria-label={lang === 'zh' ? '排名轨迹检查点' : 'Rank trajectory step'}
              />
            </div>
          </div>

          <div className="table-wrap">
            <table className="ed-table">
              <thead>
                <tr>
                  <th>
                    <button type="button" className="sort-btn" onClick={() => toggleSort('rank')}>
                      {t(lang, 'rankWord')} {sortKey === 'rank' ? (sortAsc ? '↑' : '↓') : '↕'}
                    </button>
                  </th>
                  <th><button type="button" className="sort-btn" onClick={() => toggleSort('preset')}>{t(lang, 'modelWord')} {sortKey === 'preset' ? (sortAsc ? '↑' : '↓') : '↕'}</button></th>
                  <th className="hide-mobile"><button type="button" className="sort-btn" onClick={() => toggleSort('family')}>{t(lang, 'familyWord')} {sortKey === 'family' ? (sortAsc ? '↑' : '↓') : '↕'}</button></th>
                  <th className="num">
                    <button type="button" className="sort-btn" onClick={() => toggleSort(metric)}>
                      {metric === 'val_bpb'
                        ? t(lang, 'valBpb')
                        : metric === 'mqar_acc'
                          ? t(lang, 'mqarAcc')
                          : t(lang, 'inductionAcc')}
                      {sortKey === metric ? (sortAsc ? '↑' : '↓') : '↕'}
                    </button>
                  </th>
                  <th className="num hide-mobile">
                    <button type="button" className="sort-btn" onClick={() => toggleSort('mqar_acc')}>
                      {t(lang, 'mqarAcc')} {sortKey === 'mqar_acc' ? (sortAsc ? '↑' : '↓') : '↕'}
                    </button>
                  </th>
                  <th className="num hide-mobile">
                    <button type="button" className="sort-btn" onClick={() => toggleSort('induction_acc')}>
                      {t(lang, 'inductionAcc')} {sortKey === 'induction_acc' ? (sortAsc ? '↑' : '↓') : '↕'}
                    </button>
                  </th>
                  <th className="num hide-mobile">
                    <button type="button" className="sort-btn" onClick={() => toggleSort('mds6')}>
                      {t(lang, 'mds6Word')} {sortKey === 'mds6' ? (sortAsc ? '↑' : '↓') : '↕'}
                    </button>
                  </th>
                  <th className="num hide-mobile">
                    <button type="button" className="sort-btn" onClick={() => toggleSort('params_active')}>
                      {t(lang, 'paramsActive')} {sortKey === 'params_active' ? (sortAsc ? '↑' : '↓') : '↕'}
                    </button>
                  </th>
                  <th className="num hide-mobile">
                    <button type="button" className="sort-btn" onClick={() => toggleSort('rel_flops_err')}>
                      {t(lang, 'relErrWord')} {sortKey === 'rel_flops_err' ? (sortAsc ? '↑' : '↓') : '↕'}
                    </button>
                  </th>
                  <th><button type="button" className="sort-btn" onClick={() => toggleSort('fairness')}>{t(lang, 'fairnessWord')} {sortKey === 'fairness' ? (sortAsc ? '↑' : '↓') : '↕'}</button></th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {sortedTableRows.map(({ run: row, rank, score }) => {
                  const fam = inferRunFamily(row, presets);
                  const tone = toneForFamily(fam, theme);
                  const mqarStep = metricValueAtStep(row, 'mqar_acc', activeStep);
                  const indStep = metricValueAtStep(row, 'induction_acc', activeStep);
                  const alerts = row.health?.alerts ?? [];
                  const fair = resolveFairnessDisplay(row, lang);
                  const nf = extractNoiseFloor(row);
                  const mds = extractMds6Scores(row.mds6);
                  const std = extractSeedStd(row, metric);
                  return (
                    <tr
                      key={row.preset}
                      ref={(el) => {
                        if (el) rowRefs.current.set(row.preset, el);
                        else rowRefs.current.delete(row.preset);
                      }}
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
                      <td className="mono" style={{ fontWeight: 700 }}>#{rank}</td>
                      <td>
                        <strong>{presets.get(row.preset)?.title ?? row.preset}</strong>
                        <div className="mono" style={{ fontSize: 12, color: 'var(--muted)' }}>
                          {row.preset}
                          {row.effective_depth ? ` · ${lang === 'zh' ? '有效深度' : 'eff'} L=${row.effective_depth}` : ''}
                          {row.cost_basis === 'algorithmic_top_k' ? ` · ${lang === 'zh' ? '算法 top-k' : 'alg top-k'}` : ''}
                        </div>
                      </td>
                      <td className="hide-mobile">
                        <span className="family-tag" style={{ background: tone.soft, color: tone.ink }}>
                          {familyLabel(fam, lang)}
                        </span>
                      </td>
                      <td className="num mono" style={{ fontWeight: 650 }}>
                        <span>{formatScore(score)}</span>
                        {std !== null && (
                          <div style={{ fontSize: 11, fontWeight: 500, color: 'var(--muted)' }}>
                            ± {metric === 'val_bpb' ? fmtNum(std, 3) : fmtPct(std, 1)}
                          </div>
                        )}
                        <span className="merit-bar-track hide-mobile" aria-hidden="true">
                          <span
                            className="merit-bar-fill"
                            style={{ width: `${Math.max(4, meritPct(score)).toFixed(0)}%`, display: 'block' }}
                          />
                        </span>
                      </td>
                      <td className="num mono hide-mobile">{fmtPct(mqarStep, 1)}</td>
                      <td className="num mono hide-mobile">{fmtPct(indStep, 1)}</td>
                      <td className="num mono hide-mobile">
                        {mds?.composite !== null && mds?.composite !== undefined ? (
                          <div>
                            <div>{fmtNum(mds.composite, 3)}</div>
                            <div style={{ fontSize: 11, color: 'var(--muted)' }}>
                              {mds.aboveCount}/{mds.totalAxes} {lang === 'zh' ? '轴过噪' : 'above'}
                            </div>
                          </div>
                        ) : (
                          '—'
                        )}
                      </td>
                      <td className="num hide-mobile">{fmtCount(row.params_active)}</td>
                      <td className="num mono hide-mobile">{fmtPct(row.rel_flops_err, 2)}</td>
                      <td>
                        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                          <span className={`status-badge ${fair.tone}`} title={fair.tooltip}>
                            {fair.label}
                          </span>
                          {nf.above !== null && (
                            <span
                              className={`status-badge ${nf.above ? 'ok' : 'warn'}`}
                              title={nf.floor !== null ? `${lang === 'zh' ? '噪声基底' : 'noise_floor'}=${fmtNum(nf.floor, 3)}` : undefined}
                            >
                              {nf.above ? t(lang, 'aboveNoiseLabel') : t(lang, 'withinNoiseLabel')}
                            </span>
                          )}
                          {alerts.map((al) => (
                            <span key={al} className="status-badge warn" title={al}>
                              {al}
                            </span>
                          ))}
                        </div>
                      </td>
                      <td onClick={(e) => e.stopPropagation()} onKeyDown={(e) => e.stopPropagation()}>
                        <button
                          type="button"
                          className="btn-secondary"
                          style={{ padding: '4px 10px', fontSize: 12 }}
                          onClick={() => onCompareRun(row.preset)}
                        >
                          {t(lang, 'compareAction')}
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <CoreBreakdownPanel
            runs={pool}
            presets={presets}
            lang={lang}
            theme={theme}
          />
        </>
      )}
    </section>
  );
};
