import React, { useMemo, useState } from 'react';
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
import { CURVE_REPLAY_PALETTE_DARK, CURVE_REPLAY_PALETTE_LIGHT, toneForFamily } from '../lib/palette';
import {
  extractCi95,
  extractMds6Scores,
  extractNoiseFloor,
  extractSeedStd,
  inferRunFamily,
  matchesTrack,
  resolveFairnessDisplay,
  TRACK_ORDER,
  trackLabel,
} from '../lib/tracks';
import {
  fmtBytes,
  fmtCount,
  fmtNum,
  fmtPct,
  fmtSigned,
  rankWithTies,
  type CurveMetric,
} from '../lib/math';
import { MAX_COMPARE } from '../lib/compare';
import { useStepReplay } from '../lib/useStepReplay';
import { TabList } from './TabList';
import { EpistemicBadge } from './EpistemicBadge';
import { TermTooltip } from './TermTooltip';
import { Constellation } from './Constellation';
import { LearningChart } from './LearningChart';
import { FamilyTradeoffChart } from './FamilyTradeoffChart';
import { CoreBreakdownPanel } from './CoreBreakdownPanel';

export type BenchmarksSubView = 'leaderboard' | 'results' | 'pareto' | 'optimizers' | 'core';
type RankMetric = 'val_bpb' | 'mqar_acc' | 'induction_acc';
type SortKey = 'rank' | 'preset' | 'family' | 'admitted' | 'val_bpb' | 'mqar_acc' | 'induction_acc' | 'params_active' | 'rel_flops_err' | 'mds6';

interface BenchmarksWorkspaceProps {
  runs: IsoFlopRow[];
  baseline?: IsoFlopRow;
  presets: Map<string, PresetRecord>;
  optimizers: OptimizerRow[];
  parity: ParityRow[];
  precision?: Record<string, unknown>;
  activeFamily: string;
  initialSubView?: string;
  initialRunId?: string | null;
  pinned: string[];
  lang: Lang;
  theme: Theme;
  onPinPreset: (name: string) => void;
  onOpenDossier: (presetName: string) => void;
  onSelectFamily?: (family: string) => void;
  onResetFamily: () => void;
  onSubChange?: (sub: string) => void;
}

export const BenchmarksWorkspace: React.FC<BenchmarksWorkspaceProps> = ({
  runs,
  baseline,
  presets,
  optimizers,
  parity,
  activeFamily,
  initialSubView,
  initialRunId,
  pinned,
  lang,
  theme,
  onPinPreset,
  onOpenDossier,
  onSelectFamily,
  onResetFamily,
  onSubChange,
}) => {
  const resolveInitialSub = (s?: string): BenchmarksSubView => {
    if (s === 'leaderboard') return 'leaderboard';
    if (s === 'pareto') return 'pareto';
    if (s === 'optimizers' || s === 'parity') return 'optimizers';
    if (s === 'core' || s === 'mds6') return 'core';
    if (s === 'results') return 'results';
    return 'leaderboard';
  };

  const [subView, setSubView] = useState<BenchmarksSubView>(() => resolveInitialSub(initialSubView));
  const [track, setTrack] = useState<TrackId>('all');
  const [metric, setMetric] = useState<RankMetric>('val_bpb');
  const [sortKey, setSortKey] = useState<SortKey>('rank');
  const [sortAsc, setSortAsc] = useState(true);
  const [replayMode, setReplayMode] = useState<'final' | 'replay'>('final');
  const [curveMode, setCurveMode] = useState<'all' | 'delta' | 'vs_dense'>('all');
  const [curveMetric, setCurveMetric] = useState<CurveMetric>('val_bpb');
  const [focusedPreset, setFocusedPreset] = useState<string | null>(initialRunId ?? null);
  const [comparePreset, setComparePreset] = useState<string>(() => initialRunId ?? '');

  React.useEffect(() => {
    if (initialSubView) setSubView(resolveInitialSub(initialSubView));
  }, [initialSubView]);

  const pool = useMemo(
    () =>
      runs.filter((r) => {
        if (activeFamily !== 'all' && inferRunFamily(r, presets) !== activeFamily) return false;
        if (!matchesTrack(r, track, presets)) return false;
        return true;
      }),
    [runs, activeFamily, track, presets],
  );

  const steps = useMemo(() => {
    const first = runs.find((r) => r.learning_curve?.length);
    return first ? first.learning_curve.map((p) => p.step) : [1];
  }, [runs]);

  const { activeStepIdx, setStepIdx, playing, setPlaying } = useStepReplay(
    steps.length,
    820,
    replayMode === 'replay',
  );
  const activeStep = steps[replayMode === 'final' ? steps.length - 1 : activeStepIdx] ?? 1;

  const ranked = useMemo(() => rankWithTies(pool, metric, activeStep), [pool, metric, activeStep]);

  const sortedRows = useMemo(() => {
    if (sortKey === 'rank') return sortAsc ? ranked : [...ranked].reverse();
    return [...ranked].sort((a, b) => {
      let cmp = 0;
      if (sortKey === 'preset') cmp = a.run.preset.localeCompare(b.run.preset);
      else if (sortKey === 'family') cmp = inferRunFamily(a.run, presets).localeCompare(inferRunFamily(b.run, presets));
      else if (sortKey === 'admitted') {
        const ord = { admitted: 0, provisional: 1, disqualified: 2 };
        cmp = ord[resolveFairnessDisplay(a.run, lang).status] - ord[resolveFairnessDisplay(b.run, lang).status];
      } else if (sortKey === 'mds6') {
        cmp = (extractMds6Scores(b.run.mds6)?.composite ?? -1) - (extractMds6Scores(a.run.mds6)?.composite ?? -1);
      } else {
        const av = Number(a.run[sortKey] ?? 0);
        const bv = Number(b.run[sortKey] ?? 0);
        cmp = av - bv;
      }
      return sortAsc ? cmp : -cmp;
    });
  }, [ranked, sortKey, sortAsc, presets, lang]);

  const kpis = useMemo(() => {
    const protocolValid = pool.filter((r) => resolveFairnessDisplay(r, lang).protocolValid).length;
    const bestBpbRow = [...pool].sort((a, b) => a.val_bpb - b.val_bpb)[0];
    const bestMqarRow = [...pool].sort((a, b) => b.mqar_acc - a.mqar_acc)[0];
    const denseBpb = baseline?.val_bpb ?? bestBpbRow?.val_bpb ?? 0;
    return {
      total: pool.length,
      protocolValid,
      bestBpbRow,
      bestMqarRow,
      deltaBestBpb: bestBpbRow ? bestBpbRow.val_bpb - denseBpb : 0,
    };
  }, [pool, baseline, lang]);

  const curveColorMap = useMemo(() => {
    const pal = theme === 'dark' ? CURVE_REPLAY_PALETTE_DARK : CURVE_REPLAY_PALETTE_LIGHT;
    const map = new Map<string, string>();
    pool.forEach((r, idx) => {
      map.set(r.preset, pal[idx % pal.length]!);
    });
    return map;
  }, [pool, theme]);

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) setSortAsc((v) => !v);
    else {
      setSortKey(key);
      setSortAsc(key === 'rank' || key === 'val_bpb' || key === 'rel_flops_err' || key === 'preset');
    }
  };

  const sortArrow = (key: SortKey) => (sortKey === key ? (sortAsc ? ' ↑' : ' ↓') : '');
  const ariaSort = (key: SortKey): 'ascending' | 'descending' | 'none' =>
    sortKey !== key ? 'none' : sortAsc ? 'ascending' : 'descending';

  return (
    <section className="section-block">
      <div className="section-head">
        <div>
          <div className="section-eyebrow">01 / {lang === 'zh' ? '等算力基准与排行榜' : 'Compute-Matched Benchmarks & Rankings'}</div>
          <h1>{lang === 'zh' ? 'T0-v2 等算力对比与多维评测' : 'T0-v2 Compute-Matched Benchmarks'}</h1>
          <p className="section-desc">
            {lang === 'zh'
              ? '所有候选在 Dense GQA 算力锚点 ±1% 预检 / ±2% 累计误差内训练，严格区分协议合规性与统计显著性。'
              : 'Every candidate is calibrated within ±1% preflight and ±2% cumulative FLOPs of Dense GQA, separating protocol validity from statistical significance.'}
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
          <EpistemicBadge kind="measured" lang={lang} detail={lang === 'zh' ? 'd=32 · 60 步 · 3× CRN' : 'd=32 · 60 steps · 3× CRN'} />
          {activeFamily !== 'all' && (
            <button type="button" className="btn btn-sm" onClick={onResetFamily}>
              {familyLabel(activeFamily, lang)} ×
            </button>
          )}
        </div>
      </div>

      {/* KPI Strip */}
      <div className="kpi-strip">
        <div className="kpi-card">
          <div className="kpi-label">
            <TermTooltip term="isoflop" lang={lang}>{lang === 'zh' ? '等算力对齐运行' : 'Aligned Runs'}</TermTooltip>
          </div>
          <div className="kpi-value">{kpis.total}</div>
          <div className="kpi-meta">{kpis.protocolValid}/{kpis.total} {lang === 'zh' ? '满足协议合规' : 'protocol valid'}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">
            <TermTooltip term="bpb" lang={lang}>{lang === 'zh' ? '最优验证 BPB' : 'Best Val BPB'}</TermTooltip>
          </div>
          <div className="kpi-value">{kpis.bestBpbRow ? fmtNum(kpis.bestBpbRow.val_bpb, 4) : '—'}</div>
          <div className="kpi-meta mono">
            {kpis.bestBpbRow?.preset ?? '—'} ({fmtSigned(kpis.deltaBestBpb, 4)})
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">
            <TermTooltip term="mds6" lang={lang}>{lang === 'zh' ? '最高 MQAR 召回' : 'Top MQAR Recall'}</TermTooltip>
          </div>
          <div className="kpi-value">{kpis.bestMqarRow ? fmtPct(kpis.bestMqarRow.mqar_acc, 1) : '—'}</div>
          <div className="kpi-meta mono">{kpis.bestMqarRow?.preset ?? '—'}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">
            <TermTooltip term="pion" lang={lang} align="right">{lang === 'zh' ? '优化器 / 一致性检查' : 'Optimizers / Parity'}</TermTooltip>
          </div>
          <div className="kpi-value">{optimizers.length} / {parity.length}</div>
          <div className="kpi-meta">{lang === 'zh' ? '同构基线几何对照 + 因果误差审校' : 'Isomorphic LR sweep + chunkwise parity'}</div>
        </div>
      </div>

      {/* Sub-view switcher + Track Filter */}
      <div className="sub-toolbar">
        <TabList
          ariaLabel="Benchmarks Subviews"
          value={subView}
          onChange={(next) => {
            setSubView(next);
            onSubChange?.(next);
          }}
          options={[
            { id: 'leaderboard', label: lang === 'zh' ? '综合排行榜' : 'Leaderboard', count: pool.length },
            { id: 'results', label: lang === 'zh' ? '学习曲线' : 'Learning Curves' },
            { id: 'pareto', label: lang === 'zh' ? '家族帕累托' : 'Family Pareto' },
            { id: 'optimizers', label: lang === 'zh' ? '优化器与一致性' : 'Optimizers & Parity', count: optimizers.length },
            { id: 'core', label: 'CORE-22 & MDS-6' },
          ]}
        />

        <div className="seg-group" role="group" aria-label={t(lang, 'trackFilterLabel')}>
          {TRACK_ORDER.map((tr) => (
            <button
              key={tr}
              type="button"
              className={track === tr ? 'active' : undefined}
              onClick={() => setTrack(tr)}
            >
              {trackLabel(tr, lang)}
            </button>
          ))}
        </div>
      </div>

      {subView === 'leaderboard' && (
        <div className="card">
          <div className="card-head">
            <div>
              <h2 className="card-title">{lang === 'zh' ? '等算力综合排行榜' : 'Compute-Matched Leaderboard'}</h2>
              <p className="card-sub">
                {lang === 'zh'
                  ? `检查点步数 ${activeStep} · 点击任意行打开架构档案，或固定到对比栏。`
                  : `Step ${activeStep} · Click any row to open Architecture Dossier or pin to Compare Dock.`}
              </p>
            </div>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
              <TabList
                ariaLabel="Ranking metric"
                value={metric}
                onChange={setMetric}
                options={[
                  { id: 'val_bpb', label: t(lang, 'valBpb') },
                  { id: 'mqar_acc', label: t(lang, 'mqarAcc') },
                  { id: 'induction_acc', label: t(lang, 'inductionAcc') },
                ]}
              />
              <TabList
                ariaLabel="Replay mode"
                value={replayMode}
                onChange={setReplayMode}
                options={[
                  { id: 'final', label: t(lang, 'modeFinal') },
                  { id: 'replay', label: t(lang, 'modeReplay') },
                ]}
              />
            </div>
          </div>

          {replayMode === 'replay' && (
            <div className="surface-inset" style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 12 }}>
              <button type="button" className="btn btn-sm" onClick={() => setPlaying((p) => !p)}>
                {playing ? t(lang, 'pauseLabel') : t(lang, 'playLabel')}
              </button>
              <input
                type="range"
                min={0}
                max={Math.max(0, steps.length - 1)}
                value={activeStepIdx}
                onChange={(e) => {
                  setPlaying(false);
                  setStepIdx(Number(e.target.value));
                }}
                style={{ flex: 1 }}
                aria-label={t(lang, 'stepLabel')}
              />
              <span className="mono" style={{ fontSize: 12.5 }}>{t(lang, 'stepLabel')} {activeStep}</span>
            </div>
          )}

          <div className="table-wrap">
            <table className="ed-table">
              <thead>
                <tr>
                  <th aria-sort={ariaSort('preset')}>
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('preset')}>
                      {t(lang, 'modelWord')}{sortArrow('preset')}
                    </button>
                  </th>
                  <th className="num" aria-sort={ariaSort('rank')}>
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('rank')}>
                      #{sortArrow('rank')}
                    </button>
                  </th>
                  <th aria-sort={ariaSort('family')}>
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('family')}>
                      {t(lang, 'familyWord')}{sortArrow('family')}
                    </button>
                  </th>
                  <th aria-sort={ariaSort('admitted')}>
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('admitted')}>
                      {lang === 'zh' ? '公平性 / 相对锚点' : 'Protocol / vs Anchor'}{sortArrow('admitted')}
                    </button>
                  </th>
                  <th className="num" aria-sort={ariaSort('val_bpb')}>
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('val_bpb')}>
                      {t(lang, 'valBpb')}{sortArrow('val_bpb')}
                    </button>
                  </th>
                  <th className="num" aria-sort={ariaSort('mqar_acc')}>
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('mqar_acc')}>
                      {t(lang, 'mqarAcc')}{sortArrow('mqar_acc')}
                    </button>
                  </th>
                  <th className="num" aria-sort={ariaSort('mds6')}>
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('mds6')}>
                      MDS-6{sortArrow('mds6')}
                    </button>
                  </th>
                  <th className="num" aria-sort={ariaSort('params_active')}>
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('params_active')}>
                      {t(lang, 'paramsActive')}{sortArrow('params_active')}
                    </button>
                  </th>
                  <th className="num">{t(lang, 'kvPerTok')}</th>
                  <th className="num" aria-sort={ariaSort('rel_flops_err')}>
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('rel_flops_err')}>
                      {t(lang, 'relErrWord')}{sortArrow('rel_flops_err')}
                    </button>
                  </th>
                  <th>{lang === 'zh' ? '对比' : 'Compare'}</th>
                </tr>
              </thead>
              <tbody>
                {sortedRows.map(({ run, rank, score }) => {
                  const fam = inferRunFamily(run, presets);
                  const fair = resolveFairnessDisplay(run, lang);
                  const mds = extractMds6Scores(run.mds6);
                  const bpbStd = extractSeedStd(run, 'val_bpb');
                  const ci = extractCi95(run, 'delta_val_bpb');
                  const nf = extractNoiseFloor(run);
                  const isPinned = pinned.includes(run.preset);
                  const bpbAtStep = metric === 'val_bpb' ? score : run.val_bpb;
                  const mqarAtStep = metric === 'mqar_acc' ? score : run.mqar_acc;
                  return (
                    <tr
                      key={run.preset}
                      className={`row-click ${focusedPreset === run.preset ? 'row-selected' : ''}`}
                      onClick={(e) => {
                        if ((e.target as HTMLElement).closest('button, a, select, input')) return;
                        onOpenDossier(run.preset);
                      }}
                    >
                      <td>
                        <div style={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
                          <button
                            type="button"
                            className="row-anchor-btn mono"
                            onClick={() => onOpenDossier(run.preset)}
                          >
                            {run.preset}
                          </button>
                          {ci && (
                            <span className="mono" style={{ fontSize: 11, color: 'var(--muted)' }}>
                              Δ95% [{fmtNum(ci.low, 3)}, {fmtNum(ci.high, 3)}]
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="num mono" style={{ fontWeight: 700 }}>{rank}</td>
                      <td>
                        <span className="legend-dot" style={{ background: toneForFamily(fam, theme), marginRight: 6 }} />
                        {familyLabel(fam, lang)}
                      </td>
                      <td>
                        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                          <span className={`status-badge ${fair.tone}`} title={fair.tooltip}>
                            {fair.label}
                          </span>
                          <span className={`status-badge ${fair.vsAnchorTone}`} title={fair.tooltip}>
                            {fair.vsAnchorLabel}
                          </span>
                          {nf.above === false && fair.vsAnchor !== 'equivalent' && (
                            <span className="status-badge warn">{t(lang, 'withinNoiseLabel')}</span>
                          )}
                        </div>
                      </td>
                      <td className="num mono">
                        {fmtNum(bpbAtStep, 4)}
                        {bpbStd !== null && (
                          <div style={{ fontSize: 11, color: 'var(--muted)' }}>±{fmtNum(bpbStd, 4)}</div>
                        )}
                      </td>
                      <td className="num mono">{fmtPct(mqarAtStep, 1)}</td>
                      <td className="num mono">{mds?.composite !== null && mds?.composite !== undefined ? fmtNum(mds.composite, 3) : '—'}</td>
                      <td className="num mono">{fmtCount(run.params_active)}</td>
                      <td className="num mono">{fmtBytes(run.kv_or_state_bytes_per_token)}</td>
                      <td className="num mono">{fmtPct(run.rel_flops_err, 2)}</td>
                      <td onClick={(e) => e.stopPropagation()}>
                        <button
                          type="button"
                          className={`btn btn-sm ${isPinned ? 'btn-primary' : ''}`}
                          disabled={!isPinned && pinned.length >= MAX_COMPARE}
                          title={!isPinned && pinned.length >= MAX_COMPARE ? (lang === 'zh' ? `最多固定 ${MAX_COMPARE} 个对比` : `Max ${MAX_COMPARE} pinned`) : undefined}
                          onClick={() => onPinPreset(run.preset)}
                        >
                          {isPinned ? (lang === 'zh' ? '✓ 已固定' : '✓ Pinned') : (lang === 'zh' ? '+ 对比' : '+ Pin')}
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            {sortedRows.length === 0 && (
              <div className="empty-state">
                {t(lang, 'noResults')}{' '}
                {activeFamily !== 'all' && (
                  <button type="button" className="btn btn-sm" onClick={onResetFamily} style={{ marginLeft: 8 }}>
                    {t(lang, 'resetFilter')}
                  </button>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {subView === 'results' && (
        <div className="two-col">
          <div className="card">
            <div className="card-head">
              <div>
                <h2 className="card-title">{lang === 'zh' ? 'IsoFLOP 训练轨迹' : 'IsoFLOP Training Trajectories'}</h2>
                <p className="card-sub">{lang === 'zh' ? '悬停任意步数查看对照数值，点击曲线打开详情。' : 'Hover steps to inspect checkpoint values or click a trajectory.'}</p>
              </div>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
                <TabList
                  ariaLabel="Curve mode"
                  value={curveMode}
                  onChange={(m) => {
                    setCurveMode(m);
                    if (m === 'vs_dense' && !comparePreset) {
                      const firstCand = pool.find((r) => r.preset !== 'dense_gqa');
                      if (firstCand) setComparePreset(firstCand.preset);
                    }
                  }}
                  options={[
                    { id: 'all', label: t(lang, 'viewAll') },
                    { id: 'delta', label: t(lang, 'viewDelta') },
                    { id: 'vs_dense', label: t(lang, 'viewVsDense') },
                  ]}
                />
                {curveMode === 'vs_dense' && (
                  <select
                    aria-label={lang === 'zh' ? '选择对比候选' : 'Candidate vs Dense GQA'}
                    value={comparePreset || focusedPreset || pool.find((r) => r.preset !== 'dense_gqa')?.preset || ''}
                    onChange={(e) => setComparePreset(e.target.value)}
                  >
                    {pool
                      .filter((r) => r.preset !== 'dense_gqa')
                      .map((r) => (
                        <option key={r.preset} value={r.preset}>{r.preset}</option>
                      ))}
                  </select>
                )}
                <TabList
                  ariaLabel="Curve metric"
                  value={curveMetric}
                  onChange={setCurveMetric}
                  options={[
                    { id: 'val_bpb', label: t(lang, 'valBpb') },
                    { id: 'mqar_acc', label: t(lang, 'mqarAcc') },
                  ]}
                />
              </div>
            </div>
            <LearningChart
              runs={
                curveMode === 'vs_dense'
                  ? pool.filter(
                      (r) =>
                        r.preset === 'dense_gqa' ||
                        r.preset === (focusedPreset && focusedPreset !== 'dense_gqa' ? focusedPreset : comparePreset || pool.find((x) => x.preset !== 'dense_gqa')?.preset),
                    )
                  : pool.slice(0, 14)
              }
              baseline={baseline}
              metric={curveMetric}
              cursorStep={steps[steps.length - 1] ?? 1}
              colorMap={curveColorMap}
              focusedPreset={focusedPreset}
              deltaMode={curveMode === 'delta'}
              lang={lang}
              onHoverPreset={setFocusedPreset}
              onSelectRun={(r) => onOpenDossier(r.preset)}
            />
          </div>

          <Constellation
            runs={pool}
            presets={presets}
            lang={lang}
            theme={theme}
            activeFamily={activeFamily}
            onSelectFamily={onSelectFamily}
            onPinPreset={onPinPreset}
            onSelectPreset={onOpenDossier}
          />
        </div>
      )}

      {subView === 'pareto' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <Constellation
            runs={pool}
            presets={presets}
            lang={lang}
            theme={theme}
            activeFamily={activeFamily}
            onSelectFamily={onSelectFamily}
            onPinPreset={onPinPreset}
            onSelectPreset={onOpenDossier}
          />
          <FamilyTradeoffChart
            runs={pool}
            presets={presets}
            optimizers={optimizers}
            lang={lang}
            theme={theme}
            onSelectRun={(r) => onOpenDossier(r.preset)}
          />
        </div>
      )}

      {subView === 'optimizers' && (
        <div className="two-col">
          <div className="card">
            <div className="card-head">
              <div>
                <h2 className="card-title">{t(lang, 'optimTitle')}</h2>
                <p className="card-sub">{t(lang, 'optimSub')}</p>
              </div>
              <EpistemicBadge kind="measured" lang={lang} />
            </div>
            <div className="table-wrap">
              <table className="ed-table">
                <thead>
                  <tr>
                    <th>{lang === 'zh' ? '优化器' : 'Optimizer'}</th>
                    <th>{t(lang, 'statusWord')}</th>
                    <th className="num">{t(lang, 'valBpb')}</th>
                    <th className="num">ΔBPB</th>
                    <th className="num">{lang === 'zh' ? '更新/权重 RMS' : 'Upd/Wt RMS'}</th>
                    <th className="num">{lang === 'zh' ? '有效秩' : 'Eff. Rank'}</th>
                    <th className="num">{lang === 'zh' ? '步算力开销' : 'Step FLOPs %'}</th>
                  </tr>
                </thead>
                <tbody>
                  {optimizers.map((opt) => {
                    const f = opt.fairness;
                    const optDisp = f
                      ? resolveFairnessDisplay({ admitted: Boolean(opt.admitted), fairness: f }, lang)
                      : null;
                    const badgeTone = f?.admitted ? 'ok' : f?.vs_anchor === 'inferior' ? 'err' : f && !f.protocol_valid ? 'err' : 'warn';
                    return (
                      <tr key={opt.optimizer}>
                        <td className="mono" style={{ fontWeight: 600 }}>{opt.optimizer}</td>
                        <td>
                          <span className={`status-badge ${badgeTone}`} title={optDisp?.tooltip}>
                            {optDisp ? (optDisp.isAnchor ? optDisp.vsAnchorLabel : optDisp.rawBadge === 'ADMITTED' ? t(lang, 'admittedLabel') : optDisp.vsAnchorLabel) : opt.admitted ? t(lang, 'admittedLabel') : t(lang, 'checkLabel')}
                          </span>
                        </td>
                        <td className="num mono">{fmtNum(opt.val_bpb, 4)}</td>
                        <td className="num mono">{opt.delta_val_bpb !== undefined ? fmtSigned(opt.delta_val_bpb, 4) : '—'}</td>
                        <td className="num mono">{fmtNum(opt.update_to_weight_rms, 4)}</td>
                        <td className="num mono">{fmtNum(opt.effective_rank, 1)}</td>
                        <td className="num mono">
                          {opt.optimizer_step_flops_overhead_pct !== undefined
                            ? fmtPct(opt.optimizer_step_flops_overhead_pct / 100, 2)
                            : '—'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="card">
            <div className="card-head">
              <div>
                <h2 className="card-title">{t(lang, 'parityHealthTitle')}</h2>
                <p className="card-sub">{t(lang, 'parityHealthSub')}</p>
              </div>
              <EpistemicBadge kind="measured" lang={lang} />
            </div>
            <div className="table-wrap">
              <table className="ed-table">
                <thead>
                  <tr>
                    <th>{t(lang, 'modelWord')}</th>
                    <th>{t(lang, 'statusWord')}</th>
                    <th className="num">{lang === 'zh' ? '最大绝对误差' : 'Max Abs Diff'}</th>
                    <th className="num">{lang === 'zh' ? '余弦相似度' : 'Cosine Sim'}</th>
                    <th className="num">{lang === 'zh' ? 'Top-1 翻转率' : 'Top-1 Flip Rate'}</th>
                  </tr>
                </thead>
                <tbody>
                  {parity.map((p) => {
                    const fp = p.chunk_vs_recurrent;
                    return (
                      <tr key={p.preset}>
                        <td className="mono">{p.preset}</td>
                        <td>
                          <span className={`status-badge ${fp?.passed ? 'ok' : fp?.skipped ? 'info' : 'err'}`}>
                            {fp?.passed ? t(lang, 'passLabel') : fp?.skipped ? t(lang, 'skippedLabel') : t(lang, 'driftLabel')}
                          </span>
                        </td>
                        <td className="num mono">{fp?.max_abs_diff !== undefined ? fmtNum(fp.max_abs_diff, 6) : '—'}</td>
                        <td className="num mono">{fp?.cosine_sim !== undefined ? fmtNum(fp.cosine_sim, 5) : '—'}</td>
                        <td className="num mono">{fp?.top1_flip_rate !== undefined ? fmtPct(fp.top1_flip_rate, 2) : '—'}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {subView === 'core' && (
        <CoreBreakdownPanel runs={runs} presets={presets} lang={lang} theme={theme} defaultOpen />
      )}
    </section>
  );
};
