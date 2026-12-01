import React, { useMemo, useState } from 'react';
import type { CoreTaskScore, IsoFlopRow, Lang, PresetRecord, Theme } from '../lib/types';
import { t } from '../lib/i18n';
import {
  buildSyntheticSmokeSample,
  CORE_22_CATALOG,
  isMds6Payload,
  parseCoreEvalPayload,
  parseMds6Payload,
  type CoreCategory,
  type ParsedCoreEval,
  type ParsedMds6Report,
} from '../lib/coreTasks';
import { extractMds6Scores, MDS6_AXES } from '../lib/tracks';
import { fmtNum } from '../lib/math';

interface CoreBreakdownPanelProps {
  runs: IsoFlopRow[];
  presets: Map<string, PresetRecord>;
  lang: Lang;
  theme: Theme;
}

type PanelView = 'spec' | 'pair' | 'matrix' | 'mds6';
type ScoreMode = 'centered' | 'raw';
type SortMode = 'category' | 'gap';
type CategoryFilter = 'all' | CoreCategory;

const CATEGORY_ORDER: CoreCategory[] = ['commonsense', 'knowledge', 'language', 'symbolic'];

export const CoreBreakdownPanel: React.FC<CoreBreakdownPanelProps> = ({
  runs,
  presets,
  lang,
  theme,
}) => {
  const realTaskRuns = useMemo(
    () => runs.filter((r) => r.core_tasks && Object.keys(r.core_tasks).length > 0),
    [runs],
  );
  const mds6Runs = useMemo(
    () => runs.filter((r) => Boolean(extractMds6Scores(r.mds6))),
    [runs],
  );
  const [open, setOpen] = useState(false);
  const [view, setView] = useState<PanelView>(realTaskRuns.length >= 2 ? 'pair' : 'spec');
  const [scoreMode, setScoreMode] = useState<ScoreMode>('centered');
  const [sortMode, setSortMode] = useState<SortMode>('category');
  const [category, setCategory] = useState<CategoryFilter>('all');
  const [showSmoke, setShowSmoke] = useState(false);
  const [imported, setImported] = useState<ParsedCoreEval | null>(null);
  const [importedMds6, setImportedMds6] = useState<ParsedMds6Report | null>(null);
  const [importOpen, setImportOpen] = useState(false);
  const [pasteText, setPasteText] = useState('');
  const [importError, setImportError] = useState<string | null>(null);
  const [expandedTaskId, setExpandedTaskId] = useState<string | null>(null);

  const defaultRef = runs.find((r) => r.preset === 'dense_gqa')?.preset ?? runs[0]?.preset ?? 'dense_gqa';
  const defaultCand = runs.find((r) => r.preset !== defaultRef)?.preset ?? runs[1]?.preset ?? 'kda';

  const [refPreset, setRefPreset] = useState<string>(defaultRef);
  const [candPreset, setCandPreset] = useState<string>(defaultCand);

  const activeRef = runs.some((r) => r.preset === refPreset) ? refPreset : defaultRef;
  const activeCand = runs.some((r) => r.preset === candPreset && r.preset !== activeRef) ? candPreset : defaultCand;

  const smokeBundle = useMemo(
    () => (showSmoke ? buildSyntheticSmokeSample(activeRef, activeCand) : null),
    [showSmoke, activeRef, activeCand],
  );

  const refRun = runs.find((r) => r.preset === activeRef);
  const candRun = runs.find((r) => r.preset === activeCand);

  const refScores: Record<string, CoreTaskScore> | null =
    refRun?.core_tasks && Object.keys(refRun.core_tasks).length > 0
      ? refRun.core_tasks
      : smokeBundle?.reference ?? null;

  const candScores: Record<string, CoreTaskScore> | null = imported
    ? imported.tasks
    : candRun?.core_tasks && Object.keys(candRun.core_tasks).length > 0
      ? candRun.core_tasks
      : smokeBundle?.candidate ?? null;

  const hasComparableData = Boolean(refScores && candScores);
  const isSyntheticActive = Boolean(
    (!imported && (!refRun?.core_tasks || !candRun?.core_tasks) && smokeBundle) ||
      imported?.isSyntheticSmoke,
  );

  const presetTitle = (slug: string) => presets.get(slug)?.title ?? slug;

  const scoreVal = (scores: Record<string, CoreTaskScore> | null, tid: string) => {
    const entry = scores?.[tid];
    if (!entry) return undefined;
    return scoreMode === 'centered' ? entry.centered_score : entry.raw_acc;
  };

  const deltaVal = (tid: string) => {
    const r = scoreVal(refScores, tid);
    const c = scoreVal(candScores, tid);
    return r !== undefined && c !== undefined ? c - r : undefined;
  };

  const visibleTasks = useMemo(() => {
    const base =
      category === 'all' ? [...CORE_22_CATALOG] : CORE_22_CATALOG.filter((task) => task.category === category);
    if (sortMode === 'gap' && hasComparableData) {
      base.sort((a, b) => Math.abs(deltaVal(b.id) ?? 0) - Math.abs(deltaVal(a.id) ?? 0));
    }
    return base;
  }, [category, sortMode, hasComparableData, refScores, candScores, scoreMode]);

  const domainRange = useMemo(() => {
    if (scoreMode === 'raw') return { min: 0, max: 1 };
    const vals: number[] = [0];
    for (const tid of CORE_22_CATALOG.map((x) => x.id)) {
      const r = scoreVal(refScores, tid);
      const c = scoreVal(candScores, tid);
      if (r !== undefined) vals.push(r);
      if (c !== undefined) vals.push(c);
    }
    return {
      min: Math.min(-0.15, ...vals) - 0.03,
      max: Math.max(0.45, ...vals) + 0.03,
    };
  }, [scoreMode, refScores, candScores]);

  const toPct = (v: number) =>
    Math.max(0, Math.min(100, ((v - domainRange.min) / Math.max(1e-6, domainRange.max - domainRange.min)) * 100));

  const matrixModels = useMemo(() => {
    const out: Array<{ id: string; label: string; tasks: Record<string, CoreTaskScore>; smoke: boolean }> = [];
    if (refScores) {
      out.push({ id: activeRef, label: presetTitle(activeRef), tasks: refScores, smoke: !refRun?.core_tasks });
    }
    if (imported) {
      out.push({
        id: imported.preset,
        label: `${presetTitle(imported.preset)} (JSON)`,
        tasks: imported.tasks,
        smoke: imported.isSyntheticSmoke,
      });
    }
    if (candScores && (!imported || activeCand !== imported.preset)) {
      out.push({ id: activeCand, label: presetTitle(activeCand), tasks: candScores, smoke: !candRun?.core_tasks });
    }
    for (const r of runs.slice(0, 6)) {
      if (out.some((m) => m.id === r.preset)) continue;
      if (r.core_tasks && Object.keys(r.core_tasks).length > 0) {
        out.push({ id: r.preset, label: presetTitle(r.preset), tasks: r.core_tasks, smoke: false });
      } else if (smokeBundle) {
        const extra = buildSyntheticSmokeSample(activeRef, r.preset);
        out.push({ id: r.preset, label: presetTitle(r.preset), tasks: extra.candidate, smoke: true });
      }
    }
    return out;
  }, [refScores, candScores, imported, runs, activeRef, activeCand, refRun, candRun, smokeBundle]);

  const candMds6Report = useMemo<ParsedMds6Report | null>(() => {
    if (importedMds6) return importedMds6;
    if (candRun?.mds6) {
      try {
        return parseMds6Payload(candRun.mds6, candRun.preset);
      } catch {
        return null;
      }
    }
    return null;
  }, [importedMds6, candRun]);

  const handleImportJson = (raw: string) => {
    try {
      const jsonObj = JSON.parse(raw);
      if (isMds6Payload(jsonObj)) {
        const parsedMds = parseMds6Payload(jsonObj, activeCand);
        setImportedMds6(parsedMds);
        setImported(null);
        setImportError(null);
        setImportOpen(false);
        setView('mds6');
        return;
      }
      const parsed = parseCoreEvalPayload(jsonObj, activeCand);
      setImported(parsed);
      setImportedMds6(null);
      setImportError(null);
      setImportOpen(false);
      if (view === 'spec' || view === 'mds6') setView('pair');
    } catch (err) {
      setImportError(err instanceof Error ? err.message : 'Invalid CORE-22 / lmhub-diag-v1 JSON payload');
    }
  };

  const catLabel = (cat: CoreCategory): string => {
    if (lang === 'zh') {
      return {
        commonsense: '常识推理',
        knowledge: '世界知识',
        language: '语言理解',
        symbolic: '符号与数学',
      }[cat];
    }
    return {
      commonsense: 'Commonsense',
      knowledge: 'Knowledge',
      language: 'Language',
      symbolic: 'Symbolic & Math',
    }[cat];
  };

  const fmtPctScore = (v: number | undefined) => (v === undefined ? '—' : `${(v * 100).toFixed(1)}%`);
  const fmtDeltaScore = (v: number | undefined) =>
    v === undefined ? '—' : `${v >= 0 ? '+' : ''}${(v * 100).toFixed(1)}`;

  return (
    <div className="card core-panel" style={{ marginTop: 18 }}>
      <div className="core-panel-head">
        <div>
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 8 }}>
            <strong style={{ fontSize: 15.5, color: 'var(--ink-strong)' }}>
              {t(lang, 'corePanelTitle')}
            </strong>
            <span className={`status-badge ${realTaskRuns.length ? 'ok' : isSyntheticActive ? 'warn' : 'info'}`}>
              {realTaskRuns.length
                ? `${realTaskRuns.length} ${lang === 'zh' ? '条实测记录' : 'measured'}`
                : isSyntheticActive
                  ? t(lang, 'coreSmokeBadge')
                  : t(lang, 'coreOpenBadge')}
            </span>
          </div>
          <p className="core-panel-sub">
            {lang === 'zh'
              ? '严格区分公开 22 项任务规范（当前 T0 参考套未谎报大尺度分）与本地 lmhub core-eval 实测导入或合成冒烟预览。'
              : 'Keeps real large-scale CORE-22 cells strictly OPEN until cluster evals land; supports client-side lmhub core-eval JSON import or deterministic synthetic smoke preview.'}
          </p>
        </div>

        <button
          type="button"
          className="btn-secondary"
          aria-expanded={open}
          onClick={() => setOpen((v) => !v)}
        >
          {open ? t(lang, 'coreCollapse') : t(lang, 'coreExpand')}
        </button>
      </div>

      {open && (
        <div className="core-panel-body">
          <div className="core-toolbar">
            <div className="seg-group" role="tablist" aria-label={lang === 'zh' ? 'CORE / MDS-6 视图' : 'CORE / MDS-6 breakdown view'}>
              {(
                [
                  ['spec', t(lang, 'coreViewSpec')],
                  ['pair', t(lang, 'coreViewPair')],
                  ['matrix', t(lang, 'coreViewMatrix')],
                  ['mds6', lang === 'zh' ? `MDS-6 六维诊断${mds6Runs.length ? ` (${mds6Runs.length})` : ''}` : `MDS-6 Breakdown${mds6Runs.length ? ` (${mds6Runs.length})` : ''}`],
                ] as Array<[PanelView, string]>
              ).map(([id, label]) => (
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
              <button
                type="button"
                className={`suite-chip ${showSmoke ? 'active' : ''}`}
                onClick={() => {
                  const next = !showSmoke;
                  setShowSmoke(next);
                  if (next && view === 'spec') setView('pair');
                }}
              >
                {showSmoke ? t(lang, 'coreHideSmoke') : t(lang, 'corePreviewSmoke')}
              </button>

              <button
                type="button"
                className={`suite-chip ${importOpen || imported || importedMds6 ? 'active' : ''}`}
                onClick={() => setImportOpen((v) => !v)}
              >
                {imported || importedMds6 ? t(lang, 'coreImportedBtn') : t(lang, 'coreImportBtn')}
              </button>

              {(imported || importedMds6) && (
                <button
                  type="button"
                  className="btn-secondary"
                  style={{ fontSize: 12, padding: '5px 10px' }}
                  onClick={() => {
                    setImported(null);
                    setImportedMds6(null);
                  }}
                >
                  {lang === 'zh' ? '清除导入' : 'Clear JSON'}
                </button>
              )}
            </div>
          </div>

          {importOpen && (
            <div className="core-import-box">
              <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', gap: 8, marginBottom: 8 }}>
                <span style={{ fontSize: 12.5, color: 'var(--ink-soft)' }}>
                  {lang === 'zh'
                    ? '粘贴或上传 `lmhub core-eval`（CORE-22）或 `lmhub diagnose`（`lmhub-diag-v1` MDS-6）输出 JSON（仅在浏览器本地解析）：'
                    : 'Paste or upload JSON from `lmhub core-eval` (CORE-22) or `lmhub diagnose` (`lmhub-diag-v1` MDS-6), parsed locally in browser:'}
                </span>
                <input
                  type="file"
                  accept=".json,application/json"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (!file) return;
                    file.text().then(handleImportJson).catch(() => setImportError(lang === 'zh' ? '文件读取失败' : 'Failed to read file'));
                  }}
                />
              </div>
              <textarea
                rows={4}
                value={pasteText}
                onChange={(e) => setPasteText(e.target.value)}
                placeholder='{"schema": "lmhub-diag-v1", "composite_score": 0.71, "axes": {"recall_needle": {"score": 0.8}, ...}}  OR  {"preset": "dense_gqa", "tasks": {"piqa": {"raw_acc": 0.72, "centered_score": 0.44}}}'
                className="mono"
                style={{ width: '100%', padding: 8, fontSize: 12 }}
              />
              {importError && (
                <div style={{ marginTop: 6, fontSize: 12, color: 'var(--rose)' }}>{importError}</div>
              )}
              <div style={{ marginTop: 8, display: 'flex', gap: 8 }}>
                <button
                  type="button"
                  className="btn-primary"
                  style={{ fontSize: 12.5, padding: '6px 12px' }}
                  onClick={() => handleImportJson(pasteText)}
                >
                  {lang === 'zh' ? '解析并载入' : 'Parse & Load'}
                </button>
                <button
                  type="button"
                  className="btn-secondary"
                  style={{ fontSize: 12.5, padding: '6px 12px' }}
                  onClick={() => setImportOpen(false)}
                >
                  {t(lang, 'closeWord')}
                </button>
              </div>
            </div>
          )}

          {/* Category + Score filters */}
          <div className="core-filters">
            <div className="chip-list" style={{ marginBottom: 0 }}>
              {(['all', ...CATEGORY_ORDER] as CategoryFilter[]).map((cat) => (
                <button
                  key={cat}
                  type="button"
                  className={`suite-chip ${category === cat ? 'active' : ''}`}
                  onClick={() => setCategory(cat)}
                >
                  {cat === 'all'
                    ? `${lang === 'zh' ? '全部 22 项' : 'All 22'}`
                    : `${catLabel(cat)} (${CORE_22_CATALOG.filter((t) => t.category === cat).length})`}
                </button>
              ))}
            </div>

            {view !== 'spec' && (
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
                <select
                  aria-label={lang === 'zh' ? 'CORE 基准预设' : 'CORE reference preset'}
                  value={activeRef}
                  onChange={(e) => setRefPreset(e.target.value)}
                >
                  {runs.map((r) => (
                    <option key={r.preset} value={r.preset}>
                      {lang === 'zh' ? '基准: ' : 'Ref: '}
                      {presetTitle(r.preset)}
                    </option>
                  ))}
                </select>
                <select
                  aria-label={lang === 'zh' ? 'CORE 候选预设' : 'CORE candidate preset'}
                  value={activeCand}
                  onChange={(e) => setCandPreset(e.target.value)}
                >
                  {runs.map((r) => (
                    <option key={r.preset} value={r.preset}>
                      {lang === 'zh' ? '候选: ' : 'Cand: '}
                      {presetTitle(r.preset)}
                    </option>
                  ))}
                </select>
                <select
                  aria-label="CORE score kind"
                  value={scoreMode}
                  onChange={(e) => setScoreMode(e.target.value as ScoreMode)}
                >
                  <option value="centered">{lang === 'zh' ? '居中分 (Centered)' : 'Centered score'}</option>
                  <option value="raw">{lang === 'zh' ? '原始准确率 (Raw)' : 'Raw accuracy'}</option>
                </select>
                {view === 'pair' && (
                  <select
                    aria-label="CORE sort order"
                    value={sortMode}
                    onChange={(e) => setSortMode(e.target.value as SortMode)}
                  >
                    <option value="category">{lang === 'zh' ? '按类别顺序' : 'Category order'}</option>
                    <option value="gap">{lang === 'zh' ? '按绝对差值排序' : 'Absolute Δ gap'}</option>
                  </select>
                )}
              </div>
            )}
          </div>

          {view !== 'spec' && !hasComparableData && (
            <div className="empty-state" style={{ padding: 20 }}>
              <p style={{ margin: '0 0 10px' }}>
                {lang === 'zh'
                  ? 'T0 候选尚未录入真实下游 CORE-22 题集分数（T2-50B / T3 跑数仍为 OPEN）。你可以先载入确定性合成冒烟预览检查交互界面，或导入本地 lmhub core-eval JSON。'
                  : 'No measured downstream CORE-22 run scores are attached to T0 rows yet (T2-50B / T3 remain OPEN). Enable the deterministic Synthetic Smoke preview or import local lmhub core-eval JSON.'}
              </p>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => setShowSmoke(true)}
              >
                {t(lang, 'corePreviewSmoke')}
              </button>
            </div>
          )}

          {view === 'spec' && (
            <div>
              <div className="core-spec-grid">
                {visibleTasks.map((task) => (
                  <div key={task.id} className="core-spec-card">
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                      <strong style={{ fontSize: 13.5, color: 'var(--ink-strong)' }}>{task.label}</strong>
                      <span className="status-badge info mono">{task.metric}</span>
                    </div>
                    <div className="mono" style={{ fontSize: 11.5, color: 'var(--muted)', marginTop: 4 }}>
                      {task.id} · {catLabel(task.category)} · rand {(task.random_baseline * 100).toFixed(1)}%
                    </div>
                  </div>
                ))}
              </div>
              <pre className="code-block" style={{ marginTop: 12 }}>
                {`python3 -m lmhub core-eval --preset ${activeRef} --smoke --long-context`}
              </pre>
            </div>
          )}

          {view === 'pair' && hasComparableData && (
            <div>
              {isSyntheticActive && (
                <div className="core-smoke-banner">
                  <strong>{t(lang, 'coreSmokeBadge')}</strong> ·{' '}
                  {lang === 'zh'
                    ? '以下对比曲线由前端确定性哈希合成，仅作界面交互与居中算法演示，不代表真实预训练能力。'
                    : 'Deterministic UI preview only — values below are non-benchmark smoke numbers meant solely for interactive inspection.'}
                </div>
              )}

              <div className="core-pair-head">
                <span>{lang === 'zh' ? '任务' : 'TASK'}</span>
                <span>
                  {scoreMode === 'centered'
                    ? '(acc − baseline) / (1 − baseline)'
                    : lang === 'zh'
                      ? '原始准确率'
                      : 'Raw accuracy'}
                </span>
                <span>Δ</span>
              </div>

              <div className="core-pair-list">
                {visibleTasks.map((task) => {
                  const rVal = scoreVal(refScores, task.id);
                  const cVal = scoreVal(candScores, task.id);
                  const diff = deltaVal(task.id);
                  const expanded = expandedTaskId === task.id;
                  const lo = rVal !== undefined && cVal !== undefined ? Math.min(toPct(rVal), toPct(cVal)) : 0;
                  const span = rVal !== undefined && cVal !== undefined ? Math.abs(toPct(cVal) - toPct(rVal)) : 0;
                  return (
                    <div key={task.id} className="core-pair-row-wrap">
                      <button
                        type="button"
                        className="core-pair-row"
                        onClick={() => setExpandedTaskId(expanded ? null : task.id)}
                      >
                        <span className="core-pair-label">
                          <strong>{task.label}</strong>
                          <small className="mono">
                            {fmtPctScore(rVal)} → {fmtPctScore(cVal)}
                          </small>
                        </span>
                        <span className="core-rail" aria-hidden="true">
                          <i
                            className="core-zero-tick"
                            style={{ left: `${toPct(0).toFixed(1)}%` }}
                          />
                          {rVal !== undefined && cVal !== undefined && (
                            <i
                              className="core-connector"
                              style={{ left: `${lo.toFixed(1)}%`, width: `${Math.max(0.6, span).toFixed(1)}%` }}
                            />
                          )}
                          {rVal !== undefined && (
                            <i className="core-dot ref" style={{ left: `${toPct(rVal).toFixed(1)}%` }} />
                          )}
                          {cVal !== undefined && (
                            <i className="core-dot cand" style={{ left: `${toPct(cVal).toFixed(1)}%` }} />
                          )}
                        </span>
                        <span
                          className={`mono core-delta ${(diff ?? 0) >= 0 ? 'pos' : 'neg'}`}
                        >
                          {fmtDeltaScore(diff)}
                        </span>
                      </button>
                      {expanded && (
                        <div className="core-task-detail mono">
                          <span>id={task.id}</span>
                          <span>category={catLabel(task.category)}</span>
                          <span>metric={task.metric}</span>
                          <span>random_baseline={(task.random_baseline * 100).toFixed(1)}%</span>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>

              <div className="core-legend">
                <span>
                  <i className="core-dot-swatch ref" /> {lang === 'zh' ? '基准: ' : 'Ref: '}
                  {presetTitle(activeRef)}
                </span>
                <span>
                  <i className="core-dot-swatch cand" /> {lang === 'zh' ? '候选: ' : 'Cand: '}
                  {imported ? `${presetTitle(imported.preset)} (JSON)` : presetTitle(activeCand)}
                </span>
              </div>
            </div>
          )}

          {view === 'matrix' && hasComparableData && (
            <div className="table-wrap">
              <table className="ed-table core-heatmap">
                <thead>
                  <tr>
                    <th>{lang === 'zh' ? '基准任务' : 'Task'}</th>
                    <th>{lang === 'zh' ? '类别' : 'Category'}</th>
                    {matrixModels.map((m) => (
                      <th key={m.id} className="num">
                        {m.label}
                        <div className="mono" style={{ fontSize: 10.5, fontWeight: 400, color: 'var(--muted)' }}>
                          {m.id === activeRef ? (lang === 'zh' ? '基准' : 'Ref') : (lang === 'zh' ? '相对基准差值' : 'Δ vs Ref')}
                        </div>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {visibleTasks.map((task) => {
                    const rVal = scoreVal(refScores, task.id);
                    return (
                      <tr key={task.id}>
                        <td>
                          <strong>{task.label}</strong>
                          <div className="mono" style={{ fontSize: 11, color: 'var(--muted)' }}>{task.id}</div>
                        </td>
                        <td style={{ fontSize: 12 }}>{catLabel(task.category)}</td>
                        {matrixModels.map((m) => {
                          const val = scoreVal(m.tasks, task.id);
                          const gap = m.id !== activeRef && val !== undefined && rVal !== undefined ? val - rVal : undefined;
                          const tint = gap ?? (val ?? 0);
                          const alpha = Math.min(0.32, 0.05 + Math.abs(tint) * 0.45);
                          const bg =
                            m.id === activeRef
                              ? 'var(--surface-subtle)'
                              : tint >= 0
                                ? `rgba(111, 93, 136, ${alpha.toFixed(2)})`
                                : `rgba(164, 96, 108, ${alpha.toFixed(2)})`;
                          return (
                            <td key={m.id} className="num mono" style={{ background: bg }}>
                              <div>{m.id === activeRef ? fmtPctScore(val) : fmtDeltaScore(gap)}</div>
                              {m.id !== activeRef && (
                                <div style={{ fontSize: 10.5, color: theme === 'dark' ? 'var(--ink-soft)' : 'var(--muted)' }}>
                                  {fmtPctScore(val)}
                                </div>
                              )}
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {view === 'mds6' && (
            <div className="mds6-breakdown-shell">
              {candMds6Report ? (
                <>
                  <div className="kv-grid" style={{ marginBottom: 14 }}>
                    <div className="kv-item">
                      <span>{t(lang, 'modelWord')} / {t(lang, 'evalModeWord')}</span>
                      <strong className="mono">
                        {presetTitle(candMds6Report.preset)} · {candMds6Report.schema}
                      </strong>
                    </div>
                    <div className="kv-item">
                      <span>{lang === 'zh' ? 'MDS-6 综合得分' : 'MDS-6 Composite'}</span>
                      <strong className="mono">{fmtNum(candMds6Report.compositeScore, 4)}</strong>
                    </div>
                    <div className="kv-item">
                      <span>{lang === 'zh' ? '过噪维度' : 'Axes > Noise Floor'}</span>
                      <strong className="mono">
                        {candMds6Report.axesAboveNoiseFloor.length} / {MDS6_AXES.length}
                      </strong>
                    </div>
                    <div className="kv-item">
                      <span>{lang === 'zh' ? '数值有限性' : 'All Finite'}</span>
                      <strong>
                        <span className={`status-badge ${candMds6Report.allFinite ? 'ok' : 'bad'}`}>
                          {candMds6Report.allFinite ? t(lang, 'passLabel') : t(lang, 'checkLabel')}
                        </span>
                      </strong>
                    </div>
                  </div>

                  <div className="table-wrap">
                    <table className="ed-table">
                      <thead>
                        <tr>
                          <th>{lang === 'zh' ? '诊断维度' : 'MDS-6 Axis'}</th>
                          <th className="num">{lang === 'zh' ? '得分' : 'Score'}</th>
                          <th>{lang === 'zh' ? '可视化分布' : 'Profile'}</th>
                          <th className="num hide-mobile">{lang === 'zh' ? '随机基准' : 'Random Floor'}</th>
                          <th className="num hide-mobile">95% CI</th>
                          <th>{lang === 'zh' ? '噪声判据' : 'Noise Check'}</th>
                        </tr>
                      </thead>
                      <tbody>
                        {MDS6_AXES.map((ax) => {
                          const entry = candMds6Report.axes[ax.key];
                          const pct = Math.max(0, Math.min(100, entry.score * 100));
                          return (
                            <tr key={ax.key}>
                              <td>
                                <strong>{lang === 'zh' ? ax.zh : ax.en}</strong>
                                <div className="mono" style={{ fontSize: 11, color: 'var(--muted)' }}>{ax.key}</div>
                              </td>
                              <td className="num mono" style={{ fontWeight: 650 }}>{fmtNum(entry.score, 3)}</td>
                              <td style={{ minWidth: 140 }}>
                                <div className="mds6-bar-track">
                                  <div className="mds6-bar-fill" style={{ width: `${pct.toFixed(1)}%` }} />
                                </div>
                              </td>
                              <td className="num mono hide-mobile">
                                {entry.randomChanceFloor !== null ? fmtNum(entry.randomChanceFloor, 3) : '—'}
                              </td>
                              <td className="num mono hide-mobile">
                                {entry.ciLow !== null && entry.ciHigh !== null
                                  ? `[${fmtNum(entry.ciLow, 3)}, ${fmtNum(entry.ciHigh, 3)}]`
                                  : '—'}
                              </td>
                              <td>
                                {entry.aboveNoiseFloor !== null ? (
                                  <span className={`status-badge ${entry.aboveNoiseFloor ? 'ok' : 'warn'}`}>
                                    {entry.aboveNoiseFloor ? t(lang, 'aboveNoiseLabel') : t(lang, 'withinNoiseLabel')}
                                  </span>
                                ) : (
                                  '—'
                                )}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </>
              ) : (
                <div className="scope-banner" style={{ margin: 0 }}>
                  <strong>{t(lang, 'mds6Word')} (`lmhub-diag-v1`):</strong>{' '}
                  {lang === 'zh'
                    ? `当前候选 ${presetTitle(activeCand)} 尚未附带 MDS-6 诊断数据。请切换至已导出 T0-v2 MDS-6 的候选模型，或点击上方「${t(lang, 'coreImportBtn')}」导入本地 \`python3 -m lmhub diagnose --preset ${activeCand}\` 输出的 JSON。`
                    : `Candidate ${presetTitle(activeCand)} has no attached MDS-6 breakdown yet. Pick a T0-v2 candidate or click "${t(lang, 'coreImportBtn')}" to inspect a local \`lmhub-diag-v1\` JSON from \`python3 -m lmhub diagnose\`.`}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
