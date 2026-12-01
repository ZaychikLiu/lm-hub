import React, { lazy, Suspense, useCallback, useEffect, useMemo, useState, useSyncExternalStore } from 'react';
import type {
  AblationsPayload,
  ArenaCard,
  CoreResults,
  FixedTppLadderManifest,
  IsoFlopRow,
  LabsTracksPayload,
  Lang,
  PresetRecord,
  ResearchAtlas,
  ScalingSystemsPayload,
  SearchIndex,
  T2WeightsManifest,
  T3ScalingManifest,
  Theme,
  WorkspaceId,
} from './lib/types';
import {
  parseAblationsPayload,
  parseArenaCards,
  parseCoreResults,
  parseFixedTppLadder,
  parseLabsTracksPayload,
  parseResearchAtlas,
  parseScalingSystemsPayload,
  parseSearchIndex,
  parseT2Scaling,
  parseT3Scaling,
} from './lib/schemas';
import { fetchDataJson, prefetchDataJson } from './lib/dataLoader';
import { compareNames, docsUrl, parseHash, routeHash } from './lib/routes';
import { WORKSPACE_TABS, familyLabel, t } from './lib/i18n';
import { addComparePreset } from './lib/compare';
import { hydrateConfigSummary } from './lib/tracks';
import { TabList } from './components/TabList';
import { BenchmarksWorkspace } from './components/BenchmarksWorkspace';
import { CommandPalette, type PaletteHit } from './components/CommandPalette';
import { CompareTray } from './components/CompareTray';
import { ArchitectureDossier } from './components/ArchitectureDossier';
import { ProtocolModal, DisclosureModal } from './components/Modals';

const AblationsView = lazy(() => import('./components/AblationsView').then((m) => ({ default: m.AblationsView })));
const ScalingSystemsView = lazy(() => import('./components/ScalingSystemsView').then((m) => ({ default: m.ScalingSystemsView })));
const ArchitecturesWorkspace = lazy(() => import('./components/ArchitecturesWorkspace').then((m) => ({ default: m.ArchitecturesWorkspace })));
const CompareModal = lazy(() => import('./components/CompareModal').then((m) => ({ default: m.CompareModal })));

const REPO_URL = 'https://github.com/ZaychikLiu/lm-hub';

function subscribeHash(cb: () => void) {
  window.addEventListener('hashchange', cb);
  window.addEventListener('popstate', cb);
  return () => {
    window.removeEventListener('hashchange', cb);
    window.removeEventListener('popstate', cb);
  };
}

export const App: React.FC = () => {
  const hashStr = useSyncExternalStore(
    subscribeHash,
    () => window.location.hash,
    () => '#benchmarks',
  );
  const { workspace, subView, params } = useMemo(() => parseHash(hashStr), [hashStr]);

  const [lang, setLang] = useState<Lang>(() =>
    window.localStorage.getItem('lmhub_lang') === 'zh' ? 'zh' : 'en',
  );
  const [theme, setTheme] = useState<Theme>(() => {
    const saved = window.localStorage.getItem('lmhub_theme');
    if (saved === 'dark' || saved === 'light') return saved;
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  });

  const [activeFamily, setActiveFamily] = useState<string>('all');
  const [coreData, setCoreData] = useState<CoreResults | null>(null);
  const [searchIndex, setSearchIndex] = useState<SearchIndex | null>(null);
  const [ablationsData, setAblationsData] = useState<AblationsPayload | null>(null);
  const [labsData, setLabsData] = useState<LabsTracksPayload | null>(null);
  const [scalingData, setScalingData] = useState<ScalingSystemsPayload | null>(null);
  const [atlasData, setAtlasData] = useState<ResearchAtlas | null>(null);
  const [t2Data, setT2Data] = useState<T2WeightsManifest | null>(null);
  const [t3Data, setT3Data] = useState<T3ScalingManifest | null>(null);
  const [fixedTppData, setFixedTppData] = useState<FixedTppLadderManifest | null>(null);
  const [arenaCards, setArenaCards] = useState<ArenaCard[]>([]);

  const [atlasLoading, setAtlasLoading] = useState(false);
  const [labsLoading, setLabsLoading] = useState(false);
  const [arenaLoading, setArenaLoading] = useState(false);
  const [bootError, setBootError] = useState<string | null>(null);
  const [loadErrors, setLoadErrors] = useState<Record<string, string | null>>({});

  const isMac = useMemo(
    () => typeof navigator !== 'undefined' && /Mac|iPhone|iPad|iPod/i.test(navigator.platform || navigator.userAgent || ''),
    [],
  );

  const [paletteOpen, setPaletteOpen] = useState(false);
  const [protocolOpen, setProtocolOpen] = useState(false);
  const [dossierPresetName, setDossierPresetName] = useState<string | null>(() => params.get('preset'));
  const [selectedCard, setSelectedCard] = useState<ArenaCard | null>(null);
  const [composerPreset, setComposerPreset] = useState<PresetRecord | null>(null);
  const [pinned, setPinned] = useState<string[]>(() => compareNames(params.get('compare')));
  const [compareOpen, setCompareOpen] = useState(false);

  // Sync theme + language attributes cleanly
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.documentElement.style.colorScheme = theme;
    window.localStorage.setItem('lmhub_theme', theme);
  }, [theme]);

  useEffect(() => {
    document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
    window.localStorage.setItem('lmhub_lang', lang);
  }, [lang]);

  // Global search shortcuts: Cmd/Ctrl+K or '/' outside input fields
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const isInput = Boolean(
        target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT' || target.isContentEditable),
      );
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      } else if (!isInput && e.key === '/') {
        e.preventDefault();
        setPaletteOpen(true);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  // Boot fetch ONLY lean core_results + search_index
  useEffect(() => {
    let active = true;
    Promise.all([
      fetchDataJson('core_results.json', parseCoreResults),
      fetchDataJson('search_index.json', parseSearchIndex),
    ])
      .then(([core, idx]) => {
        if (!active) return;
        setCoreData(core);
        setSearchIndex(idx);
      })
      .catch((err) => {
        if (!active) return;
        setBootError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      active = false;
    };
  }, []);

  const setErr = useCallback((key: string, err: unknown | null) => {
    setLoadErrors((prev) => ({
      ...prev,
      [key]: err === null ? null : (err instanceof Error ? err.message : String(err)),
    }));
  }, []);

  const ensureAblations = useCallback((force = false) => {
    if (ablationsData && !force) return;
    setErr('ablations', null);
    fetchDataJson('ablations_data.json', parseAblationsPayload)
      .then((res) => setAblationsData(res))
      .catch((err) => setErr('ablations', err));
  }, [ablationsData, setErr]);

  const ensureScaling = useCallback((force = false) => {
    if (scalingData && !force) return;
    setErr('scaling', null);
    fetchDataJson('scaling_systems_data.json', parseScalingSystemsPayload)
      .then((res) => setScalingData(res))
      .catch((err) => setErr('scaling', err));
  }, [scalingData, setErr]);

  const ensureAtlas = useCallback((force = false) => {
    if ((atlasData || atlasLoading) && !force) return;
    setErr('atlas', null);
    setAtlasLoading(true);
    fetchDataJson('research_atlas.json', parseResearchAtlas)
      .then((res) => setAtlasData(res))
      .catch((err) => setErr('atlas', err))
      .finally(() => setAtlasLoading(false));
  }, [atlasData, atlasLoading, setErr]);

  const ensureLabs = useCallback((force = false) => {
    if ((labsData || labsLoading) && !force) return;
    setErr('labs', null);
    setLabsLoading(true);
    fetchDataJson('labs_tracks_data.json', parseLabsTracksPayload)
      .then((res) => setLabsData(res))
      .catch((err) => setErr('labs', err))
      .finally(() => setLabsLoading(false));
  }, [labsData, labsLoading, setErr]);

  const ensureClusterManifests = useCallback((force = false) => {
    setErr('cluster', null);
    if (!t2Data || force) fetchDataJson('t2_50b.json', parseT2Scaling).then(setT2Data).catch((err) => setErr('cluster', err));
    if (!t3Data || force) fetchDataJson('t3_scaling.json', parseT3Scaling).then(setT3Data).catch((err) => setErr('cluster', err));
    if (!fixedTppData || force) fetchDataJson('fixed_tpp_ladder.json', parseFixedTppLadder).then(setFixedTppData).catch((err) => setErr('cluster', err));
  }, [t2Data, t3Data, fixedTppData, setErr]);

  const ensureArena = useCallback((force = false) => {
    ensureLabs(force);
    if ((arenaCards.length || arenaLoading) && !force) return;
    setErr('arena', null);
    setArenaLoading(true);
    fetchDataJson('arena_cards.json', parseArenaCards)
      .then((res) => setArenaCards(res))
      .catch((err) => setErr('arena', err))
      .finally(() => setArenaLoading(false));
  }, [arenaCards.length, arenaLoading, ensureLabs, setErr]);

  // Lazy workspace data loading based on active route
  useEffect(() => {
    if (workspace === 'ablations' && !ablationsData && !loadErrors.ablations) {
      ensureAblations();
    } else if (workspace === 'scaling') {
      if (!scalingData && !loadErrors.scaling) {
        ensureScaling();
      }
      if (!loadErrors.cluster) ensureClusterManifests();
    } else if (workspace === 'architectures') {
      if (!loadErrors.atlas) ensureAtlas();
      if (subView === 'arena' && !loadErrors.arena) ensureArena();
    }
  }, [workspace, subView, ablationsData, scalingData, loadErrors, ensureAblations, ensureScaling, ensureAtlas, ensureArena, ensureClusterManifests]);

  // Load Atlas on demand whenever Dossier or Compare modal opens
  useEffect(() => {
    if (dossierPresetName || compareOpen) ensureAtlas();
  }, [dossierPresetName, compareOpen, ensureAtlas]);

  // Honor ?preset= deep links cleanly
  useEffect(() => {
    const p = params.get('preset');
    if (p) setDossierPresetName(p);
  }, [params]);

  const runs = useMemo<IsoFlopRow[]>(() => {
    if (!coreData) return [];
    return coreData.isoflop.results.map((r) => ({
      ...r,
      config_summary: hydrateConfigSummary(r.config_summary, coreData.config_defaults),
    }));
  }, [coreData]);

  const baselineRun = useMemo(
    () => runs.find((r) => r.preset === (coreData?.isoflop.baseline ?? 'dense_gqa')),
    [runs, coreData],
  );

  const presetMap = useMemo(() => {
    const m = new Map<string, PresetRecord>();
    for (const p of atlasData?.presets ?? []) m.set(p.name, p);
    return m;
  }, [atlasData]);

  const labsList = useMemo(() => {
    const raw = labsData?.conjectures.labs;
    if (!raw) return [];
    return Array.isArray(raw) ? raw : Object.values(raw);
  }, [labsData]);

  const replaceHashParams = useCallback((updates: Record<string, string | undefined>, targetWs?: WorkspaceId) => {
    const parsed = parseHash(window.location.hash);
    const merged: Record<string, string | undefined> = {};
    parsed.params.forEach((v, k) => { merged[k] = v; });
    for (const [k, v] of Object.entries(updates)) {
      if (v === undefined || v === '') delete merged[k];
      else merged[k] = v;
    }
    const nextHash = routeHash(targetWs ?? parsed.workspace, merged);
    if (window.location.hash !== nextHash) {
      window.history.replaceState(null, '', nextHash);
    }
  }, []);

  useEffect(() => {
    replaceHashParams({ compare: pinned.length ? pinned.join(',') : undefined });
  }, [pinned, replaceHashParams]);

  const navigateWorkspace = useCallback((ws: WorkspaceId, qs?: Record<string, string | undefined>) => {
    const compareVal = pinned.length ? pinned.join(',') : undefined;
    window.location.hash = routeHash(ws, { ...(compareVal ? { compare: compareVal } : {}), ...(qs ?? {}) });
  }, [pinned]);

  const handleSubChange = useCallback((ws: WorkspaceId, nextSub: string) => {
    replaceHashParams({ sub: nextSub }, ws);
  }, [replaceHashParams]);

  const handleTogglePin = useCallback((name: string) => {
    setPinned((prev) => (prev.includes(name) ? prev.filter((p) => p !== name) : addComparePreset(prev, name)));
  }, []);

  const handlePalettePick = useCallback((hit: PaletteHit) => {
    if (hit.kind === 'preset') {
      setDossierPresetName(hit.id);
    } else if (hit.kind === 'suite') {
      navigateWorkspace('ablations', { suite: hit.id });
    } else if (hit.kind === 'lab') {
      navigateWorkspace('ablations', { lab: hit.id, sub: 'labs' });
    } else if (hit.kind === 'optimizer') {
      navigateWorkspace('benchmarks', { sub: 'optimizers' });
    } else if (hit.kind === 'rule') {
      navigateWorkspace('architectures', { sub: 'rules' });
    }
  }, [navigateWorkspace]);

  const meta = coreData?.meta ?? searchIndex?.meta;

  const workspaceOptions = useMemo(
    () =>
      WORKSPACE_TABS.map((wt) => {
        const count =
          wt.id === 'benchmarks'
            ? runs.length || undefined
            : wt.id === 'ablations'
              ? meta?.ablation_suite_count ?? 20
              : wt.id === 'scaling'
                ? 106
                : meta?.preset_count ?? 258;
        return {
          id: wt.id,
          label: lang === 'zh' ? wt.zh : wt.en,
          count,
        };
      }),
    [lang, runs.length, meta],
  );

  return (
    <>
      <div id="obs-app-root" className={pinned.length > 0 ? 'obs-shell has-dock' : 'obs-shell'}>
        <a href="#main-workspace" className="skip-link">
          {lang === 'zh' ? '跳到主工作区' : 'Skip to workspace'}
        </a>

        {/* Non-sticky 44px Utility Topbar */}
        <header className="topbar">
          <div className="topbar-inner">
            <button
              type="button"
              className="brand"
              onClick={() => navigateWorkspace('benchmarks')}
            >
              <span className="brand-mark">LM</span>
              <span>LM Hub Observatory</span>
              <span className="brand-version">V{meta?.version ?? '0.8.0'}</span>
            </button>

            <div className="topbar-tools">
              <button
                type="button"
                className="search-trigger"
                onClick={() => setPaletteOpen(true)}
                aria-label={t(lang, 'searchShortcutHint')}
              >
                <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                  {lang === 'zh' ? '搜索预设 / 消融 / 实验室' : 'Search presets, suites, labs'}
                </span>
                <span className="kbd-hint">{isMac ? '⌘K' : 'Ctrl K'}</span>
              </button>

              <button type="button" className="util-btn" onClick={() => setProtocolOpen(true)}>
                {t(lang, 'navProtocol')}
              </button>
              <button
                type="button"
                className="util-btn"
                onClick={() => setLang((l) => (l === 'en' ? 'zh' : 'en'))}
              >
                {t(lang, 'langToggle')}
              </button>
              <button
                type="button"
                className="util-btn"
                onClick={() => setTheme((th) => (th === 'light' ? 'dark' : 'light'))}
              >
                {theme === 'light' ? t(lang, 'themeDark') : t(lang, 'themeLight')}
              </button>
              <a className="util-btn" href={docsUrl(lang, '')}>
                {t(lang, 'navDocs')} ↗
              </a>
              <a className="util-btn" href={REPO_URL} target="_blank" rel="noreferrer">
                {t(lang, 'navGitHub')} ↗
              </a>
            </div>
          </div>
        </header>

        {/* Sticky 50px Workspace Navigation */}
        <nav className="nav-sticky" aria-label={lang === 'zh' ? '主工作区导航' : 'Primary Workspace Navigation'}>
          <div
            className="nav-sticky-inner"
            onMouseEnter={() => {
              prefetchDataJson('ablations_data.json');
              prefetchDataJson('scaling_systems_data.json');
            }}
          >
            <TabList
              ariaLabel="Workspaces"
              variant="workspace"
              value={workspace}
              onChange={(ws) => navigateWorkspace(ws)}
              options={workspaceOptions}
            />

            {activeFamily !== 'all' && (
              <button
                type="button"
                className="nav-context-pill"
                onClick={() => setActiveFamily('all')}
              >
                <span>{familyLabel(activeFamily, lang)}</span>
                <span>×</span>
              </button>
            )}
          </div>
        </nav>

        {/* Main Workspace Canvas */}
        <main id="main-workspace" className="wrap">
          {bootError && (
            <div className="scope-banner warn" style={{ marginBottom: 16 }}>
              <strong>{lang === 'zh' ? '启动错误：' : 'Boot Error:'}</strong> {bootError}
            </div>
          )}

          {workspace === 'ablations' && loadErrors.ablations && (
            <div className="scope-banner warn" style={{ marginBottom: 16, display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10 }}>
              <span>{lang === 'zh' ? `消融数据加载失败：${loadErrors.ablations}` : `Failed to load ablations data: ${loadErrors.ablations}`}</span>
              <button type="button" className="btn btn-sm" onClick={() => ensureAblations(true)}>{lang === 'zh' ? '重试' : 'Retry'}</button>
            </div>
          )}
          {workspace === 'scaling' && (loadErrors.scaling || loadErrors.cluster) && (
            <div className="scope-banner warn" style={{ marginBottom: 16, display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10 }}>
              <span>{lang === 'zh' ? `扩展与系统数据加载失败：${loadErrors.scaling ?? loadErrors.cluster}` : `Failed to load scaling/cluster data: ${loadErrors.scaling ?? loadErrors.cluster}`}</span>
              <button type="button" className="btn btn-sm" onClick={() => { ensureScaling(true); ensureClusterManifests(true); }}>{lang === 'zh' ? '重试' : 'Retry'}</button>
            </div>
          )}
          {workspace === 'architectures' && (loadErrors.atlas || loadErrors.arena) && (
            <div className="scope-banner warn" style={{ marginBottom: 16, display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10 }}>
              <span>{lang === 'zh' ? `架构图谱/竞技场加载失败：${loadErrors.atlas ?? loadErrors.arena}` : `Failed to load atlas/arena data: ${loadErrors.atlas ?? loadErrors.arena}`}</span>
              <button type="button" className="btn btn-sm" onClick={() => { ensureAtlas(true); ensureArena(true); }}>{lang === 'zh' ? '重试' : 'Retry'}</button>
            </div>
          )}

          {!coreData && !bootError && (
            <div className="empty-state">
              {lang === 'zh' ? '正在加载观测台核心实测数据...' : 'Loading Observatory core metrics...'}
            </div>
          )}

          {coreData && workspace === 'benchmarks' && (
            <BenchmarksWorkspace
              runs={runs}
              baseline={baselineRun}
              presets={presetMap}
              optimizers={coreData.optimizers.results}
              parity={coreData.parity.results}
              precision={coreData.parity.precision}
              activeFamily={activeFamily}
              initialSubView={subView}
              initialRunId={params.get('run')}
              pinned={pinned}
              lang={lang}
              theme={theme}
              onPinPreset={handleTogglePin}
              onOpenDossier={(name) => setDossierPresetName(name)}
              onSelectFamily={setActiveFamily}
              onResetFamily={() => setActiveFamily('all')}
              onSubChange={(next) => handleSubChange('benchmarks', next)}
            />
          )}

          {workspace === 'ablations' && (
            <Suspense fallback={<div className="empty-state">{lang === 'zh' ? '加载消融工作区...' : 'Loading Ablations...'}</div>}>
              {ablationsData ? (
                <AblationsView
                  suitesInput={ablationsData.ablations.suites}
                  labs={labsList}
                  verticalTracks={labsData?.vertical_tracks}
                  labsLoading={labsLoading}
                  initialSub={subView}
                  initialSuiteId={params.get('suite')}
                  initialLabId={params.get('lab')}
                  lang={lang}
                  theme={theme}
                  onRequestLabs={() => ensureLabs()}
                  onSubChange={(next) => handleSubChange('ablations', next)}
                />
              ) : !loadErrors.ablations ? (
                <div className="empty-state">{lang === 'zh' ? '正在按需获取 20 套消融矩阵...' : 'Fetching 20 controlled ablation suites...'}</div>
              ) : null}
            </Suspense>
          )}

          {workspace === 'scaling' && (
            <Suspense fallback={<div className="empty-state">{lang === 'zh' ? '加载缩放与系统边界...' : 'Loading Scaling & Systems...'}</div>}>
              {scalingData ? (
                <ScalingSystemsView
                  scaling={scalingData.scaling.results}
                  scalingScope={scalingData.scaling.scope}
                  mup={scalingData.mup}
                  systems={scalingData.systems}
                  t2={t2Data}
                  t3={t3Data}
                  universalRef={scalingData.universal_scaling_reference}
                  fixedTpp={fixedTppData}
                  kernelCapabilities={scalingData.systems.kernel_capabilities}
                  initialHardwareId={params.get('hw')}
                  initialSubTab={subView}
                  lang={lang}
                  onRequestClusterManifests={() => ensureClusterManifests()}
                  onSubChange={(next) => handleSubChange('scaling', next)}
                />
              ) : !loadErrors.scaling ? (
                <div className="empty-state">{lang === 'zh' ? '正在获取扩展律与 Roofline 数据...' : 'Fetching scaling laws and systems rooflines...'}</div>
              ) : null}
            </Suspense>
          )}

          {workspace === 'architectures' && (
            <Suspense fallback={<div className="empty-state">{lang === 'zh' ? '加载架构图谱...' : 'Loading Architectures...'}</div>}>
              <ArchitecturesWorkspace
                presets={atlasData?.presets ?? []}
                pluginsInput={atlasData?.plugins ?? []}
                engineeringRules={atlasData?.engineering_rules ?? []}
                designTimeline={atlasData?.design_timeline ?? []}
                runs={runs}
                arenaCards={arenaCards}
                verticalTracks={labsData?.vertical_tracks}
                atlasLoading={atlasLoading}
                arenaLoading={arenaLoading}
                activeFamily={activeFamily}
                pinned={pinned}
                composerPreset={composerPreset}
                initialSubView={subView}
                initialSection={params.get('section')}
                lang={lang}
                theme={theme}
                onPinPreset={handleTogglePin}
                onOpenDossier={(name) => setDossierPresetName(name)}
                onSelectComposerPreset={(preset) => setComposerPreset(preset)}
                onSelectArenaCard={(card) => setSelectedCard(card)}
                onResetFamily={() => setActiveFamily('all')}
                onRequestAtlas={() => ensureAtlas()}
                onRequestArena={() => ensureArena()}
                onSubChange={(next) => handleSubChange('architectures', next)}
              />
            </Suspense>
          )}

          <footer style={{ marginTop: 40, paddingTop: 16, borderTop: '1px solid var(--line)', display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10, fontSize: 12.5, color: 'var(--muted)' }}>
            <span>{t(lang, 'footerLeft')}</span>
            <span className="mono">{t(lang, 'footerRight')} {coreData?.schema ?? 'lmhub-core-results-v2'}</span>
          </footer>
        </main>

        <CompareTray
          pinned={pinned}
          runs={runs}
          lang={lang}
          onAddAnchor={() => setPinned((p) => addComparePreset(p, 'dense_gqa'))}
          onRemove={(name) => setPinned((p) => p.filter((x) => x !== name))}
          onClear={() => setPinned([])}
          onOpen={() => setCompareOpen(true)}
        />
      </div>

      {/* Overlays mounted cleanly outside inert #obs-app-root */}
      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        index={searchIndex}
        lang={lang}
        onPick={handlePalettePick}
      />

      <ArchitectureDossier
        open={Boolean(dossierPresetName)}
        loading={atlasLoading}
        presetName={dossierPresetName}
        preset={dossierPresetName ? presetMap.get(dossierPresetName) ?? null : null}
        run={dossierPresetName ? runs.find((r) => r.preset === dossierPresetName) ?? null : null}
        anchorPreset={presetMap.get('dense_gqa') ?? null}
        pinned={dossierPresetName ? pinned.includes(dossierPresetName) : false}
        lang={lang}
        onClose={() => {
          setDossierPresetName(null);
          replaceHashParams({ preset: undefined });
        }}
        onCompare={handleTogglePin}
        onOpenComposer={(p) => {
          setComposerPreset(p);
          setDossierPresetName(null);
          navigateWorkspace('architectures', { sub: 'composer' });
        }}
      />

      <ProtocolModal
        open={protocolOpen}
        fingerprint={coreData?.isoflop.dataset?.revision ? String(coreData.isoflop.dataset.revision) : 't0-v2-protocol'}
        scope={coreData?.isoflop.scope ?? 'Compute-matched T0-v2 reference protocol (±1% preflight, ±2% cumulative FLOPs).'}
        lang={lang}
        onClose={() => setProtocolOpen(false)}
      />

      <DisclosureModal
        card={selectedCard}
        lang={lang}
        onClose={() => setSelectedCard(null)}
        onOpenDrawer={(name) => setDossierPresetName(name)}
      />

      {compareOpen && (
        <Suspense fallback={null}>
          <CompareModal
            open={compareOpen}
            names={pinned}
            presets={presetMap}
            runs={runs}
            lang={lang}
            theme={theme}
            onClose={() => setCompareOpen(false)}
            onRemove={(name) => setPinned((p) => p.filter((x) => x !== name))}
          />
        </Suspense>
      )}
    </>
  );
};

export default App;
