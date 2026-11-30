import React, { useEffect, useMemo, useRef, useState, useSyncExternalStore, lazy, Suspense } from 'react';
import type {
  ArenaCard,
  BenchmarkData,
  IsoFlopRow,
  Lang,
  PresetRecord,
  ResearchAtlas,
  T2WeightsManifest,
  T3ScalingManifest,
  TabId,
  Theme,
} from './lib/types';
import {
  parseArenaCards,
  parseBenchmarkData,
  parseResearchAtlas,
  parseT2Scaling,
  parseT3Scaling,
} from './lib/schemas';
import { familyLabel, TAB_META, t } from './lib/i18n';
import { FAMILY_ORDER, toneForFamily } from './lib/palette';
import { HARDWARE } from './lib/roofline';
import { COMPOSER_OPTIMIZERS } from './lib/composerConfig';
import { Constellation } from './components/Constellation';
import { ResultsWorkbench } from './components/ResultsWorkbench';
import { LeaderboardView } from './components/LeaderboardView';
import { parseHash, docsUrl, compareNames } from './lib/routes';
import { CompareTray } from './components/CompareTray';
import { CommandPalette } from './components/CommandPalette';
const AblationsView = lazy(() => import('./components/AblationsView').then(m => ({ default: m.AblationsView })));
const ArenaGymView = lazy(() => import('./components/ArenaGymView').then(m => ({ default: m.ArenaGymView })));
const ScalingSystemsView = lazy(() => import('./components/ScalingSystemsView').then(m => ({ default: m.ScalingSystemsView })));
const ModelAtlasView = lazy(() => import('./components/ModelAtlasView').then(m => ({ default: m.ModelAtlasView })));
const ModelDrawer = lazy(() => import('./components/Modals').then(m => ({ default: m.ModelDrawer })));
const ExperimentModal = lazy(() => import('./components/Modals').then(m => ({ default: m.ExperimentModal })));
const ProtocolModal = lazy(() => import('./components/Modals').then(m => ({ default: m.ProtocolModal })));
const DisclosureModal = lazy(() => import('./components/Modals').then(m => ({ default: m.DisclosureModal })));
const AutopilotReceiptModal = lazy(() => import('./components/Modals').then(m => ({ default: m.AutopilotReceiptModal })));
const CompareModal = lazy(() => import('./components/CompareModal').then(m => ({ default: m.CompareModal })));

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
    () => '#results',
  );
  const { tab, params: hashParams } = useMemo(() => parseHash(hashStr), [hashStr]);

  const [lang, setLang] = useState<Lang>(() => {
    const saved = window.localStorage.getItem('lmhub_lang');
    return saved === 'zh' ? 'zh' : 'en';
  });
  const [theme, setTheme] = useState<Theme>(() => {
    const saved = window.localStorage.getItem('lmhub_theme');
    return saved === 'dark' || (!saved && window.matchMedia('(prefers-color-scheme: dark)').matches) ? 'dark' : 'light';
  });
  const [family, setFamily] = useState<string>('all');

  const [benchmark, setBenchmark] = useState<BenchmarkData | null>(null);
  const [atlas, setAtlas] = useState<ResearchAtlas | null>(null);
  const [t2File, setT2File] = useState<T2WeightsManifest | null>(null);
  const [t3, setT3] = useState<T3ScalingManifest | null>(null);
  const [arenaCards, setArenaCards] = useState<ArenaCard[]>([]);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [drawerPreset, setDrawerPreset] = useState<PresetRecord | null>(null);
  const [selectedRun, setSelectedRun] = useState<IsoFlopRow | null>(null);
  const [selectedCard, setSelectedCard] = useState<ArenaCard | null>(null);
  const [protocolOpen, setProtocolOpen] = useState(false);
  const [receiptOpen, setReceiptOpen] = useState(false);
  const [composerPreset, setComposerPreset] = useState<PresetRecord | null>(null);

  const [pinned, setPinned] = useState<string[]>([]);
  const [compareOpen, setCompareOpen] = useState(false);
  const pinPreset = (name: string) => setPinned(current => current.includes(name) || current.length >= 3 ? current : [...current, name]);
  useEffect(() => {
    const parsed = parseHash(hashStr).params;
    if (parsed.get('run') || parsed.get('preset')) {
      setFamily('all');
    }
  }, [hashStr]);

  useEffect(() => {
    if (!atlas) return;
    const name = hashParams.get('preset');
    if (tab === 'atlas') setDrawerPreset(name ? atlas.presets.find(p => p.name === name) ?? null : null);
    const compare = hashParams.get('compare');
    if (compare) {
      const names = compareNames(compare).filter(name => atlas.presets.some(p => p.name === name));
      setPinned(names); setCompareOpen(names.length >= 2);
    }
  }, [hashStr, atlas, hashParams, tab]);

  const tabsRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    window.localStorage.setItem('lmhub_theme', theme);
  }, [theme]);

  useEffect(() => {
    const presetCount = atlas?.preset_count ?? 244;
    const optCount = atlas?.landscape?.optimizer_count ?? COMPOSER_OPTIMIZERS.length;
    const labCount = benchmark?.conjectures?.lab_count ?? 42;
    document.documentElement.setAttribute('lang', lang === 'zh' ? 'zh-CN' : 'en');
    document.title = lang === 'zh'
      ? `LM Hub 观测台 V0.5 · ${presetCount} 种架构、${optCount} 种优化器、${labCount} 项实验`
      : `LM Hub Observatory V0.5 · ${presetCount} Architectures, ${optCount} Optimizers, ${labCount} Labs`;
    window.localStorage.setItem('lmhub_lang', lang);
  }, [lang, atlas, benchmark]);

  useEffect(() => {
    const activeBtn = tabsRef.current?.querySelector('.tab-btn.active');
    if (activeBtn instanceof HTMLElement) {
      activeBtn.scrollIntoView({ inline: 'nearest', block: 'nearest' });
    }
  }, [tab]);

  useEffect(() => {
    let active = true;
    const optionalT2Glob = (
      import.meta as unknown as {
        glob?: (pattern: string) => Record<string, () => Promise<{ default: unknown }>>;
      }
    ).glob?.('./data/t2_50b.json');
    const optionalT2Loader = optionalT2Glob?.['./data/t2_50b.json'];

    Promise.all([
      import('./data/benchmark_data.json'),
      import('./data/research_atlas.json'),
      import('./data/t3_scaling.json'),
      import('./data/arena_cards.json'),
      optionalT2Loader ? optionalT2Loader().catch(() => null) : Promise.resolve(null),
    ])
      .then(([bMod, aMod, t3Mod, arMod, t2Mod]) => {
        if (!active) return;
        setBenchmark(parseBenchmarkData(bMod.default));
        setAtlas(parseResearchAtlas(aMod.default));
        setT3(parseT3Scaling(t3Mod.default));
        setArenaCards(parseArenaCards(arMod.default));
        if (t2Mod && typeof t2Mod === 'object' && 'default' in t2Mod) {
          setT2File(parseT2Scaling(t2Mod.default));
        }
        void import('./components/Modals');
      })
      .catch((err) => {
        if (!active) return;
        setLoadError(String(err));
      });
    return () => {
      active = false;
    };
  }, []);

  const navigateTab = (next: TabId, query = '') => {
    const targetHash = query ? `#${next}?${query}` : `#${next}`;
    if (window.location.hash !== targetHash) {
      window.location.hash = targetHash;
    }
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const presetMap = useMemo(() => {
    const map = new Map<string, PresetRecord>();
    for (const p of atlas?.presets ?? []) {
      map.set(p.name, p);
    }
    return map;
  }, [atlas]);

  const runs = benchmark?.isoflop?.results ?? [];
  const baseline = runs.find((r) => r.preset === 'dense_gqa');
  const protocolFingerprint =
    benchmark?.protocol_fingerprint ??
    runs[0]?.protocol_fingerprint ??
    t3?.protocol_fingerprint ??
    '00000000';
  const protocolScope =
    benchmark?.protocol_scope ??
    benchmark?.isoflop?.cost_scope ??
    'Compute-matched T0 Micro-CPU reference suite.';
  const schemaLabel = benchmark?.schema ?? `isoflop-${benchmark?.isoflop?.tier ?? 'T0'}`;

  const presentFamilies = useMemo(() => {
    const src =
      tab === 'atlas'
        ? (atlas?.presets ?? []).map((p) => p.family)
        : runs.map((r) => presetMap.get(r.preset)?.family ?? 'others');
    const set = new Set<string>(src);
    if (runs.some((r) => r.preset === 'dense_gqa')) set.add('baseline');
    return FAMILY_ORDER.filter((f) => set.has(f));
  }, [tab, atlas, runs, presetMap]);

  useEffect(() => {
    if (family !== 'all' && !presentFamilies.includes(family as (typeof FAMILY_ORDER)[number])) {
      setFamily('all');
    }
  }, [family, presentFamilies]);

  const suiteCount = benchmark
    ? (benchmark.ablations?.suite_count ?? (Array.isArray(benchmark.ablations?.suites)
      ? benchmark.ablations.suites.length
      : Object.keys(benchmark.ablations?.suites ?? {}).length))
    : 14;
  const hwCount = benchmark
    ? (benchmark.hardware_count ?? benchmark.systems.hardware?.length ?? benchmark.hardware?.length ?? atlas?.landscape?.hardware_count ?? atlas?.hardware_count ?? HARDWARE.length)
    : HARDWARE.length;
  const t2Manifest = t2File ?? benchmark?.t2_50b ?? atlas?.t2_50b;
  const kernelCapabilities = benchmark?.kernel_capabilities ?? benchmark?.vertical_tracks?.kernel_capabilities ?? benchmark?.systems?.kernel_capabilities ?? atlas?.kernel_capabilities;

  const openDrawerByName = (name: string) => {
    const found = presetMap.get(name);
    if (found) setDrawerPreset(found);
  };

  const countText = useMemo(() => {
    if (!benchmark || !atlas) return '';
    if (tab === 'atlas') {
      const n =
        family === 'all'
          ? atlas.presets.length
          : atlas.presets.filter((p) => p.family === family).length;
      return `${t(lang, 'showingCount')} ${n} ${t(lang, 'ofTotal')} ${atlas.presets.length} ${t(lang, 'presetsWord')}`;
    }
    if (tab === 'ablations') {
      const suiteCount = Array.isArray(benchmark.ablations?.suites)
        ? benchmark.ablations.suites.length
        : Object.keys(benchmark.ablations?.suites ?? {}).length;
      return `${benchmark.ablations.suite_count ?? suiteCount} ${lang === 'zh' ? '套实验' : 'suites'} · ${benchmark.conjectures.lab_count} ${lang === 'zh' ? '验证实验' : 'labs'}`;
    }
    if (tab === 'arena') {
      return `${arenaCards.length} ${lang === 'zh' ? '项记录' : 'entries'}`;
    }
    if (tab === 'scaling') {
      return `${t3?.cells.length ?? 0} T3 · ${benchmark.systems.hardware?.length ?? new Set(benchmark.systems.roofline.map(r => r.hw_id)).size} ${lang === 'zh' ? '加速器' : 'accelerators'}`;
    }
    const n =
      family === 'all'
        ? runs.length
        : runs.filter((r) => (presetMap.get(r.preset)?.family ?? 'others') === family).length;
    return `${t(lang, 'showingCount')} ${n} ${t(lang, 'ofTotal')} ${runs.length} ${t(lang, 'runsWord')}`;
  }, [benchmark, atlas, tab, family, runs, presetMap, lang, arenaCards.length, t3]);

  const docsHref = docsUrl(lang);

  return (
    <div className="dream-sky">
      <div className="wrap">
        <header className="topbar">
          <button type="button" className="brand" onClick={() => navigateTab('results')}>
            <span className="brand-mark">LM↗</span>
            <span>LM Hub</span>
            <span className="brand-sub">· {t(lang, 'brandSub')}</span>
          </button>

          <nav className="topbar-links" aria-label="Primary actions">
            <a className="nav-link" href={docsHref}>
              {t(lang, 'navDocs')}
            </a>
            <button type="button" className="nav-link" onClick={() => setProtocolOpen(true)}>
              {t(lang, 'navProtocol')}
            </button>
            <button type="button" className="nav-pill-btn receipt-btn" onClick={() => setReceiptOpen(true)}>
              {t(lang, 'navReceipt')}
            </button>
            <a
              className="nav-link"
              href="https://github.com/ZaychikLiu/lm-hub"
              target="_blank"
              rel="noreferrer"
            >
              {t(lang, 'navGitHub')} ↗
            </a>
            <button
              type="button"
              className="nav-cta-rose"
              onClick={() => navigateTab('atlas', 'section=contribute')}
            >
              {t(lang, 'navContribute')}
            </button>
            <button
              type="button"
              className="nav-pill-btn"
              aria-pressed={theme === 'dark'}
              onClick={() => setTheme((x) => (x === 'light' ? 'dark' : 'light'))}
            >
              {theme === 'light' ? t(lang, 'themeDark') : t(lang, 'themeLight')}
            </button>
            <button
              type="button"
              className="nav-pill-btn"
              onClick={() => setLang((l) => (l === 'en' ? 'zh' : 'en'))}
            >
              {t(lang, 'langToggle')}
            </button>
          </nav>
        </header>

        {loadError && (
          <div className="card" style={{ color: 'var(--rose)', marginBottom: 16 }}>
            Failed to load observatory data: {loadError}
          </div>
        )}

        <main>
          {!benchmark || !atlas || !t3 ? (
            <div className="card" style={{ padding: 36, textAlign: 'center', color: 'var(--muted)' }}>
              {lang === 'zh' ? '正在加载观测台数据...' : 'Loading observatory telemetry...'}
            </div>
          ) : (
            <>
              {tab === 'results' && (
                <section className="observatory-hero">
                  <img src="./brand/observatory-hero.svg" alt="" className="hero-backdrop" aria-hidden="true" />
                  <div>
                    <div className="hero-eyebrow">{t(lang, 'heroEyebrow')}</div>
                    <h1>
                      {t(lang, 'heroTitlePrefix')}
                      <em>{t(lang, 'heroTitleEm')}</em>
                    </h1>
                    <p className="hero-lead">{t(lang, 'heroLead')}</p>

                    <div className="hero-stats">
                      <div className="hero-stat">
                        <strong>{atlas.preset_count}</strong>
                        <span>{t(lang, 'statPresets')}</span>
                      </div>
                      <div className="hero-stat">
                        <strong>{atlas.landscape.optimizer_count}</strong>
                        <span>{t(lang, 'statOptimizers')}</span>
                      </div>
                      <div className="hero-stat">
                        <strong>{hwCount}</strong>
                        <span>{t(lang, 'statHardware')}</span>
                      </div>
                      <div className="hero-stat">
                        <strong>{benchmark.conjectures.lab_count}</strong>
                        <span>{t(lang, 'statLabs')}</span>
                      </div>
                      <div className="hero-stat">
                        <strong>{atlas.plugin_count} · {suiteCount}</strong>
                        <span>{t(lang, 'statPlugins')} · {t(lang, 'statAblations')}</span>
                      </div>
                    </div>

                    <div className="hero-actions">
                      <button
                        type="button"
                        className="btn-primary"
                        onClick={() => setProtocolOpen(true)}
                      >
                        {t(lang, 'ctaProtocol')}
                      </button>
                      <button
                        type="button"
                        className="btn-secondary"
                        onClick={() => navigateTab('leaderboard')}
                      >
                        {t(lang, 'ctaLeaderboard')}
                      </button>
                      <a className="btn-secondary" href={docsHref}>
                        {t(lang, 'ctaDocs')}
                      </a>
                    </div>
                  </div>

                  <Constellation
                    runs={runs}
                    presets={presetMap}
                    activeFamily={family}
                    lang={lang}
                    theme={theme}
                    onSelectPreset={openDrawerByName}
                    onPinPreset={pinPreset}
                  />
                </section>
              )}

              <nav className="workspace-navigation" aria-label="Observatory navigation">
                <div className="workspace-nav-inner">
                  <div ref={tabsRef} className="tabs" role="tablist" aria-label="Observatory workspaces">
                    {TAB_META.map((item) => (
                      <button
                        key={item.id}
                        id={`tab-${item.id}`}
                        type="button"
                        role="tab"
                        aria-selected={tab === item.id}
                        aria-controls={`panel-${item.id}`}
                        className={`tab-btn ${tab === item.id ? 'active' : ''}`}
                        onClick={() => navigateTab(item.id)}
                      >
                        {item.num} {item[lang]}
                      </button>
                    ))}
                  </div>

                  <div className="workspace-count">{countText}</div>
                </div>

                {/* Persistent Honest 3-Tier Scope Bar */}
                <div className="tier-scope-bar">
                  <div className="tier-pills">
                    <button
                      type="button"
                      className={`tier-pill ${tab !== 'scaling' ? 'active' : ''}`}
                      onClick={() => navigateTab('results')}
                    >
                      {t(lang, 'tierT0')}
                    </button>
                    <button
                      type="button"
                      className={`tier-pill open-cell ${tab === 'scaling' && hashParams.get('sub') === 't2' ? 'active' : ''}`}
                      onClick={() => navigateTab('scaling', 'sub=t2')}
                    >
                      {t(lang, 'tierT2')}
                    </button>
                    <button
                      type="button"
                      className={`tier-pill open-cell ${tab === 'scaling' && hashParams.get('sub') !== 't2' ? 'active' : ''}`}
                      onClick={() => navigateTab('scaling', 'sub=t3')}
                    >
                      {t(lang, 'tierT3')}
                    </button>
                  </div>
                  <span style={{ color: 'var(--muted)' }}>
                    {t(lang, 'tierNote')}
                  </span>
                </div>

                {(tab === 'results' || tab === 'leaderboard' || tab === 'atlas') && (
                  <div className="workspace-filters">
                    <button
                      type="button"
                      aria-pressed={family === 'all'}
                      className={`filter-pill ${family === 'all' ? 'active' : ''}`}
                      onClick={() => setFamily('all')}
                    >
                      {familyLabel('all', lang)}
                    </button>
                    {presentFamilies.map((fam) => {
                      const tone = toneForFamily(fam, theme);
                      return (
                        <button
                          key={fam}
                          type="button"
                          aria-pressed={family === fam}
                          className={`filter-pill ${family === fam ? 'active' : ''}`}
                          style={
                            {
                              '--pill-ink': tone.ink,
                              '--pill-soft': tone.soft,
                            } as React.CSSProperties
                          }
                          onClick={() => setFamily(fam)}
                        >
                          <span className="filter-dot" style={{ background: tone.ink }} />
                          <span>{familyLabel(fam, lang)}</span>
                        </button>
                      );
                    })}
                  </div>
                )}
              </nav>

              <Suspense fallback={<div className="card" role="status">{lang === 'zh' ? '正在加载工作区…' : 'Loading workspace…'}</div>}>
              <div id={`panel-${tab}`} role="tabpanel" aria-labelledby={`tab-${tab}`}>
                {tab === 'results' && (
                  <ResultsWorkbench
                    runs={runs}
                    onPinPreset={pinPreset}
                    baseline={baseline}
                    presets={presetMap}
                    optimizers={benchmark.optimizers?.results ?? []}
                    parity={benchmark.parity?.results ?? []}
                    precision={benchmark.parity.precision}
                    precisionScope={benchmark.parity.precision_scope}
                    activeFamily={family}
                    costScope={benchmark.isoflop?.cost_scope}
                    initialRunId={hashParams.get('run')}
                    lang={lang}
                    theme={theme}
                    onSelectRun={setSelectedRun}
                    onOpenDrawer={openDrawerByName}
                    onResetFamily={() => setFamily('all')}
                  />
                )}

                {tab === 'leaderboard' && (
                  <LeaderboardView
                    runs={runs}
                    presets={presetMap}
                    activeFamily={family}
                    lang={lang}
                    theme={theme}
                    onSelectRun={setSelectedRun}
                    onOpenDrawer={openDrawerByName}
                    onCompareRun={pinPreset}
                    onResetFamily={() => setFamily('all')}
                  />
                )}

                {tab === 'ablations' && (
                  <AblationsView
                    initialSuiteId={hashParams.get('suite')}
                    initialLabId={hashParams.get('lab')}
                    suitesInput={benchmark.ablations?.suites ?? []}
                    labsInput={benchmark.conjectures?.labs ?? []}
                    verticalTracks={benchmark.vertical_tracks}
                    lang={lang}
                  />
                )}

                {tab === 'arena' && (
                  <ArenaGymView
                    cards={arenaCards}
                    verticalTracks={benchmark.vertical_tracks}
                    lang={lang}
                    onSelectCard={setSelectedCard}
                    onOpenDrawer={openDrawerByName}
                  />
                )}

                {tab === 'scaling' && (
                  <ScalingSystemsView
                    initialHardwareId={hashParams.get('hardware')}
                    scaling={benchmark.scaling?.results ?? []}
                    scalingScope={benchmark.scaling?.scope}
                    mup={benchmark.mup}
                    systems={benchmark.systems}
                    t2={t2Manifest}
                    t3={t3}
                    kernelCapabilities={kernelCapabilities}
                    presets={atlas.presets}
                    composerPreset={composerPreset}
                    initialSubTab={
                      hashParams.get('sub') === 'systems'
                        ? 'systems'
                        : hashParams.get('sub') === 'composer'
                          ? 'composer'
                          : hashParams.get('sub') === 't2'
                            ? 't2'
                            : hashParams.get('sub') === 't3'
                              ? 't3'
                              : undefined
                    }
                    lang={lang}
                    onNavigateContribute={(cellId) =>
                      navigateTab('atlas', cellId ? `section=contribute&cell=${encodeURIComponent(cellId)}` : 'section=contribute')
                    }
                  />
                )}

                {tab === 'atlas' && (
                  <ModelAtlasView
                    presets={atlas.presets}
                    pluginsInput={atlas.plugins}
                    engineeringRules={atlas.engineering_rules}
                    designTimeline={atlas.design_timeline}
                    runs={runs}
                    t3={t3}
                    activeFamily={family}
                    initialRuleId={hashParams.get('rule')}
                    initialSection={hashParams.get('section')}
                    initialCellId={hashParams.get('cell')}
                    lang={lang}
                    theme={theme}
                    onSelectPreset={openDrawerByName}
                    onPinPreset={pinPreset}
                    onCompareRun={pinPreset}
                    onResetFamily={() => setFamily('all')}
                  />
                )}
              </div>
              </Suspense>
            </>
          )}
        </main>

        {benchmark && atlas && (
          <>
            <footer className="site-footer">
              <span>{t(lang, 'footerLeft')}</span>
              <span className="mono">
                {t(lang, 'footerRight')} {schemaLabel} · {atlas.schema} · #{protocolFingerprint.slice(0, 8)}
              </span>
            </footer>

            <CommandPalette atlas={atlas} benchmark={benchmark} lang={lang} />
            <CompareTray names={pinned} lang={lang} onRemove={name => setPinned(current => current.filter(p => p !== name))} onClear={() => setPinned([])} onOpen={() => setCompareOpen(true)} />
            <Suspense fallback={<div role="status">{lang === 'zh' ? '正在加载…' : 'Loading…'}</div>}>
            {compareOpen && <CompareModal names={pinned} presets={presetMap} runs={runs} lang={lang} onClose={() => setCompareOpen(false)} />}
            {drawerPreset && <ModelDrawer
              onPinPreset={pinPreset}
              preset={drawerPreset}
              run={drawerPreset ? runs.find((r) => r.preset === drawerPreset.name) : undefined}
              lang={lang}
              theme={theme}
              onClose={() => {
                setDrawerPreset(null);
                if (hashParams.get('preset')) navigateTab('atlas');
              }}
              onLoadInComposer={(p) => {
                setComposerPreset(p);
                navigateTab('scaling', 'sub=composer');
              }}
            />

            }
            {selectedRun && <ExperimentModal
              run={selectedRun}
              baseline={baseline}
              preset={selectedRun ? presetMap.get(selectedRun.preset) : undefined}
              lang={lang}
              onClose={() => setSelectedRun(null)}
              onOpenDrawer={openDrawerByName}
            />

            }
            {protocolOpen && <ProtocolModal
              open={protocolOpen}
              fingerprint={protocolFingerprint}
              scope={protocolScope}
              lang={lang}
              onClose={() => setProtocolOpen(false)}
            />

            }
            {selectedCard && <DisclosureModal
              card={selectedCard}
              lang={lang}
              onClose={() => setSelectedCard(null)}
              onOpenDrawer={openDrawerByName}
            />
            }
            {receiptOpen && <AutopilotReceiptModal
              open={receiptOpen}
              atlas={atlas}
              benchmark={benchmark}
              lang={lang}
              onClose={() => setReceiptOpen(false)}
            />
            }
            </Suspense>
          </>
        )}
      </div>
    </div>
  );
};

export default App;
