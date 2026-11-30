import React, { useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import type {
  BenchmarkData,
  IsoFlopRow,
  Lang,
  PresetRecord,
  ResearchAtlas,
  TabId,
  Theme,
} from './lib/types';
import { familyLabel, TAB_META, t } from './lib/i18n';
import { FAMILY_ORDER, toneForFamily } from './lib/palette';
import { Constellation } from './components/Constellation';
import { ResultsWorkbench } from './components/ResultsWorkbench';
import { LeaderboardView } from './components/LeaderboardView';
import { AblationsView } from './components/AblationsView';
import { ScalingSystemsView } from './components/ScalingSystemsView';
import { ModelAtlasView } from './components/ModelAtlasView';
import { DocsView } from './components/DocsView';
import { ExperimentModal, ModelDrawer, ProtocolModal } from './components/Modals';

const VALID_TABS = new Set<TabId>([
  'results',
  'leaderboard',
  'ablations',
  'scaling',
  'atlas',
  'docs',
]);

function readHashTab(): TabId {
  const raw = window.location.hash.replace('#', '').toLowerCase() as TabId;
  return VALID_TABS.has(raw) ? raw : 'results';
}

function subscribeHash(cb: () => void) {
  window.addEventListener('hashchange', cb);
  window.addEventListener('popstate', cb);
  return () => {
    window.removeEventListener('hashchange', cb);
    window.removeEventListener('popstate', cb);
  };
}

export const App: React.FC = () => {
  const tab = useSyncExternalStore(subscribeHash, readHashTab, () => 'results');
  const [lang, setLang] = useState<Lang>(() => {
    const saved = window.localStorage.getItem('lmhub_lang');
    return saved === 'zh' ? 'zh' : 'en';
  });
  const [theme, setTheme] = useState<Theme>(() => {
    const saved = window.localStorage.getItem('lmhub_theme');
    return saved === 'dark' ? 'dark' : 'light';
  });
  const [family, setFamily] = useState<string>('all');

  const [benchmark, setBenchmark] = useState<BenchmarkData | null>(null);
  const [atlas, setAtlas] = useState<ResearchAtlas | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [drawerPreset, setDrawerPreset] = useState<PresetRecord | null>(null);
  const [selectedRun, setSelectedRun] = useState<IsoFlopRow | null>(null);
  const [protocolOpen, setProtocolOpen] = useState(false);
  const [composerPreset, setComposerPreset] = useState<PresetRecord | null>(null);

  const tabsRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    window.localStorage.setItem('lmhub_theme', theme);
  }, [theme]);

  useEffect(() => {
    document.documentElement.setAttribute('lang', lang === 'zh' ? 'zh-CN' : 'en');
    window.localStorage.setItem('lmhub_lang', lang);
  }, [lang]);

  useEffect(() => {
    const activeBtn = tabsRef.current?.querySelector('.tab-btn.active');
    if (activeBtn instanceof HTMLElement) {
      activeBtn.scrollIntoView({ inline: 'nearest', block: 'nearest' });
    }
  }, [tab]);

  useEffect(() => {
    let active = true;
    Promise.all([
      import('./data/benchmark_data.json'),
      import('./data/research_atlas.json'),
    ])
      .then(([bMod, aMod]) => {
        if (!active) return;
        setBenchmark(bMod.default as unknown as BenchmarkData);
        setAtlas(aMod.default as unknown as ResearchAtlas);
      })
      .catch((err) => {
        if (!active) return;
        setLoadError(String(err));
      });
    return () => {
      active = false;
    };
  }, []);

  const navigateTab = (next: TabId) => {
    if (window.location.hash !== `#${next}`) {
      window.location.hash = `#${next}`;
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
    const n =
      family === 'all'
        ? runs.length
        : runs.filter((r) => (presetMap.get(r.preset)?.family ?? 'others') === family).length;
    return `${t(lang, 'showingCount')} ${n} ${t(lang, 'ofTotal')} ${runs.length} ${t(lang, 'runsWord')}`;
  }, [benchmark, atlas, tab, family, runs, presetMap, lang]);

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
            <button type="button" className="nav-link" onClick={() => navigateTab('docs')}>
              {t(lang, 'navDocs')}
            </button>
            <button type="button" className="nav-link" onClick={() => setProtocolOpen(true)}>
              {t(lang, 'navProtocol')}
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
          <div className="card" style={{ color: 'var(--rose)' }}>
            Failed to load observatory data: {loadError}
          </div>
        )}

        <main>
          {!benchmark || !atlas ? (
            <div className="card" style={{ padding: 36, textAlign: 'center', color: 'var(--muted)' }}>
              {lang === 'zh' ? '正在加载观测台数据...' : 'Loading observatory telemetry...'}
            </div>
          ) : (
            <>
              {/* Hero rendered ONLY on Results view */}
              {tab === 'results' && (
                <section className="observatory-hero">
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
                        <strong>{atlas.plugin_count}</strong>
                        <span>{t(lang, 'statPlugins')}</span>
                      </div>
                      <div className="hero-stat">
                        <strong>{atlas.landscape.ablation_suite_count}</strong>
                        <span>{t(lang, 'statAblations')}</span>
                      </div>
                      <div className="hero-stat">
                        <strong>{atlas.landscape.conjecture_lab_count}</strong>
                        <span>{t(lang, 'statLabs')}</span>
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
                    </div>
                  </div>

                  <Constellation
                    runs={runs}
                    presets={presetMap}
                    lang={lang}
                    theme={theme}
                    onSelectPreset={openDrawerByName}
                  />
                </section>
              )}

              {/* Sticky Workspace Navigation */}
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

              <div id={`panel-${tab}`} role="tabpanel" aria-labelledby={`tab-${tab}`}>
                {tab === 'results' && (
                  <ResultsWorkbench
                    runs={runs}
                    baseline={baseline}
                    presets={presetMap}
                    optimizers={benchmark.optimizers?.results ?? []}
                    parity={benchmark.parity?.results ?? []}
                    activeFamily={family}
                    lang={lang}
                    theme={theme}
                    onSelectRun={setSelectedRun}
                    onOpenDrawer={openDrawerByName}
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
                  />
                )}

                {tab === 'ablations' && (
                  <AblationsView
                    suitesInput={benchmark.ablations?.suites ?? []}
                    labsInput={benchmark.conjectures?.labs ?? []}
                    verticalTracks={benchmark.vertical_tracks}
                    lang={lang}
                  />
                )}

                {tab === 'scaling' && (
                  <ScalingSystemsView
                    scaling={benchmark.scaling?.results ?? []}
                    mup={benchmark.mup}
                    systems={benchmark.systems}
                    presets={atlas.presets}
                    composerPreset={composerPreset}
                    lang={lang}
                  />
                )}

                {tab === 'atlas' && (
                  <ModelAtlasView
                    presets={atlas.presets}
                    pluginsInput={atlas.plugins}
                    activeFamily={family}
                    lang={lang}
                    theme={theme}
                    onSelectPreset={openDrawerByName}
                  />
                )}

                {tab === 'docs' && <DocsView atlas={atlas} lang={lang} />}
              </div>
            </>
          )}
        </main>

        {benchmark && atlas && (
          <>
            <footer className="site-footer">
              <span>{t(lang, 'footerLeft')}</span>
              <span className="mono">
                {t(lang, 'footerRight')} {benchmark.schema} · {atlas.schema} · #{benchmark.protocol_fingerprint.slice(0, 8)}
              </span>
            </footer>

            <ModelDrawer
              preset={drawerPreset}
              run={drawerPreset ? runs.find((r) => r.preset === drawerPreset.name) : undefined}
              lang={lang}
              theme={theme}
              onClose={() => setDrawerPreset(null)}
              onLoadInComposer={(p) => {
                setComposerPreset(p);
                navigateTab('scaling');
              }}
            />

            <ExperimentModal
              run={selectedRun}
              baseline={baseline}
              preset={selectedRun ? presetMap.get(selectedRun.preset) : undefined}
              lang={lang}
              onClose={() => setSelectedRun(null)}
              onOpenDrawer={openDrawerByName}
            />

            <ProtocolModal
              open={protocolOpen}
              fingerprint={benchmark.protocol_fingerprint}
              scope={benchmark.protocol_scope}
              lang={lang}
              onClose={() => setProtocolOpen(false)}
            />
          </>
        )}
      </div>
    </div>
  );
};

export default App;
