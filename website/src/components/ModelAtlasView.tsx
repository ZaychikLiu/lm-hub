import React, { useEffect, useMemo, useState } from 'react';
import type { IsoFlopRow, Lang, PluginRecord, PresetRecord, T3ScalingManifest, Theme } from '../lib/types';
import { familyLabel, t } from '../lib/i18n';
import { toneForFamily } from '../lib/palette';
import { fmtBytes, fmtCount, fmtFlops, fmtNum } from '../lib/math';
import { ArchDiagram } from './ArchDiagram';
import { MechanismStudio } from './MechanismStudio';

interface ModelAtlasViewProps {
  presets: PresetRecord[];
  pluginsInput: Record<string, PluginRecord> | PluginRecord[];
  runs: IsoFlopRow[];
  t3: T3ScalingManifest;
  activeFamily: string;
  initialSection?: string | null;
  initialCellId?: string | null;
  lang: Lang;
  theme: Theme;
  onSelectPreset: (presetName: string) => void;
  onCompareRun: (presetName: string) => void;
  onResetFamily: () => void;
}

const PAGE_SIZE = 9;
const REPO = 'https://github.com/ZaychikLiu/lm-hub';

export const ModelAtlasView: React.FC<ModelAtlasViewProps> = ({
  presets,
  pluginsInput,
  runs,
  t3,
  activeFamily,
  initialSection,
  initialCellId,
  lang,
  theme,
  onSelectPreset,
  onCompareRun,
  onResetFamily,
}) => {
  const plugins = useMemo(
    () => (Array.isArray(pluginsInput) ? pluginsInput : Object.values(pluginsInput ?? {})),
    [pluginsInput],
  );
  const measuredMap = useMemo(() => new Map(runs.map((r) => [r.preset, r])), [runs]);
  const [query, setQuery] = useState('');
  const [page, setPage] = useState(0);
  const [selectedT3Cell, setSelectedT3Cell] = useState(initialCellId ?? t3.cells[0]?.id ?? 'dense_L16');
  const [copiedCmd, setCopiedCmd] = useState(false);

  useEffect(() => {
    if (initialCellId) setSelectedT3Cell(initialCellId);
  }, [initialCellId]);

  useEffect(() => {
    if (initialSection === 'contribute') {
      const el = document.getElementById('contribute-section');
      el?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }, [initialSection, initialCellId]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return presets.filter((p) => {
      if (activeFamily !== 'all' && p.family !== activeFamily) return false;
      if (!q) return true;
      return (
        p.name.toLowerCase().includes(q) ||
        p.title.toLowerCase().includes(q) ||
        p.tagline.toLowerCase().includes(q) ||
        p.key_mechanism.toLowerCase().includes(q) ||
        p.arxiv_id.toLowerCase().includes(q)
      );
    });
  }, [presets, activeFamily, query]);

  const pageCount = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const safePage = Math.min(page, pageCount - 1);
  const pageItems = filtered.slice(safePage * PAGE_SIZE, (safePage + 1) * PAGE_SIZE);

  const visiblePages = useMemo(() => {
    if (pageCount <= 7) return Array.from({ length: pageCount }, (_, i) => i);
    const out = new Set<number>([0, pageCount - 1, safePage, Math.max(0, safePage - 1), Math.min(pageCount - 1, safePage + 1)]);
    return Array.from(out).sort((a, b) => a - b);
  }, [pageCount, safePage]);

  const cliSnippet = `python3 -m lmhub train --preset dense_gqa --steps 60 --out runs/${selectedT3Cell}\npython3 -m lmhub audit-run runs/${selectedT3Cell} --output audit.json\npython3 -m lmhub export-run --run-dir runs/${selectedT3Cell} --run-id ${selectedT3Cell} --title "${selectedT3Cell}" --method-id ${selectedT3Cell.split('_')[0]} --audit-path audit.json`;

  const handleCopyCli = () => {
    navigator.clipboard?.writeText(cliSnippet).then(() => {
      setCopiedCmd(true);
      window.setTimeout(() => setCopiedCmd(false), 1800);
    });
  };

  return (
    <section className="section-block">
      <div className="section-head">
        <div>
          <div className="section-eyebrow">{t(lang, 'atlasEyebrow')}</div>
          <h1>
            {t(lang, 'atlasTitlePrefix')}
            <em>{t(lang, 'atlasTitleEm')}</em>
          </h1>
          <p className="section-desc">{t(lang, 'atlasDesc')}</p>
        </div>

        <input
          type="search"
          className="search-input"
          placeholder={t(lang, 'searchPlaceholder')}
          aria-label={t(lang, 'searchPlaceholder')}
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            setPage(0);
          }}
        />
      </div>

      {pageItems.length === 0 ? (
        <div className="empty-state" style={{ marginBottom: 24 }}>
          <p>{t(lang, 'noResults')}</p>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => {
              setQuery('');
              setPage(0);
              onResetFamily();
            }}
          >
            {t(lang, 'resetFilter')}
          </button>
        </div>
      ) : (
        <>
          <div className="three-col">
            {pageItems.map((p) => {
              const tone = toneForFamily(p.family, theme);
              const measured = measuredMap.get(p.name);
              return (
                <article
                  key={p.name}
                  className="card card-interactive"
                  role="button"
                  tabIndex={0}
                  onClick={() => onSelectPreset(p.name)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      onSelectPreset(p.name);
                    }
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6, marginBottom: 8, flexWrap: 'wrap' }}>
                    <span className="family-tag" style={{ background: tone.soft, color: tone.ink }}>
                      {familyLabel(p.family, lang)}
                    </span>
                    <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                      <span className={`status-badge ${measured ? 'ok' : 'info'}`}>
                        {measured ? t(lang, 'measuredT0') : t(lang, 'catalogOnly')}
                      </span>
                    </div>
                  </div>

                  <h2 style={{ margin: '0 0 2px', fontSize: 15.5, color: 'var(--ink-strong)' }}>
                    {p.title}
                  </h2>
                  <div className="mono" style={{ fontSize: 12, color: 'var(--muted)', marginBottom: 8 }}>
                    {p.name} {p.arxiv_id ? `· ${p.arxiv_id}` : ''}
                  </div>

                  <div style={{ marginBottom: 8, padding: '6px 8px', borderRadius: 10, background: 'var(--surface-tint)', border: '1px solid var(--line)' }}>
                    <ArchDiagram config={p.config_summary} family={p.family} accent={tone.ink} compact />
                  </div>

                  <p style={{ margin: '0 0 10px', fontSize: 12.5, color: 'var(--ink-soft)', minHeight: 38 }}>
                    {p.tagline}
                  </p>

                  <div className="multiple-kpis">
                    <div className="kpi-cell">
                      <span>{measured ? t(lang, 'valBpb') : t(lang, 'paramsActive')}</span>
                      <strong>
                        {measured ? fmtNum(measured.val_bpb, 3) : fmtCount(p.cost_audit.params_active)}
                      </strong>
                    </div>
                    <div className="kpi-cell">
                      <span>{t(lang, 'flopsPerTok')}</span>
                      <strong>{fmtFlops(p.cost_audit.flops_per_token)}</strong>
                    </div>
                    <div className="kpi-cell">
                      <span>{t(lang, 'kvPerTok')}</span>
                      <strong>{fmtBytes(p.cost_audit.kv_or_state_bytes_per_token)}</strong>
                    </div>
                  </div>

                  {measured && (
                    <div style={{ marginTop: 10, display: 'flex', justifyContent: 'flex-end' }} onClick={(e) => e.stopPropagation()}>
                      <button
                        type="button"
                        className="btn-secondary"
                        style={{ padding: '4px 10px', fontSize: 12 }}
                        onClick={() => onCompareRun(p.name)}
                      >
                        {t(lang, 'compareAction')} ↗
                      </button>
                    </div>
                  )}
                </article>
              );
            })}
          </div>

          <div className="pagination-bar" style={{ marginBottom: 24 }}>
            <span>
              {t(lang, 'pageWord')} {safePage + 1} / {pageCount} · {filtered.length} {t(lang, 'presetsWord')}
            </span>
            <div className="page-nums">
              <button
                type="button"
                className="btn-secondary"
                disabled={safePage === 0}
                onClick={() => setPage((x) => Math.max(0, x - 1))}
              >
                {t(lang, 'prevPage')}
              </button>
              {visiblePages.map((pIdx) => (
                <button
                  key={pIdx}
                  type="button"
                  className={`page-num-btn ${safePage === pIdx ? 'active' : ''}`}
                  onClick={() => setPage(pIdx)}
                >
                  {pIdx + 1}
                </button>
              ))}
              <button
                type="button"
                className="btn-secondary"
                disabled={safePage >= pageCount - 1}
                onClick={() => setPage((x) => Math.min(pageCount - 1, x + 1))}
              >
                {t(lang, 'nextPage')}
              </button>
            </div>
          </div>
        </>
      )}

      {/* Plugins Directory */}
      <details className="disclosure" open>
        <summary>
          <span>{t(lang, 'pluginsHeading')} ({plugins.length})</span>
          <span style={{ fontSize: 12.5, fontWeight: 400, color: 'var(--muted)' }}>
            {lang === 'zh' ? 'method.json 声明与钩子发现协议' : 'method.json manifest & hook protocol'}
          </span>
        </summary>
        <div className="disclosure-body">
          <div className="two-col" style={{ marginTop: 12 }}>
            {plugins.map((pl) => (
              <div key={String(pl.name)} className="card" style={{ padding: 14 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                  <strong className="mono" style={{ fontSize: 14, color: 'var(--ink-strong)' }}>
                    {String(pl.name)}
                  </strong>
                  <span className="status-badge ok">{familyLabel(String(pl.family ?? 'others'), lang)}</span>
                </div>
                <div style={{ fontSize: 13, color: 'var(--ink-soft)' }}>
                  {String(pl.description ?? pl.title ?? 'Drop-in method.json implementation under lmhub/methods/')}
                </div>
              </div>
            ))}
          </div>
        </div>
      </details>

      {/* Real 4-Mode Interactive Mechanism Studio */}
      <details className="disclosure" open>
        <summary>
          <span>{t(lang, 'studioHeading')}</span>
          <span style={{ fontSize: 12.5, fontWeight: 400, color: 'var(--muted)' }}>
            {lang === 'zh' ? '4 组步进式机理可视化' : '4 interactive mechanism visualizers'}
          </span>
        </summary>
        <div className="disclosure-body">
          <MechanismStudio lang={lang} />
        </div>
      </details>

      {/* Contribute & Claim-a-Cell Section */}
      <div id="contribute-section" className="card" style={{ marginTop: 20 }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 12, marginBottom: 12 }}>
          <div>
            <h2 style={{ margin: '0 0 4px', fontSize: 18, color: 'var(--ink-strong)' }}>
              {t(lang, 'contributeHeading')}
            </h2>
            <div style={{ fontSize: 13, color: 'var(--ink-soft)' }}>
              {lang === 'zh'
                ? '提交 drop-in 插件、验证实验或认领 10²⁰ FLOPs T3 扩展格子。'
                : 'Propose a drop-in method plugin, submit an audited T0/T3 run, or claim an open 10²⁰ FLOPs cell.'}
            </div>
          </div>

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
            <a className="btn-primary" href={`${REPO}/issues/new/choose`} target="_blank" rel="noreferrer">
              Open GitHub Issue ↗
            </a>
            <a className="btn-secondary" href="./docs/guides/submit-a-result/">
              {t(lang, 'ctaDocs')}
            </a>
          </div>
        </div>

        <div className="two-col" style={{ alignItems: 'start' }}>
          <div>
            <label style={{ display: 'block', fontSize: 12.5, color: 'var(--muted)', marginBottom: 6 }}>
              Target cell / method slot:
              <select
                value={selectedT3Cell}
                onChange={(e) => setSelectedT3Cell(e.target.value)}
                style={{ marginLeft: 8, padding: '5px 10px', borderRadius: 10, border: '1px solid var(--line)', background: 'var(--surface)', color: 'var(--ink-strong)' }}
              >
                {t3.cells.map((c) => (
                  <option key={c.id} value={c.id}>{c.id} ({c.status})</option>
                ))}
              </select>
            </label>
            <pre className="code-block">{cliSnippet}</pre>
            <div style={{ marginTop: 10, display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              <button type="button" className="btn-secondary" onClick={handleCopyCli}>
                {copiedCmd ? 'Copied!' : 'Copy audit & export CLI'}
              </button>
              <a
                className="btn-secondary"
                href="./docs/arena/card.template.json"
                download="card.template.json"
              >
                Download card.template.json
              </a>
            </div>
          </div>

          <div className="kv-grid">
            <a className="kv-item" href={`${REPO}/issues/new?template=new_method.yml`} target="_blank" rel="noreferrer">
              <span>Issue Form 01</span>
              <strong>Propose New Method / Plugin ↗</strong>
            </a>
            <a className="kv-item" href={`${REPO}/issues/new?template=scaling_cell.yml&title=${encodeURIComponent(`[T3 Claim] ${selectedT3Cell}`)}`} target="_blank" rel="noreferrer">
              <span>Issue Form 02</span>
              <strong>Claim T3 Cell ({selectedT3Cell}) ↗</strong>
            </a>
            <a className="kv-item" href={`${REPO}/issues/new?template=new_lab_or_ablation.yml`} target="_blank" rel="noreferrer">
              <span>Issue Form 03</span>
              <strong>Add Verification Lab / Ablation ↗</strong>
            </a>
            <a className="kv-item" href="./docs/guides/changing-shared-code/">
              <span>Guide</span>
              <strong>Shared Code & Protocol Hash Rules ↗</strong>
            </a>
          </div>
        </div>
      </div>
    </section>
  );
};
