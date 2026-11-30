import React, { useEffect, useMemo, useState } from 'react';
import type { Lang, PluginRecord, PresetRecord, Theme } from '../lib/types';
import { familyLabel, t } from '../lib/i18n';
import { toneForFamily } from '../lib/palette';
import { fmtBytes, fmtCount, fmtFlops } from '../lib/math';

interface ModelAtlasViewProps {
  presets: PresetRecord[];
  pluginsInput: Record<string, PluginRecord> | PluginRecord[];
  activeFamily: string;
  lang: Lang;
  theme: Theme;
  onSelectPreset: (presetName: string) => void;
}

const PAGE_SIZE = 9;
type SimMode = 'linear_vs_attn' | 'deltanet' | 'mla' | 'looped';

export const ModelAtlasView: React.FC<ModelAtlasViewProps> = ({
  presets,
  pluginsInput,
  activeFamily,
  lang,
  theme,
  onSelectPreset,
}) => {
  const plugins = useMemo(
    () => (Array.isArray(pluginsInput) ? pluginsInput : Object.values(pluginsInput ?? {})),
    [pluginsInput],
  );
  const [query, setQuery] = useState('');
  const [page, setPage] = useState(0);
  const [sim, setSim] = useState<SimMode>('linear_vs_attn');
  const [step, setStep] = useState(3);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => {
      setStep((s) => (s + 1) % 8);
    }, 650);
    return () => window.clearInterval(timer);
  }, [playing]);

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

      <div className="three-col">
        {pageItems.map((p) => {
          const tone = toneForFamily(p.family, theme);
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
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 8 }}>
                <span className="family-tag" style={{ background: tone.soft, color: tone.ink }}>
                  {familyLabel(p.family, lang)}
                </span>
                <span className="mono" style={{ fontSize: 12, color: 'var(--muted)' }}>
                  {p.domain_code}
                </span>
              </div>
              <h2 style={{ margin: '0 0 2px', fontSize: 15.5, color: 'var(--ink-strong)' }}>
                {p.title}
              </h2>
              <div className="mono" style={{ fontSize: 12, color: 'var(--muted)', marginBottom: 8 }}>
                {p.name} {p.arxiv_id ? `· ${p.arxiv_id}` : ''}
              </div>
              <p style={{ margin: '0 0 12px', fontSize: 13, color: 'var(--ink-soft)', minHeight: 40 }}>
                {p.tagline}
              </p>
              <div className="multiple-kpis">
                <div className="kpi-cell">
                  <span>{t(lang, 'paramsActive')}</span>
                  <strong>{fmtCount(p.cost_audit.params_active)}</strong>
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
            </article>
          );
        })}
      </div>

      <div className="pagination-bar" style={{ marginBottom: 24 }}>
        <span>
          {t(lang, 'pageWord')} {safePage + 1} / {pageCount} · {filtered.length} {t(lang, 'presetsWord')}
        </span>
        <div style={{ display: 'flex', gap: 8 }}>
          <button
            type="button"
            className="btn-secondary"
            disabled={safePage === 0}
            onClick={() => setPage((x) => Math.max(0, x - 1))}
          >
            {t(lang, 'prevPage')}
          </button>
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

      <details className="disclosure">
        <summary>
          <span>{t(lang, 'studioHeading')}</span>
          <span style={{ fontSize: 12.5, fontWeight: 400, color: 'var(--muted)' }}>
            {lang === 'zh' ? '4 组步进式机理可视化' : '4 step-by-step architecture visualizers'}
          </span>
        </summary>
        <div className="disclosure-body">
          <div className="sub-toolbar" style={{ marginTop: 12 }}>
            <div className="seg-group" role="tablist" aria-label="Mechanism simulation">
              {([
                ['linear_vs_attn', 'KV vs Recurrent State'],
                ['deltanet', 'Householder Delta Rule'],
                ['mla', 'MLA Absorption'],
                ['looped', 'Looped Recurrence'],
              ] as Array<[SimMode, string]>).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  role="tab"
                  aria-selected={sim === id}
                  className={`seg-btn ${sim === id ? 'active' : ''}`}
                  onClick={() => setSim(id)}
                >
                  {label}
                </button>
              ))}
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <button type="button" className="btn-secondary" onClick={() => setPlaying((v) => !v)}>
                {playing ? (lang === 'zh' ? '暂停' : 'Pause') : (lang === 'zh' ? '播放' : 'Play')}
              </button>
              <input
                type="range"
                min={0}
                max={7}
                value={step}
                onChange={(e) => setStep(Number(e.target.value))}
                style={{ width: 130, accentColor: 'var(--blue)' }}
                aria-label="Mechanism simulation step"
              />
            </div>
          </div>

          <div className="card" style={{ padding: 14 }}>
            <svg viewBox="0 0 680 150" style={{ width: '100%', height: 'auto', display: 'block' }}>
              {Array.from({ length: 8 }, (_, i) => {
                const x = 24 + i * 80;
                const active = i === step;
                const past = i < step;
                const opacity = active ? 1 : past ? 0.65 : 0.25;
                return (
                  <g key={i} opacity={opacity}>
                    <rect
                      x={x}
                      y={28}
                      width={62}
                      height={50}
                      rx={10}
                      fill={active ? 'var(--blue-soft)' : 'var(--surface-tint)'}
                      stroke={active ? 'var(--blue)' : 'var(--line)'}
                      strokeWidth={active ? 2 : 1}
                    />
                    <text x={x + 31} y={58} textAnchor="middle" fontSize={12.5} fontWeight={600} fill="var(--ink-strong)">
                      {sim === 'looped' ? `L(${i + 1})` : `t=${i + 1}`}
                    </text>
                  </g>
                );
              })}
              <text x={340} y={118} textAnchor="middle" fontSize={13} fill="var(--ink-soft)">
                {sim === 'linear_vs_attn' &&
                  `Token step ${step + 1}: Softmax attends over ${step + 1} KV slots; recurrent mixer folds into 1 fixed S matrix.`}
                {sim === 'deltanet' &&
                  `Step ${step + 1}: S_t = (I - β k k^T) S_{t-1} + β k v^T erases stale collision before writing.`}
                {sim === 'mla' &&
                  `Step ${step + 1}: Compress KV into latent c_t (rank r), then absorb W_UK into W_Q during decode.`}
                {sim === 'looped' &&
                  `Iteration ${step + 1}: Shared weights refine hidden state with sqrt(1/r) residual scaling.`}
              </text>
            </svg>
          </div>
        </div>
      </details>
    </section>
  );
};
