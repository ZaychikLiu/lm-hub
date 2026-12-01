import React, { useEffect, useMemo, useState } from 'react';
import type { DesignMilestone, EngineeringRule, IsoFlopRow, Lang, PluginRecord, PresetRecord, T3ScalingManifest, Theme } from '../lib/types';
import { configLabel, familyLabel, t } from '../lib/i18n';
import { toneForFamily } from '../lib/palette';
import { fmtBytes, fmtCount, fmtFlops, fmtNum } from '../lib/math';
import { ArchDiagram } from './ArchDiagram';
import { MechanismStudio } from './MechanismStudio';
import { docsUrl } from '../lib/routes';

interface ModelAtlasViewProps {
  presets: PresetRecord[];
  engineeringRules?: EngineeringRule[];
  designTimeline?: DesignMilestone[];
  onPinPreset?: (name: string) => void;
  pluginsInput: Record<string, PluginRecord> | PluginRecord[];
  runs: IsoFlopRow[];
  t3?: T3ScalingManifest | null;
  activeFamily: string;
  initialSection?: string | null;
  initialRuleId?: string | null;
  initialCellId?: string | null;
  lang: Lang;
  theme: Theme;
  onSelectPreset: (presetName: string) => void;
  onCompareRun: (presetName: string) => void;
  onResetFamily: () => void;
}

const FALLBACK_T3_CELLS: Array<{ id: string; family: string; status: string; arch_binding?: { preset?: string } }> = [
  { id: 'dense_L16', family: 'dense', status: 'open', arch_binding: { preset: 'dense_gqa' } },
  { id: 'dense_L20', family: 'dense', status: 'open', arch_binding: { preset: 'dense_gqa' } },
  { id: 'dense_L28', family: 'dense', status: 'open', arch_binding: { preset: 'dense_gqa' } },
  { id: 'dense_L32', family: 'dense', status: 'open', arch_binding: { preset: 'dense_gqa' } },
  { id: 'moe_L16', family: 'moe', status: 'open', arch_binding: { preset: 't3_moe_relu2' } },
  { id: 'moe_L20', family: 'moe', status: 'open', arch_binding: { preset: 't3_moe_relu2' } },
  { id: 'moe_L28', family: 'moe', status: 'open', arch_binding: { preset: 't3_moe_relu2' } },
  { id: 'moe_L32', family: 'moe', status: 'open', arch_binding: { preset: 't3_moe_relu2' } },
  { id: 'kda-dsa_L16', family: 'kda-dsa', status: 'open', arch_binding: { preset: 't3_hybrid_kda_dsa_moe' } },
  { id: 'kda-dsa_L20', family: 'kda-dsa', status: 'open', arch_binding: { preset: 't3_hybrid_kda_dsa_moe' } },
  { id: 'kda-dsa_L28', family: 'kda-dsa', status: 'open', arch_binding: { preset: 't3_hybrid_kda_dsa_moe' } },
  { id: 'kda-dsa_L32', family: 'kda-dsa', status: 'open', arch_binding: { preset: 't3_hybrid_kda_dsa_moe' } },
  { id: 'looped_L16', family: 'looped', status: 'open', arch_binding: { preset: 't3_looped_moe' } },
  { id: 'looped_L20', family: 'looped', status: 'open', arch_binding: { preset: 't3_looped_moe' } },
  { id: 'looped_L28', family: 'looped', status: 'open', arch_binding: { preset: 't3_looped_moe' } },
  { id: 'looped_L32', family: 'looped', status: 'open', arch_binding: { preset: 't3_looped_moe' } },
];

const FACETS = ['mixer', 'pe', 'norm', 'ffn', 'loop_mode', 'residual', 'memory_aug'] as const;
const PAGE_SIZE = 9;
const REPO = 'https://github.com/ZaychikLiu/lm-hub';

type PresetLens = 'all' | 'flagship' | 'reference' | 'study' | 'archive';
const FLAGSHIP_FALLBACK = new Set([
  'dense_gqa',
  'gdn',
  'kda',
  'mla',
  'k3',
  'nanogpt_speedrun',
  'hybrid_kda_mla_3_1',
  'dsa_moe',
  'attnres_canon_abcd',
  'loop_prc_moe',
]);

function resolvePresetLens(p: PresetRecord, measured: boolean): Exclude<PresetLens, 'all'> {
  const tier = p.tier?.trim().toLowerCase();
  if (tier === 'flagship' || tier === 'reference' || tier === 'study' || tier === 'archive') {
    return tier;
  }
  if (FLAGSHIP_FALLBACK.has(p.name)) return 'flagship';
  if (measured) return 'reference';
  return 'study';
}

export const ModelAtlasView: React.FC<ModelAtlasViewProps> = ({
  presets,
  engineeringRules = [],
  designTimeline = [],
  onPinPreset,
  pluginsInput,
  runs,
  t3,
  activeFamily,
  initialSection,
  initialRuleId,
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
  const [lens, setLens] = useState<PresetLens>('all');
  const [facets, setFacets] = useState<Partial<Record<typeof FACETS[number], string>>>({});
  const [measuredOnly, setMeasuredOnly] = useState(false);
  const [arxivOnly, setArxivOnly] = useState(false);
  const [sort, setSort] = useState('name');
  const [referenceQuery, setReferenceQuery] = useState('');
  const [copyStatus, setCopyStatus] = useState('');
  const copyPreset = async (p: PresetRecord, format: string) => {
    const text = format === 'JSON' ? JSON.stringify(p.config_summary, null, 2) : format === 'Python'
      ? `from lmhub.models.registry import get_preset\nconfig = get_preset("${p.name}")`
      : `python3 -m lmhub train --preset ${p.name} --steps 60 --output runs/${p.name}`;
    try { await navigator.clipboard.writeText(text); setCopyStatus(`${p.name}: ${lang === 'zh' ? '已复制' : 'Copied'} ${format}`); }
    catch { setCopyStatus(lang === 'zh' ? '复制失败' : 'Copy failed'); }
  };
  const [page, setPage] = useState(0);
  const availableT3Cells = t3?.cells?.length ? t3.cells : FALLBACK_T3_CELLS;
  const [selectedT3Cell, setSelectedT3Cell] = useState(initialCellId ?? availableT3Cells[0]?.id ?? 'dense_L16');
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

  useEffect(() => {
    if (!initialRuleId) return;
    setReferenceQuery('');
    const rule = document.getElementById(`rule-${initialRuleId}`);
    if (rule instanceof HTMLDetailsElement) rule.open = true;
    const panel = document.getElementById('engineering-reference');
    if (panel instanceof HTMLDetailsElement) panel.open = true;
    rule?.scrollIntoView?.({ block: 'start' });
  }, [initialRuleId]);

  const lensCounts = useMemo(() => {
    const counts: Record<PresetLens, number> = {
      all: presets.length,
      flagship: 0,
      reference: 0,
      study: 0,
      archive: 0,
    };
    for (const p of presets) {
      counts[resolvePresetLens(p, measuredMap.has(p.name))]++;
    }
    return counts;
  }, [presets, measuredMap]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return presets.filter((p) => {
      if (activeFamily !== 'all' && p.family !== activeFamily) return false;
      if (lens !== 'all' && resolvePresetLens(p, measuredMap.has(p.name)) !== lens) return false;
      if (FACETS.some((key) => facets[key] && p.config_summary[key] !== facets[key])) return false;
      if (measuredOnly && !measuredMap.has(p.name)) return false;
      if (arxivOnly && !p.arxiv_id) return false;
      if (!q) return true;
      return (
        p.name.toLowerCase().includes(q) ||
        p.title.toLowerCase().includes(q) ||
        p.tagline.toLowerCase().includes(q) ||
        p.key_mechanism.toLowerCase().includes(q) ||
        p.arxiv_id.toLowerCase().includes(q)
      );
    }).sort((a, b) => {
      const value = (p: PresetRecord) => sort === 'bpb' ? measuredMap.get(p.name)?.val_bpb ?? Infinity
        : sort === 'flops' ? p.cost_audit.flops_per_token
        : sort === 'kv' ? p.cost_audit.kv_or_state_bytes_per_token : p.cost_audit.params_active;
      return sort === 'name' ? a.name.localeCompare(b.name) : value(a) - value(b) || a.name.localeCompare(b.name);
    });
  }, [presets, activeFamily, lens, query, facets, measuredOnly, arxivOnly, sort, measuredMap]);

  const pageCount = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const safePage = Math.min(page, pageCount - 1);
  const pageItems = filtered.slice(safePage * PAGE_SIZE, (safePage + 1) * PAGE_SIZE);

  const visiblePages = useMemo(() => {
    if (pageCount <= 7) return Array.from({ length: pageCount }, (_, i) => i);
    const out = new Set<number>([0, pageCount - 1, safePage, Math.max(0, safePage - 1), Math.min(pageCount - 1, safePage + 1)]);
    return Array.from(out).sort((a, b) => a - b);
  }, [pageCount, safePage]);

  const cell = availableT3Cells.find((item) => item.id === selectedT3Cell);
  const cellPreset = cell?.arch_binding?.preset ?? ({ dense: 'dense_gqa', moe: 't3_moe_relu2', 'kda-dsa': 't3_hybrid_kda_dsa_moe', looped: 't3_looped_moe' } as Record<string, string>)[cell?.family ?? 'dense'] ?? 'dense_gqa';
  const cliSnippet = `# ${lang === 'zh' ? '合成数据冒烟示例；并非 T3 训练，正式运行需校准并配置数据分片。' : 'Synthetic smoke example, not T3 training. Calibrate and configure data shards for a formal run.'}\npython3 -m lmhub train --preset ${cellPreset} --steps 60 --output runs/${selectedT3Cell}\npython3 -m lmhub audit-run runs/${selectedT3Cell} --output audit.json\npython3 -m lmhub export-run --run-dir runs/${selectedT3Cell} --run-id ${selectedT3Cell} --title "${selectedT3Cell}" --method-id ${cellPreset} --audit-path audit.json`;

  const handleCopyCli = () => {
    navigator.clipboard?.writeText(cliSnippet).then(() => {
      setCopiedCmd(true);
      window.setTimeout(() => setCopiedCmd(false), 1800);
    }).catch(() => setCopyStatus(lang === 'zh' ? '复制失败' : 'Copy failed'));
  };

  return (
    <section className="section-block">
      <div className="section-head">
        <div>
          <div className="section-eyebrow">{t(lang, 'atlasEyebrow')}</div>
          <h1>
            {presets.length} {t(lang, 'atlasTitlePrefix')}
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

      {/* Preset Lenses Chips */}
      <div className="chip-list" role="tablist" aria-label={lang === 'zh' ? '预设分层透镜' : 'Preset lenses'} style={{ marginBottom: 12 }}>
        {([
          ['all', t(lang, 'lensAll')],
          ['flagship', t(lang, 'lensFlagship')],
          ['reference', t(lang, 'lensReference')],
          ['study', t(lang, 'lensStudy')],
          ['archive', t(lang, 'lensArchive')],
        ] as Array<[PresetLens, string]>).map(([id, label]) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={lens === id}
            className={`suite-chip ${lens === id ? 'active' : ''}`}
            onClick={() => {
              setLens(id);
              setPage(0);
            }}
          >
            {label} <span className="mono" style={{ opacity: 0.78 }}>({lensCounts[id]})</span>
          </button>
        ))}
      </div>

      <div className="card" style={{ display: 'flex', flexWrap: 'wrap', gap: 12, marginBottom: 16 }}>
        {FACETS.map((key) => <label key={key}>{configLabel(key, lang)} <select value={facets[key] ?? ''} onChange={(event) => { setFacets({ ...facets, [key]: event.target.value }); setPage(0); }}>
          <option value="">{lang === 'zh' ? '全部' : 'All'}</option>
          {Array.from(new Set(presets.map((p) => p.config_summary[key]))).sort().map((value) => <option key={value} value={value}>{configLabel(value, lang)}</option>)}
        </select></label>)}
        <label><input type="checkbox" checked={measuredOnly} onChange={(e) => { setMeasuredOnly(e.target.checked); setPage(0); }} />{lang === 'zh' ? '仅实测' : 'Measured only'}</label>
        <label><input type="checkbox" checked={arxivOnly} onChange={(e) => { setArxivOnly(e.target.checked); setPage(0); }} />{lang === 'zh' ? '有 arXiv 论文' : 'Has arXiv paper'}</label>
        <label>{lang === 'zh' ? '排序' : 'Sort'} <select value={sort} onChange={(e) => { setSort(e.target.value); setPage(0); }}>
          {[['name', lang === 'zh' ? '名称' : 'Name'], ['bpb', 'BPB'], ['flops', 'FLOPs'], ['kv', 'KV'], ['active', lang === 'zh' ? '激活参数' : 'Active']].map(([value, label]) => <option key={value} value={value}>{label}</option>)}
        </select></label>
        <button type="button" className="btn-secondary" onClick={() => { setFacets({}); setLens('all'); setMeasuredOnly(false); setArxivOnly(false); setQuery(''); setPage(0); onResetFamily(); }}>{t(lang, 'resetFilter')}</button>
      </div>
      <div role="status" aria-live="polite">{copyStatus}</div>
      {pageItems.length === 0 ? (
        <div className="empty-state" style={{ marginBottom: 24 }}>
          <p>{t(lang, 'noResults')}</p>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => {
              setQuery(''); setFacets({}); setLens('all'); setMeasuredOnly(false); setArxivOnly(false);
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
                  onClick={() => onSelectPreset(p.name)}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6, marginBottom: 8, flexWrap: 'wrap' }}>
                    <span className="family-tag" style={{ background: tone.soft, color: tone.ink }}>
                      {familyLabel(p.family, lang)}
                    </span>
                    <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
                      {p.tier && (
                        <span className="status-badge open" style={{ textTransform: 'capitalize' }}>
                          {p.tier}
                        </span>
                      )}
                      <span className={`status-badge ${measured ? 'ok' : 'info'}`}>
                        {measured ? t(lang, 'measuredT0') : t(lang, 'catalogOnly')}
                      </span>
                    </div>
                  </div>

                  <h2 style={{ margin: '0 0 2px', fontSize: 15.5, color: 'var(--ink-strong)' }}>
                    <button type="button" onClick={(event) => { event.stopPropagation(); onSelectPreset(p.name); }} style={{ font: 'inherit', color: 'inherit', background: 'none', border: 0, padding: 0, textAlign: 'left', cursor: 'pointer' }}>{p.title}</button>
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

                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 10 }} onClick={(e) => e.stopPropagation()}>
                    {['JSON', 'Python', 'CLI'].map((format) => (
                      <button type="button" className="btn-secondary" key={format} onClick={() => void copyPreset(p, format)}>
                        {format === 'JSON' ? (lang === 'zh' ? '复制摘要 JSON' : 'Copy Summary JSON') : `${lang === 'zh' ? '复制' : 'Copy'} ${format}`}
                      </button>
                    ))}
                    {onPinPreset && <button type="button" className="btn-secondary" onClick={() => onPinPreset(p.name)}>{lang === 'zh' ? '加入对比' : 'Pin to compare'}</button>}
                    {p.public_url && <a className="btn-secondary" href={p.public_url} target="_blank" rel="noreferrer">{lang === 'zh' ? '公开来源' : 'Public source'} ↗</a>}
                    {p.arxiv_id && <a className="btn-secondary" href={`https://arxiv.org/abs/${p.arxiv_id.replace('arXiv:', '')}`} target="_blank" rel="noreferrer">arXiv ↗</a>}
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

      <details id="engineering-reference" className="disclosure" open={initialRuleId ? true : undefined}>
        <summary>{lang === 'zh' ? '工程规则与设计时间线' : 'Engineering rules & design timeline'} ({engineeringRules.length + designTimeline.length})</summary>
        <div className="disclosure-body">
          <input className="search-input" type="search" aria-label={lang === 'zh' ? '搜索规则与时间线' : 'Search rules and timeline'} placeholder={lang === 'zh' ? '搜索规则与时间线' : 'Search rules and timeline'} value={referenceQuery} onChange={(e) => setReferenceQuery(e.target.value)} />
          {engineeringRules.filter((rule) => JSON.stringify(rule).toLowerCase().includes(referenceQuery.toLowerCase())).map((rule) => <details id={`rule-${rule.rank}`} key={`rule-${rule.rank}`} className="disclosure" open={initialRuleId === String(rule.rank) ? true : undefined}>
            <summary>{rule.rank}. {lang === 'zh' ? rule.zh_domain ?? rule.domain : rule.domain} · {lang === 'zh' ? rule.zh_pitfall ?? rule.pitfall : rule.pitfall}</summary>
            <p>{lang === 'zh' ? rule.zh_rule ?? rule.rule : rule.rule}</p>
          </details>)}
          {designTimeline.filter((item) => JSON.stringify(item).toLowerCase().includes(referenceQuery.toLowerCase())).map((item) => <details key={item.id} className="disclosure">
            <summary>{item.stage} · {lang === 'zh' ? item.zh_title : item.title}</summary><p>{lang === 'zh' ? item.zh_rule : item.rule}</p>
          </details>)}
        </div>
      </details>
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
                  {String(pl.description ?? pl.title ?? (lang === 'zh' ? '位于 lmhub/methods/ 的即插即用 method.json 实现' : 'Drop-in method.json implementation under lmhub/methods/'))}
                </div>
              </div>
            ))}
          </div>
        </div>
      </details>

      {/* 8-Mode Interactive Mechanism Studio */}
      <details className="disclosure" open>
        <summary>
          <span>{t(lang, 'studioHeading')}</span>
          <span style={{ fontSize: 12.5, fontWeight: 400, color: 'var(--muted)' }}>
            {lang === 'zh' ? '8 组交互式机理可视化' : '8 interactive mechanism visualizers'}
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
              {lang === 'zh' ? '创建 GitHub 议题 ↗' : 'Open GitHub Issue ↗'}
            </a>
            <a className="btn-secondary" href={docsUrl(lang, "guides/submit-a-result")}>
              {t(lang, 'ctaDocs')}
            </a>
          </div>
        </div>

        <div className="two-col" style={{ alignItems: 'start' }}>
          <div>
            <label style={{ display: 'block', fontSize: 12.5, color: 'var(--muted)', marginBottom: 6 }}>
              {lang === 'zh' ? '目标实验格 / 方法：' : 'Target cell / method slot:'}
              <select
                value={selectedT3Cell}
                onChange={(e) => setSelectedT3Cell(e.target.value)}
                style={{ marginLeft: 8, padding: '5px 10px', borderRadius: 10, border: '1px solid var(--line)', background: 'var(--surface)', color: 'var(--ink-strong)' }}
              >
                {availableT3Cells.map((c) => (
                  <option key={c.id} value={c.id}>{c.id} ({c.status})</option>
                ))}
              </select>
            </label>
            <pre className="code-block">{cliSnippet}</pre>
            <div style={{ marginTop: 10, display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              <button type="button" className="btn-secondary" onClick={handleCopyCli}>
                {copiedCmd ? (lang === 'zh' ? '已复制' : 'Copied!') : (lang === 'zh' ? '复制审计与导出 CLI' : 'Copy audit & export CLI')}
              </button>
              <a
                className="btn-secondary"
                href={docsUrl("en", "arena/card.template.json")}
                download="card.template.json"
              >
                {lang === 'zh' ? '下载 card.template.json' : 'Download card.template.json'}
              </a>
            </div>
          </div>

          <div className="kv-grid">
            <a className="kv-item" href={`${REPO}/issues/new?template=new_method.yml`} target="_blank" rel="noreferrer">
              <span>{lang === 'zh' ? '议题表单' : 'Issue Form'} 01</span>
              <strong>{lang === 'zh' ? '提出新方法 / 插件 ↗' : 'Propose New Method / Plugin ↗'}</strong>
            </a>
            <a className="kv-item" href={`${REPO}/issues/new?template=scaling_cell.yml&title=${encodeURIComponent(`[T3 Claim] ${selectedT3Cell}`)}`} target="_blank" rel="noreferrer">
              <span>{lang === 'zh' ? '议题表单' : 'Issue Form'} 02</span>
              <strong>{lang === 'zh' ? '认领 T3 实验格' : 'Claim T3 Cell'} ({selectedT3Cell}) ↗</strong>
            </a>
            <a className="kv-item" href={`${REPO}/issues/new?template=new_lab_or_ablation.yml`} target="_blank" rel="noreferrer">
              <span>{lang === 'zh' ? '议题表单' : 'Issue Form'} 03</span>
              <strong>{lang === 'zh' ? '添加验证实验 / 消融 ↗' : 'Add Verification Lab / Ablation ↗'}</strong>
            </a>
            <a className="kv-item" href={docsUrl(lang, "guides/changing-shared-code")}>
              <span>{lang === 'zh' ? '指南' : 'Guide'}</span>
              <strong>{lang === 'zh' ? '共享代码与协议哈希规则 ↗' : 'Shared Code & Protocol Hash Rules ↗'}</strong>
            </a>
          </div>
        </div>
      </div>
    </section>
  );
};
