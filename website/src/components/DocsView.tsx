import React, { useMemo, useState } from 'react';
import type { Lang, ResearchAtlas } from '../lib/types';
import { t } from '../lib/i18n';

interface DocsViewProps {
  atlas: ResearchAtlas;
  lang: Lang;
}

type DocSection = 'quickstart' | 'protocol' | 'domains' | 'rules';

export const DocsView: React.FC<DocsViewProps> = ({ atlas, lang }) => {
  const [section, setSection] = useState<DocSection>('quickstart');
  const [ruleSearch, setRuleSearch] = useState('');
  const [domainFilter, setDomainFilter] = useState('all');

  const ruleDomains = useMemo(() => {
    const label = (r: ResearchAtlas['engineering_rules'][number]) =>
      lang === 'zh' ? r.zh_domain ?? r.domain : r.domain;
    return ['all', ...Array.from(new Set(atlas.engineering_rules.map(label)))];
  }, [atlas.engineering_rules, lang]);

  const filteredRules = useMemo(() => {
    const q = ruleSearch.trim().toLowerCase();
    return atlas.engineering_rules.filter((r) => {
      const dom = lang === 'zh' ? r.zh_domain ?? r.domain : r.domain;
      const pit = lang === 'zh' ? r.zh_pitfall ?? r.pitfall : r.pitfall;
      const rul = lang === 'zh' ? r.zh_rule ?? r.rule : r.rule;
      if (domainFilter !== 'all' && dom !== domainFilter) return false;
      if (!q) return true;
      return (
        pit.toLowerCase().includes(q) ||
        rul.toLowerCase().includes(q) ||
        dom.toLowerCase().includes(q) ||
        r.pitfall.toLowerCase().includes(q) ||
        r.rule.toLowerCase().includes(q)
      );
    });
  }, [atlas.engineering_rules, domainFilter, ruleSearch, lang]);

  return (
    <section className="section-block">
      <div className="section-head">
        <div>
          <div className="section-eyebrow">{t(lang, 'docsEyebrow')}</div>
          <h1>
            {t(lang, 'docsTitlePrefix')}
            <em>{t(lang, 'docsTitleEm')}</em>
          </h1>
          <p className="section-desc">{t(lang, 'docsDesc')}</p>
        </div>
      </div>

      <div className="docs-shell">
        <aside className="docs-sidebar" role="tablist" aria-label="Documentation chapters">
          {([
            ['quickstart', lang === 'zh' ? '1. 快速安装与命令' : '1. Quick Start & CLI'],
            ['protocol', lang === 'zh' ? '2. 七项核心设计准则' : '2. Seven Design Principles'],
            ['domains', lang === 'zh' ? '3. 12 个研究域分类图谱' : '3. 12 Research Domains'],
            ['rules', lang === 'zh' ? '4. 31 条稳定训练工程规范' : '4. 31 Engineering Rules'],
          ] as Array<[DocSection, string]>).map(([id, label]) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={section === id}
              className={`docs-nav-btn ${section === id ? 'active' : ''}`}
              onClick={() => setSection(id)}
            >
              {label}
            </button>
          ))}
        </aside>

        <div className="card">
          {section === 'quickstart' && (
            <>
              <h2 style={{ margin: '0 0 10px', fontSize: 18, color: 'var(--ink-strong)' }}>
                {lang === 'zh' ? '本地运行与导出步骤' : 'Install, Audit & Export'}
              </h2>
              <p style={{ margin: '0 0 10px', fontSize: 14, color: 'var(--ink-soft)' }}>
                {lang === 'zh'
                  ? 'LM Hub 通过标准化命令行支持预设查询、算力审计与校准、前向一致性检查及观测台数据导出。'
                  : 'Install LM Hub editable with pytest verification, audit compute and parity from the CLI, and regenerate observatory exports cleanly.'}
              </p>
              <pre className="code-block">{`pip install -e ".[dev]"
python3 -m pytest -q
python3 -m lmhub list
python3 -m lmhub audit --preset hybrid_kda_mla_3_1
python3 -m lmhub calibrate --preset moe_aux_free
python3 -m lmhub parity --preset gdn
python3 -m lmhub plugins --audit
python3 -m lmhub bench --fast
python3 -m lmhub export-site --out-dir website/src/data`}</pre>
            </>
          )}

          {section === 'protocol' && (
            <>
              <h2 style={{ margin: '0 0 10px', fontSize: 18, color: 'var(--ink-strong)' }}>
                {lang === 'zh' ? '七项设计演进原则' : 'Seven Core Design Principles'}
              </h2>
              <div className="two-col">
                {atlas.design_timeline.map((m) => (
                  <div key={m.id} className="kv-item">
                    <span>
                      0{m.stage} · {m.tag}
                    </span>
                    <strong style={{ marginBottom: 4 }}>{lang === 'zh' ? m.zh_title : m.title}</strong>
                    <div style={{ fontSize: 13, color: 'var(--ink-soft)' }}>
                      {lang === 'zh' ? m.zh_rule : m.rule}
                    </div>
                  </div>
                ))}
              </div>
            </>
          )}

          {section === 'domains' && (
            <>
              <h2 style={{ margin: '0 0 10px', fontSize: 18, color: 'var(--ink-strong)' }}>
                {lang === 'zh'
                  ? `技术分类覆盖（${atlas.landscape.domain_count} 个研究域 · ${atlas.preset_count} 个预设）`
                  : `Taxonomy Coverage (${atlas.landscape.domain_count} Domains · ${atlas.preset_count} Presets)`}
              </h2>
              <div className="two-col">
                {atlas.landscape.domains.map((dom) => (
                  <div key={dom.id} className="kv-item">
                    <span>
                      {dom.id} · {dom.preset_count} {t(lang, 'presetsWord')}
                    </span>
                    <strong style={{ marginBottom: 4 }}>{lang === 'zh' ? dom.zh_name : dom.name}</strong>
                    <div style={{ fontSize: 13, color: 'var(--ink-soft)' }}>
                      {lang === 'zh' ? dom.zh_focus : dom.focus}
                    </div>
                  </div>
                ))}
              </div>
            </>
          )}

          {section === 'rules' && (
            <>
              <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', gap: 10, marginBottom: 14 }}>
                <h2 style={{ margin: 0, fontSize: 18, color: 'var(--ink-strong)' }}>
                  {lang === 'zh' ? '31 条架构与训练工程规范' : '31 Architecture & Training Stability Rules'}
                </h2>
                <input
                  type="search"
                  className="search-input"
                  placeholder={lang === 'zh' ? '筛选工程规范...' : 'Filter engineering rules...'}
                  aria-label={lang === 'zh' ? '筛选工程规范' : 'Filter engineering rules'}
                  value={ruleSearch}
                  onChange={(e) => setRuleSearch(e.target.value)}
                />
              </div>

              <div className="chip-list">
                {ruleDomains.map((d) => (
                  <button
                    key={d}
                    type="button"
                    aria-pressed={domainFilter === d}
                    className={`suite-chip ${domainFilter === d ? 'active' : ''}`}
                    onClick={() => setDomainFilter(d)}
                  >
                    {d === 'all' ? t(lang, 'categoryAll') : d}
                  </button>
                ))}
              </div>

              <div className="table-wrap">
                <table className="ed-table">
                  <thead>
                    <tr>
                      <th className="num">#</th>
                      <th>{t(lang, 'domainWord')}</th>
                      <th>{t(lang, 'failureModeWord')}</th>
                      <th>{t(lang, 'verifRuleWord')}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredRules.map((r) => (
                      <tr key={r.rank}>
                        <td className="num mono">{r.rank}</td>
                        <td>
                          <span className="status-badge info">
                            {lang === 'zh' ? r.zh_domain ?? r.domain : r.domain}
                          </span>
                        </td>
                        <td style={{ fontWeight: 600 }}>
                          {lang === 'zh' ? r.zh_pitfall ?? r.pitfall : r.pitfall}
                        </td>
                        <td style={{ color: 'var(--ink-soft)' }}>
                          {lang === 'zh' ? r.zh_rule ?? r.rule : r.rule}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      </div>
    </section>
  );
};
