import { useEffect, useMemo, useState } from 'react';
import type { BenchmarkData, Lang, ResearchAtlas } from '../lib/types';
import { fuzzyMatch, routeHash } from '../lib/routes';
import { DialogShell } from './DialogShell';

interface Entry { label: string; detail: string; href: string }
export function CommandPalette({ atlas, benchmark, lang }: { atlas: ResearchAtlas; benchmark: BenchmarkData; lang: Lang }) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState('');
  const [active, setActive] = useState(0);
  useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      const target = event.target;
      const typing = target instanceof HTMLElement && (target.isContentEditable || /INPUT|TEXTAREA|SELECT/.test(target.tagName));
      if ((event.key.toLowerCase() === 'k' && (event.metaKey || event.ctrlKey)) || (event.key === '/' && !typing)) {
        event.preventDefault(); setOpen(value => !value); setQuery(''); setActive(0);
      }
    };
    window.addEventListener('keydown', handler);
    return () => window.removeEventListener('keydown', handler);
  }, []);
  const entries = useMemo<Entry[]>(() => [
    ...atlas.presets.map(p => ({ label: p.name, detail: `${p.family} · ${p.title}`, href: routeHash('atlas', { preset: p.name }) })),
    ...Object.values(benchmark.ablations.suites).map(s => ({ label: s.title, detail: s.suite, href: routeHash('ablations', { suite: s.suite }) })),
    ...Object.values(benchmark.conjectures.labs).map(l => ({ label: l.title, detail: l.id, href: routeHash('ablations', { lab: l.id }) })),
    ...[...new Set([...benchmark.systems.roofline.map(h => h.hw_id), ...(benchmark.systems.hardware ?? []).map(h => String(h.id ?? h.hw_id ?? h.name ?? '')).filter(Boolean)])].map(id => ({ label: id, detail: lang === 'zh' ? '硬件' : 'Hardware', href: routeHash('scaling', { sub: 'systems', hardware: id }) })),
    ...atlas.engineering_rules.map(r => ({ label: lang === 'zh' ? r.zh_rule ?? r.rule : r.rule, detail: lang === 'zh' ? r.zh_pitfall ?? r.pitfall : r.pitfall, href: routeHash('atlas', { rule: String(r.rank) }) })),
  ], [atlas, benchmark, lang]);
  const matches = entries.filter(e => fuzzyMatch(query, `${e.label} ${e.detail}`)).slice(0, 40);
  return <>
    <button className="command-launch nav-pill-btn" type="button" onClick={() => setOpen(true)}>{lang === 'zh' ? '搜索' : 'Search'} <kbd>⌘K /</kbd></button>
    {open && <DialogShell onClose={() => setOpen(false)} label={lang === 'zh' ? '全局搜索' : 'Global search'}>
      <div className="modal-head"><h3>{lang === 'zh' ? '搜索观测台' : 'Search Observatory'}</h3><button className="close-btn" onClick={() => setOpen(false)} aria-label={lang === 'zh' ? '关闭' : 'Close'}>×</button></div>
      <input autoFocus className="search-input" style={{maxWidth:'100%'}} value={query} aria-label={lang === 'zh' ? '搜索模型、实验或硬件' : 'Search presets, experiments or hardware'} onChange={e => {setQuery(e.target.value);setActive(0);}} onKeyDown={e => {
        if(e.key === 'ArrowDown') {e.preventDefault();setActive(i => Math.min(matches.length - 1, i + 1));}
        if(e.key === 'ArrowUp') {e.preventDefault();setActive(i => Math.max(0, i - 1));}
        if(e.key === 'Enter' && matches[active]) {window.location.hash = matches[active].href;setOpen(false);}
      }}/>
      <div className="command-results" aria-live="polite">{matches.length ? matches.map((entry,index) => <a key={`${entry.href}-${index}`} className={`rail-item ${index === active ? 'active' : ''}`} href={entry.href} onClick={() => setOpen(false)}><span><strong>{entry.label}</strong><small style={{display:'block',color:'var(--muted)'}}>{entry.detail}</small></span><span>↗</span></a>) : <p>{lang === 'zh' ? '没有匹配结果' : 'No matches'}</p>}</div>
    </DialogShell>}
  </>;
}
