import type { Lang } from '../lib/types';
interface Props { names: string[]; lang: Lang; onRemove: (name: string) => void; onClear: () => void; onOpen: () => void }
export function CompareTray({ names, lang, onRemove, onClear, onOpen }: Props) {
  if (!names.length) return null;
  return <aside className="compare-tray" aria-label={lang === 'zh' ? '对比栏' : 'Comparison tray'}>
    <strong>{lang === 'zh' ? '对比' : 'Compare'} {names.length}/3</strong>
    {names.slice(0, 3).map(name => <button type="button" className="btn-secondary" key={name} onClick={() => onRemove(name)} aria-label={`${lang === 'zh' ? '移除' : 'Remove'} ${name}`}>{name} ×</button>)}
    <button type="button" className="btn-secondary" onClick={onClear}>{lang === 'zh' ? '清空' : 'Clear'}</button>
    <button type="button" className="btn-primary" disabled={names.length < 2} onClick={onOpen}>{lang === 'zh' ? '打开对比' : 'Open comparison'}</button>
    <span className="muted">{lang === 'zh' ? '最多 3 个；点击名称移除' : 'Up to 3; click a name to remove'}</span>
  </aside>;
}
