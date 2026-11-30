import type { Lang, TabId } from './types';

const tabs = new Set<string>(['results', 'leaderboard', 'ablations', 'arena', 'scaling', 'atlas']);
export function parseHash(hash: string): { tab: TabId; params: URLSearchParams } {
  const [raw = '', query = ''] = hash.replace(/^#/, '').split('?');
  const name = raw.toLowerCase();
  const alias = name === 'contribute' ? 'atlas' : name;
  const tab = tabs.has(alias) ? alias as TabId : 'results';
  const params = new URLSearchParams(query);
  if (name === 'contribute' && !params.has('section')) params.set('section', 'contribute');
  return { tab, params };
}
export function routeHash(tab: TabId, values: Record<string, string> = {}): string {
  const query = new URLSearchParams(values).toString();
  return `#${tab}${query ? `?${query}` : ''}`;
}
export function compareNames(value: string | null): string[] {
  return [...new Set((value ?? '').split(',').map(name => name.trim()).filter(Boolean))].slice(0, 3);
}
export function docsUrl(lang: Lang, slug = ''): string {
  const clean = slug.replace(/^\.\/docs\/(?:zh-cn\/)?/, '').replace(/^\/+/, '');
  return `./docs/${lang === 'zh' ? 'zh-cn/' : ''}${clean}`;
}
export function fuzzyMatch(query: string, value: string): boolean {
  const needle = query.toLocaleLowerCase().trim();
  const haystack = value.toLocaleLowerCase();
  let index = 0;
  for (const char of needle) {
    index = haystack.indexOf(char, index);
    if (index < 0) return false;
    index++;
  }
  return true;
}
