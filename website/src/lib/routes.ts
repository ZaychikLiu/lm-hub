import type { Lang, TabId, WorkspaceId } from './types';

const WORKSPACES = new Set<string>(['benchmarks', 'ablations', 'scaling', 'architectures']);
const REPO_ROOT = 'https://ZaychikLiu.github.io/lm-hub';

export function resolveWorkspace(tab: TabId): { workspace: WorkspaceId; defaultSub?: string } {
  switch (tab) {
    case 'benchmarks':
    case 'results':
      return { workspace: 'benchmarks', defaultSub: 'results' };
    case 'leaderboard':
      return { workspace: 'benchmarks', defaultSub: 'leaderboard' };
    case 'ablations':
      return { workspace: 'ablations' };
    case 'scaling':
      return { workspace: 'scaling' };
    case 'architectures':
    case 'atlas':
      return { workspace: 'architectures', defaultSub: 'atlas' };
    case 'arena':
      return { workspace: 'architectures', defaultSub: 'arena' };
    default:
      return { workspace: 'benchmarks', defaultSub: 'results' };
  }
}

export function parseHash(hash: string): {
  tab: TabId;
  workspace: WorkspaceId;
  subView?: string;
  params: URLSearchParams;
} {
  const clean = hash.replace(/^#/, '');
  const [rawTab, rawQuery = ''] = clean.split('?');
  const params = new URLSearchParams(rawQuery);
  const lower = (rawTab || '').toLowerCase();

  if (lower === 'composer') {
    if (!params.get('sub')) params.set('sub', 'composer');
    return { tab: 'architectures', workspace: 'architectures', subView: 'composer', params };
  }
  if (lower === 'contribute' || lower === 'rules') {
    if (!params.get('section')) params.set('section', lower);
    if (!params.get('sub')) params.set('sub', lower);
    return { tab: 'architectures', workspace: 'architectures', subView: lower, params };
  }

  if (lower === 'results' || lower === 'leaderboard' || lower === 'arena' || lower === 'atlas') {
    const resolved = resolveWorkspace(lower as TabId);
    if (!params.get('sub') && resolved.defaultSub) {
      params.set('sub', resolved.defaultSub);
    }
    return { tab: lower as TabId, workspace: resolved.workspace, subView: params.get('sub') ?? resolved.defaultSub, params };
  }

  if (WORKSPACES.has(lower)) {
    const ws = lower as WorkspaceId;
    if (ws === 'scaling' && (params.get('sub') || '').toLowerCase() === 'composer') {
      return { tab: 'architectures', workspace: 'architectures', subView: 'composer', params };
    }
    return { tab: ws, workspace: ws, subView: params.get('sub') ?? undefined, params };
  }

  if (params.get('sub') === 'leaderboard') {
    return { tab: 'leaderboard', workspace: 'benchmarks', subView: 'leaderboard', params };
  }
  return { tab: 'benchmarks', workspace: 'benchmarks', subView: params.get('sub') ?? 'results', params };
}

export function routeHash(tab: TabId, params?: Record<string, string | undefined>): string {
  const query = new URLSearchParams();
  for (const [k, v] of Object.entries(params ?? {})) {
    if (v) query.set(k, v);
  }
  const qs = query.toString();
  return `#${tab}${qs ? `?${qs}` : ''}`;
}

export function compareNames(param: string | null): string[] {
  if (!param) return [];
  return Array.from(new Set(param.split(',').map((s) => s.trim()).filter(Boolean))).slice(0, 3);
}

export function docsUrl(lang: Lang, slug = ''): string {
  const normalized = slug
    .replace(/^\.\/docs\/(zh-cn\/)?/, '')
    .replace(/^docs\/(zh-cn\/)?/, '')
    .replace(/^\//, '');
  const prefix = lang === 'zh' ? './docs/zh-cn/' : './docs/';
  if (typeof window !== 'undefined' && window.location.protocol === 'file:') {
    return `${REPO_ROOT}/docs/${lang === 'zh' ? 'zh-cn/' : ''}${normalized}`;
  }
  return `${prefix}${normalized}`;
}

export function fuzzyMatch(query: string, candidate: string): boolean {
  const q = query.trim().toLowerCase();
  if (!q) return true;
  const target = candidate.toLowerCase();
  if (target.includes(q)) return true;
  let qi = 0;
  for (let i = 0; i < target.length && qi < q.length; i += 1) {
    if (target[i] === q[qi]) qi += 1;
  }
  return qi === q.length;
}
