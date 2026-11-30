import type { Theme } from './types';

export interface FamilyTone {
  ink: string;
  mid: string;
  soft: string;
}

export const TONES: Record<string, FamilyTone> = {
  baseline: { ink: '#5E6268', mid: '#ABADB0', soft: '#F3F4F4' },
  looped: { ink: '#6F5D88', mid: '#ADA1C2', soft: '#F4F1F8' },
  sparse: { ink: '#935661', mid: '#C89CA3', soft: '#FBF2F3' },
  linear: { ink: '#416590', mid: '#96ABC4', soft: '#F1F3F7' },
  residual: { ink: '#2F3C62', mid: '#868EA4', soft: '#EEEFF2' },
  hybrid: { ink: '#A85C49', mid: '#D4A79C', soft: '#F9F3F1' },
  kv_friendly: { ink: '#3F6F65', mid: '#90B4AC', soft: '#EFF6F4' },
  moe: { ink: '#52598C', mid: '#9DA2C6', soft: '#F1F2F8' },
  memory: { ink: '#8F5E38', mid: '#CAA68A', soft: '#F9F4EF' },
  others: { ink: '#84621C', mid: '#C0AB7F', soft: '#F6F3ED' },
};

export const DARK_TONES: Record<string, FamilyTone> = {
  baseline: { ink: '#C2C7CF', mid: '#8E95A0', soft: 'rgba(194, 199, 207, 0.14)' },
  looped: { ink: '#C6B6E2', mid: '#9E8CC2', soft: 'rgba(198, 182, 226, 0.15)' },
  sparse: { ink: '#E69FA9', mid: '#C57B87', soft: 'rgba(230, 159, 169, 0.15)' },
  linear: { ink: '#8FB7E4', mid: '#6893C4', soft: 'rgba(143, 183, 228, 0.15)' },
  residual: { ink: '#9FB3E6', mid: '#788DC4', soft: 'rgba(159, 179, 230, 0.16)' },
  hybrid: { ink: '#E7A38E', mid: '#C77F69', soft: 'rgba(231, 163, 142, 0.15)' },
  kv_friendly: { ink: '#82CAB9', mid: '#5DA696', soft: 'rgba(130, 202, 185, 0.15)' },
  moe: { ink: '#A9AFEB', mid: '#8288C8', soft: 'rgba(169, 175, 235, 0.15)' },
  memory: { ink: '#DEB18A', mid: '#BA8B64', soft: 'rgba(222, 177, 138, 0.15)' },
  others: { ink: '#DFC17D', mid: '#BA9B55', soft: 'rgba(223, 193, 125, 0.15)' },
};

export const FAMILY_ORDER = [
  'baseline',
  'linear',
  'sparse',
  'hybrid',
  'kv_friendly',
  'looped',
  'residual',
  'moe',
  'memory',
  'others',
] as const;

export function toneForFamily(family: string, theme: Theme = 'light'): FamilyTone {
  const table = theme === 'dark' ? DARK_TONES : TONES;
  return table[family] ?? table.others!;
}

/** Deterministic distinct hue shift within a family so sibling curves separate cleanly. */
export function shadeHex(hex: string, index: number, total: number): string {
  if (total <= 1 || index === 0) return hex;
  const clean = hex.replace('#', '');
  if (!/^[0-9a-fA-F]{6}$/.test(clean)) return hex;
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  const factor = ((index % 5) - 2) * 0.085;
  const adj = (v: number) => Math.max(40, Math.min(235, Math.round(v * (1 + factor))));
  return `#${[adj(r), adj(g), adj(b)].map((v) => v.toString(16).padStart(2, '0')).join('')}`;
}
