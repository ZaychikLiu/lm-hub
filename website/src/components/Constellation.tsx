import React, { useState } from 'react';
import type { IsoFlopRow, Lang, PresetRecord, Theme } from '../lib/types';
import { familyLabel, t } from '../lib/i18n';
import { toneForFamily } from '../lib/palette';
import { fmtNum, fmtPct, placeScatterLabels } from '../lib/math';

interface ConstellationProps {
  runs: IsoFlopRow[];
  presets: Map<string, PresetRecord>;
  lang: Lang;
  theme: Theme;
  onSelectPreset: (presetName: string) => void;
}

type YAxisMode = 'tokens_per_sec' | 'mqar_acc';

export const Constellation: React.FC<ConstellationProps> = ({
  runs,
  presets,
  lang,
  theme,
  onSelectPreset,
}) => {
  const [hovered, setHovered] = useState<string | null>(null);
  const [yMode, setYMode] = useState<YAxisMode>('tokens_per_sec');

  const w = 640;
  const h = 356;
  const pad = { l: 64, r: 28, t: 28, b: 44 };

  const valid = runs.filter(
    (r) =>
      Number.isFinite(r.val_bpb) &&
      Number.isFinite(yMode === 'tokens_per_sec' ? r.tokens_per_sec : r.mqar_acc),
  );
  if (!valid.length) return null;

  const xs = valid.map((r) => r.val_bpb);
  const ys = valid.map((r) => (yMode === 'tokens_per_sec' ? r.tokens_per_sec : r.mqar_acc));

  const rawMinX = Math.min(...xs);
  const rawMaxX = Math.max(...xs);
  const xMargin = Math.max(0.05, (rawMaxX - rawMinX) * 0.14);
  const minX = rawMinX - xMargin;
  const maxX = rawMaxX + xMargin;

  const rawMinY = Math.min(...ys);
  const rawMaxY = yMode === 'mqar_acc' ? Math.max(0.05, ...ys) : Math.max(...ys);
  const ySpan = Math.max(1e-4, rawMaxY - rawMinY);
  const minY = rawMinY - ySpan * 0.12;
  const maxY = rawMaxY + ySpan * 0.14;

  const mapX = (val: number) =>
    pad.l + ((val - minX) / Math.max(1e-6, maxX - minX)) * (w - pad.l - pad.r);
  const mapY = (val: number) =>
    h - pad.b - ((val - minY) / Math.max(1e-6, maxY - minY)) * (h - pad.t - pad.b);

  const points = valid.map((r) => {
    const meta = presets.get(r.preset);
    const family = meta?.family ?? 'others';
    const yVal = yMode === 'tokens_per_sec' ? r.tokens_per_sec : r.mqar_acc;
    const px = mapX(r.val_bpb);
    const py = mapY(yVal);
    const isBase = r.preset === 'dense_gqa';
    const rad = isBase ? 8 : 6;
    const priority =
      (isBase ? 1000 : 0) +
      (r.preset === 'loop_prc' || r.preset === 'engram_gqa' || r.preset === 'mla' ? 500 : 0) +
      (r.preset === 'kda' || r.preset === 'hybrid_kda_mla_3_1' || r.preset === 'dsa' ? 300 : 0) +
      (yVal / Math.max(1e-4, rawMaxY)) * 100 -
      r.val_bpb * 10;
    return {
      row: r,
      family,
      px,
      py,
      r: rad,
      label: r.preset,
      priority,
    };
  });

  const placed = placeScatterLabels(
    points.map((p) => ({
      id: p.row.preset,
      px: p.px,
      py: p.py,
      r: p.r,
      label: p.label,
      priority: p.priority,
    })),
    { minX: pad.l - 4, maxX: w - pad.r + 6, minY: pad.t - 6, maxY: h - pad.b + 4 },
  );

  const hoveredPoint = hovered ? points.find((p) => p.row.preset === hovered) : null;
  const seenFamilies = Array.from(new Set(points.map((p) => p.family)));

  const fmtTickY = (v: number) =>
    yMode === 'tokens_per_sec' ? `${(v / 1000).toFixed(0)}k` : fmtPct(v, 0);

  return (
    <div className="constellation-card">
      <div className="constellation-head">
        <div>
          <h2 style={{ margin: 0, fontSize: 14, fontWeight: 600, color: 'var(--ink-strong)' }}>
            {t(lang, 'constellationTitle')}
          </h2>
          <span style={{ fontSize: 12, color: 'var(--muted)' }}>
            {t(lang, 'constellationSub')}
          </span>
        </div>

        <div className="seg-group" role="tablist" aria-label="Constellation Y axis">
          <button
            type="button"
            role="tab"
            aria-selected={yMode === 'tokens_per_sec'}
            className={`seg-btn ${yMode === 'tokens_per_sec' ? 'active' : ''}`}
            onClick={() => setYMode('tokens_per_sec')}
          >
            {t(lang, 'tokPerSec')}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={yMode === 'mqar_acc'}
            className={`seg-btn ${yMode === 'mqar_acc' ? 'active' : ''}`}
            onClick={() => setYMode('mqar_acc')}
          >
            {t(lang, 'mqarAcc')}
          </button>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="constellation-svg"
        role="img"
        aria-label={t(lang, 'constellationTitle')}
      >
        {/* Top-left Pareto preference tint */}
        <rect
          x={pad.l}
          y={pad.t}
          width={(w - pad.l - pad.r) * 0.45}
          height={(h - pad.t - pad.b) * 0.48}
          rx={10}
          fill="var(--sage-soft)"
          opacity={0.55}
        />

        {[0.25, 0.5, 0.75].map((f) => {
          const gx = pad.l + f * (w - pad.l - pad.r);
          const gy = pad.t + f * (h - pad.t - pad.b);
          return (
            <g key={f} stroke="var(--line)" strokeDasharray="3 4" opacity={0.85}>
              <line x1={gx} y1={pad.t} x2={gx} y2={h - pad.b} />
              <line x1={pad.l} y1={gy} x2={w - pad.r} y2={gy} />
            </g>
          );
        })}

        <line x1={pad.l} y1={h - pad.b} x2={w - pad.r} y2={h - pad.b} stroke="var(--line-strong)" />
        <line x1={pad.l} y1={pad.t} x2={pad.l} y2={h - pad.b} stroke="var(--line-strong)" />

        <text x={w / 2} y={h - 10} textAnchor="middle" fill="var(--muted)" fontSize={12.5}>
          {t(lang, 'constellationX')}
        </text>
        <text
          x={16}
          y={h / 2}
          textAnchor="middle"
          fill="var(--muted)"
          fontSize={12.5}
          transform={`rotate(-90 16 ${h / 2})`}
        >
          {yMode === 'tokens_per_sec' ? t(lang, 'constellationYTok') : t(lang, 'constellationYMqar')}
        </text>

        <text x={pad.l} y={h - pad.b + 16} textAnchor="start" fill="var(--muted)" fontSize={11.5}>
          {fmtNum(minX, 2)}
        </text>
        <text x={w - pad.r} y={h - pad.b + 16} textAnchor="end" fill="var(--muted)" fontSize={11.5}>
          {fmtNum(maxX, 2)}
        </text>
        <text x={pad.l - 7} y={pad.t + 8} textAnchor="end" fill="var(--muted)" fontSize={11.5}>
          {fmtTickY(maxY)}
        </text>
        <text x={pad.l - 7} y={h - pad.b} textAnchor="end" fill="var(--muted)" fontSize={11.5}>
          {fmtTickY(Math.max(0, minY))}
        </text>

        {points.map((pt) => {
          const tone = toneForFamily(pt.family, theme);
          const isHover = hovered === pt.row.preset;
          const isBase = pt.row.preset === 'dense_gqa';
          const dim = hovered !== null && !isHover;
          return (
            <g
              key={pt.row.preset}
              role="button"
              tabIndex={0}
              aria-label={`${pt.row.preset}: BPB ${fmtNum(pt.row.val_bpb, 3)}`}
              style={{ cursor: 'pointer', transition: 'opacity 140ms ease' }}
              opacity={dim ? 0.28 : 1}
              onMouseEnter={() => setHovered(pt.row.preset)}
              onMouseLeave={() => setHovered(null)}
              onClick={() => onSelectPreset(pt.row.preset)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  onSelectPreset(pt.row.preset);
                }
              }}
            >
              {isBase && (
                <circle
                  cx={pt.px}
                  cy={pt.py}
                  r={pt.r + 4}
                  fill="none"
                  stroke={tone.ink}
                  strokeDasharray="3 2"
                  strokeWidth={1.4}
                />
              )}
              <circle
                cx={pt.px}
                cy={pt.py}
                r={isHover ? pt.r + 2 : pt.r}
                fill={tone.ink}
                fillOpacity={0.9}
                stroke="var(--surface)"
                strokeWidth={1.6}
              />
            </g>
          );
        })}

        {points.map((pt) => {
          const pos = placed.get(pt.row.preset);
          if (!pos) return null;
          const isHover = hovered === pt.row.preset;
          const tone = toneForFamily(pt.family, theme);
          return (
            <g key={`lbl-${pt.row.preset}`} style={{ pointerEvents: 'none' }} opacity={hovered && !isHover ? 0.25 : 0.96}>
              {pos.leader && (
                <line
                  x1={pos.leader.x1}
                  y1={pos.leader.y1}
                  x2={pos.leader.x2}
                  y2={pos.leader.y2}
                  stroke={tone.mid}
                  strokeWidth={1}
                />
              )}
              <text
                x={pos.x}
                y={pos.y}
                textAnchor={pos.anchor}
                fontSize={isHover || pt.row.preset === 'dense_gqa' ? 12 : 11.5}
                fontWeight={isHover || pt.row.preset === 'dense_gqa' ? 600 : 500}
                fill={isHover ? tone.ink : 'var(--ink-soft)'}
              >
                {pos.text}
              </text>
            </g>
          );
        })}

        {hoveredPoint && (
          <g
            transform={`translate(${Math.min(w - 208, Math.max(pad.l, hoveredPoint.px + 10))}, ${Math.max(pad.t, hoveredPoint.py - 48)})`}
          >
            <rect width={200} height={46} rx={10} fill="var(--surface)" stroke="var(--line-strong)" />
            <text x={10} y={18} fontSize={12} fontWeight={600} fill="var(--ink-strong)">
              {hoveredPoint.row.preset}
            </text>
            <text x={10} y={35} fontSize={11.5} fill="var(--muted)">
              BPB {fmtNum(hoveredPoint.row.val_bpb, 3)} · {Math.round(hoveredPoint.row.tokens_per_sec / 1000)}k tok/s
            </text>
          </g>
        )}
      </svg>

      <div className="constellation-legend">
        {seenFamilies.map((fam) => (
          <span key={fam} className="legend-dot">
            <i style={{ background: toneForFamily(fam, theme).ink }} />
            <span>{familyLabel(fam, lang)}</span>
          </span>
        ))}
      </div>
    </div>
  );
};
