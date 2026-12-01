import { paretoFrontier } from '../lib/pareto';
import { useElementWidth } from '../lib/useElementWidth';
import React, { useState } from 'react';
import type { IsoFlopRow, Lang, PresetRecord, Theme } from '../lib/types';
import { familyLabel, t } from '../lib/i18n';
import { toneForFamily } from '../lib/palette';
import { fmtNum, fmtPct, fmtSigned, placeScatterLabels } from '../lib/math';
import { inferRunFamily } from '../lib/tracks';
import { TabList } from './TabList';

interface ConstellationProps {
  runs: IsoFlopRow[];
  presets: Map<string, PresetRecord>;
  lang: Lang;
  theme: Theme;
  activeFamily?: string;
  onSelectFamily?: (family: string) => void;
  onPinPreset?: (name: string) => void;
  onSelectPreset: (presetName: string) => void;
}

type YAxisMode = 'mqar_acc' | 'tokens_per_sec';

export const Constellation: React.FC<ConstellationProps> = ({
  runs,
  presets,
  lang,
  theme,
  onSelectPreset,
  activeFamily = 'all',
  onSelectFamily,
  onPinPreset,
}) => {
  const [wrapRef, width] = useElementWidth<HTMLDivElement>(580);
  const [hovered, setHovered] = useState<string | null>(null);
  const [yMode, setYMode] = useState<YAxisMode>('mqar_acc');



  const w = Math.max(340, width);
  const h = w < 460 ? 290 : 340;
  const pad = { l: w < 460 ? 50 : 60, r: 22, t: 24, b: 42 };

  const valid = runs.filter(
    (r) =>
      Number.isFinite(r.val_bpb) &&
      Number.isFinite(yMode === 'tokens_per_sec' ? r.tokens_per_sec : r.mqar_acc),
  );
  if (!valid.length) return null;

  const baseline = valid.find((r) => r.preset === 'dense_gqa');
  const xs = valid.map((r) => r.val_bpb);
  const ys = valid.map((r) => (yMode === 'tokens_per_sec' ? r.tokens_per_sec : r.mqar_acc));

  const rawMinX = Math.min(...xs);
  const rawMaxX = Math.max(...xs);
  const xMargin = Math.max(0.05, (rawMaxX - rawMinX) * 0.14);
  const minX = rawMinX - xMargin;
  const maxX = rawMaxX + xMargin;

  const rawMinY = Math.min(...ys);
  const rawMaxY = yMode === 'mqar_acc' ? Math.max(0.1, ...ys) : Math.max(...ys);
  const ySpan = Math.max(1e-4, rawMaxY - rawMinY);
  const minY = Math.max(0, rawMinY - ySpan * 0.12);
  const maxY = rawMaxY + ySpan * 0.14;

  const mapX = (val: number) =>
    pad.l + ((val - minX) / Math.max(1e-6, maxX - minX)) * (w - pad.l - pad.r);
  const mapY = (val: number) =>
    h - pad.b - ((val - minY) / Math.max(1e-6, maxY - minY)) * (h - pad.t - pad.b);

  const anchorX = baseline ? mapX(baseline.val_bpb) : pad.l + (w - pad.l - pad.r) * 0.48;
  const anchorY = baseline
    ? mapY(yMode === 'tokens_per_sec' ? baseline.tokens_per_sec : baseline.mqar_acc)
    : pad.t + (h - pad.t - pad.b) * 0.5;

  const { points, placed, frontier } = React.useMemo(() => {
    const pts = valid.map((r) => {
      const family = inferRunFamily(r, presets);
      const yVal = yMode === 'tokens_per_sec' ? r.tokens_per_sec : r.mqar_acc;
      const px = mapX(r.val_bpb);
      const py = mapY(yVal);
      const isBase = r.preset === 'dense_gqa';
      const rad = isBase ? 7.5 : 5.8;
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
    const labels = placeScatterLabels(
      pts.map((p) => ({
        id: p.row.preset,
        px: p.px,
        py: p.py,
        r: p.r,
        label: p.label,
        priority: p.priority,
      })),
      { minX: pad.l - 4, maxX: w - pad.r + 4, minY: pad.t - 4, maxY: h - pad.b + 4 },
    );
    const front = paretoFrontier(pts, (p) => p.row.val_bpb, (p) => (yMode === 'tokens_per_sec' ? p.row.tokens_per_sec : p.row.mqar_acc));
    return { points: pts, placed: labels, frontier: front };
  }, [valid, presets, yMode, w, h, pad.l, pad.r, pad.t, pad.b, minX, maxX, minY, maxY, rawMaxY]);
  const tooltipWidth = Math.min(228, w - pad.l - pad.r);
  const hoveredPoint = hovered ? points.find((p) => p.row.preset === hovered) : null;
  const seenFamilies = Array.from(new Set(points.map((p) => p.family)));

  const fmtTickY = (v: number) =>
    yMode === 'tokens_per_sec' ? `${(v / 1000).toFixed(0)}k` : fmtPct(v, 0);

  const tooltipLine = (row: IsoFlopRow) => {
    const dBpb = baseline ? fmtSigned(row.val_bpb - baseline.val_bpb, 3) : '0.000';
    if (yMode === 'tokens_per_sec') {
      return `BPB ${fmtNum(row.val_bpb, 3)} (${dBpb}) · ${Math.round(row.tokens_per_sec / 1000)}k tok/s`;
    }
    return `BPB ${fmtNum(row.val_bpb, 3)} (${dBpb}) · MQAR ${fmtPct(row.mqar_acc, 1)}`;
  };

  return (
    <div className="constellation-card" ref={wrapRef}>
      <div className="constellation-head">
        <div>
          <h2>{t(lang, 'constellationTitle')}</h2>
          <span>{t(lang, 'constellationSub')}</span>
        </div>

        <TabList
          ariaLabel={lang === 'zh' ? '星图 Y 轴' : 'Constellation Y axis'}
          variant="segmented"
          value={yMode}
          onChange={setYMode}
          options={[
            { id: 'mqar_acc', label: t(lang, 'mqarAcc') },
            { id: 'tokens_per_sec', label: t(lang, 'tokPerSec') },
          ]}
        />
      </div>

      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="constellation-svg"
        role="img"
        aria-label={t(lang, 'constellationTitle')}
      >
        {/* Top-left Pareto preference quadrant anchored to Dense GQA */}
        <rect
          x={pad.l}
          y={pad.t}
          width={Math.max(24, anchorX - pad.l)}
          height={Math.max(24, anchorY - pad.t)}
          rx={10}
          fill="var(--ok-tint)"
          opacity={0.55}
        />

        <line x1={anchorX} y1={pad.t} x2={anchorX} y2={h - pad.b} stroke="var(--line-strong)" strokeDasharray="4 4" opacity={0.65} />
        <line x1={pad.l} y1={anchorY} x2={w - pad.r} y2={anchorY} stroke="var(--line-strong)" strokeDasharray="4 4" opacity={0.65} />

        {[0.25, 0.5, 0.75].map((f) => {
          const gx = pad.l + f * (w - pad.l - pad.r);
          const gy = pad.t + f * (h - pad.t - pad.b);
          return (
            <g key={f} stroke="var(--line)" strokeDasharray="3 4" opacity={0.75}>
              <line x1={gx} y1={pad.t} x2={gx} y2={h - pad.b} />
              <line x1={pad.l} y1={gy} x2={w - pad.r} y2={gy} />
            </g>
          );
        })}

        <line x1={pad.l} y1={h - pad.b} x2={w - pad.r} y2={h - pad.b} stroke="var(--line-strong)" />
        <line x1={pad.l} y1={pad.t} x2={pad.l} y2={h - pad.b} stroke="var(--line-strong)" />

        <text x={w / 2} y={h - 9} textAnchor="middle" fill="var(--muted)" fontSize={12}>
          {t(lang, 'constellationX')}
        </text>
        <text
          x={15}
          y={h / 2}
          textAnchor="middle"
          fill="var(--muted)"
          fontSize={12}
          transform={`rotate(-90 15 ${h / 2})`}
        >
          {yMode === 'tokens_per_sec' ? t(lang, 'constellationYTok') : t(lang, 'constellationYMqar')}
        </text>

        <text x={pad.l} y={h - pad.b + 15} textAnchor="start" fill="var(--muted)" fontSize={11}>
          {fmtNum(minX, 2)}
        </text>
        <text x={w - pad.r} y={h - pad.b + 15} textAnchor="end" fill="var(--muted)" fontSize={11}>
          {fmtNum(maxX, 2)}
        </text>
        <text x={pad.l - 7} y={pad.t + 8} textAnchor="end" fill="var(--muted)" fontSize={11}>
          {fmtTickY(maxY)}
        </text>
        <text x={pad.l - 7} y={h - pad.b} textAnchor="end" fill="var(--muted)" fontSize={11}>
          {fmtTickY(minY)}
        </text>

        <polyline points={frontier.map(p => `${p.px},${p.py}`).join(' ')} fill="none" stroke="var(--sage)" strokeWidth={2} strokeDasharray="6 4"><title>{lang === 'zh' ? '帕累托前沿：BPB 越低且 Y 越高越好' : 'Pareto frontier: lower BPB and higher Y are better'}</title></polyline>
        {points.map((pt) => {
          const tone = toneForFamily(pt.family, theme);
          const isHover = hovered === pt.row.preset;
          const isBase = pt.row.preset === 'dense_gqa';
          const dim = (hovered !== null && !isHover) || (activeFamily !== 'all' && pt.family !== activeFamily);
          return (
            <g
              key={pt.row.preset}
              role="button"
              tabIndex={0}
              aria-label={`${pt.row.preset}: BPB ${fmtNum(pt.row.val_bpb, 3)}`}
              style={{ cursor: 'pointer', transition: 'opacity 140ms ease' }}
              opacity={dim ? 0.28 : 1}
              onFocus={() => setHovered(pt.row.preset)}
              onBlur={() => setHovered(null)}
              onMouseEnter={() => setHovered(pt.row.preset)}
              onMouseLeave={() => setHovered(null)}
              onClick={(e) => e.shiftKey && onPinPreset ? onPinPreset(pt.row.preset) : onSelectPreset(pt.row.preset)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  if (e.shiftKey && onPinPreset) onPinPreset(pt.row.preset);
                  else onSelectPreset(pt.row.preset);
                }
              }}
            >
              {isBase && (
                <circle
                  cx={pt.px}
                  cy={pt.py}
                  r={pt.r + 4}
                  fill="none"
                  stroke={tone}
                  strokeDasharray="3 2"
                  strokeWidth={1.4}
                />
              )}
              <circle
                cx={pt.px}
                cy={pt.py}
                r={isHover ? pt.r + 2 : pt.r}
                fill={tone}
                fillOpacity={0.92}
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
            <g key={`lbl-${pt.row.preset}`} style={{ pointerEvents: 'none' }} opacity={(hovered && !isHover) || (activeFamily !== 'all' && pt.family !== activeFamily) ? 0.25 : 0.96}>
              {pos.leader && (
                <line
                  x1={pos.leader.x1}
                  y1={pos.leader.y1}
                  x2={pos.leader.x2}
                  y2={pos.leader.y2}
                  stroke={tone}
                  strokeOpacity={0.65}
                  strokeWidth={1}
                />
              )}
              <text
                x={pos.x}
                y={pos.y}
                textAnchor={pos.anchor}
                fontSize={isHover || pt.row.preset === 'dense_gqa' ? 11.5 : 11}
                fontWeight={isHover || pt.row.preset === 'dense_gqa' ? 650 : 500}
                fill={isHover ? tone : 'var(--ink-soft)'}
              >
                {pos.text}
              </text>
            </g>
          );
        })}

        {hoveredPoint && (
          <g
            transform={`translate(${Math.min(w - tooltipWidth - 8, Math.max(8, hoveredPoint.px + 10))}, ${Math.max(pad.t, hoveredPoint.py - 68)})`}
            style={{ pointerEvents: 'none' }}
          >
            <rect width={tooltipWidth} height={64} rx={10} fill="var(--surface)" stroke="var(--line-strong)" />
            <text x={10} y={18} fontSize={12} fontWeight={650} fill="var(--ink-strong)">
              {hoveredPoint.row.preset}
            </text>
            <text x={10} y={35} fontSize={11} fill="var(--muted)">
              {tooltipLine(hoveredPoint.row)}
            </text>
            <text x={10} y={52} fontSize={11} fill="var(--muted)">
              {yMode === 'tokens_per_sec' ? `${Math.round(hoveredPoint.row.tokens_per_sec / 1000)}k tok/s` : `MQAR ${fmtPct(hoveredPoint.row.mqar_acc, 1)}`}
            </text>
          </g>
        )}
      </svg>

      <div className="constellation-legend">
        <span>{lang === 'zh' ? '虚线：帕累托前沿' : 'Dashed: Pareto frontier'}</span>
        {onPinPreset && <label>{lang === 'zh' ? '加入对比（也可 Shift+点击）' : 'Pin to compare (or Shift+click)'} <select value="" onChange={e => { if (e.target.value) onPinPreset(e.target.value); }}><option value="">{lang === 'zh' ? '选择预设' : 'Choose preset'}</option>{valid.map(row => <option key={row.preset} value={row.preset}>{row.preset}</option>)}</select></label>}
        {seenFamilies.map((fam) => (
          onSelectFamily ? (
            <button
              key={fam}
              type="button"
              className="legend-dot"
              aria-pressed={activeFamily === fam}
              onClick={() => onSelectFamily(activeFamily === fam ? 'all' : fam)}
            >
              <i style={{ background: toneForFamily(fam, theme) }} />
              <span>{familyLabel(fam, lang)}</span>
            </button>
          ) : (
            <span key={fam} className="legend-dot">
              <i style={{ background: toneForFamily(fam, theme) }} />
              <span>{familyLabel(fam, lang)}</span>
            </span>
          )
        ))}
      </div>
    </div>
  );
};
