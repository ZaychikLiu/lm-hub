import { useState } from 'react';
import type { KvWallPoint, SystemsData, Lang } from '../lib/types';
import { HARDWARE } from '../lib/roofline';
import { t } from '../lib/i18n';
import { fmtNum } from '../lib/math';
const COLORS = Array.from({ length: 12 }, (_, i) => `var(--kv-${i})`);
const gb = (point: number | KvWallPoint) => typeof point === 'number' ? point : point.total_gb ?? point.kv_gb + point.state_gb;
export function KvWallChart({ systems, lang }: { systems: SystemsData; lang: Lang }) {
  const [target, setTarget] = useState('b200');
  const [isolated, setIsolated] = useState<string | null>(null);
  const [hover, setHover] = useState('');
  const [crosshair, setCrosshair] = useState<{ seq: number; size: number } | null>(null);
  const tr = (en: string, zh: string) => lang === 'zh' ? zh : en;
  const block = target === 'h100' && systems.kv_wall_7b_h100 ? systems.kv_wall_7b_h100 : systems.kv_wall;
  const keys = Object.keys(block.curves);
  const memory = HARDWARE.find((hw) => hw.id === block.hw_id)?.memoryGb;
  const available = memory === undefined ? undefined : Math.max(0, memory - block.model_weight_gb);
  const max = Math.max(1, available ?? 0, ...Object.values(block.curves).flatMap((points) => points.map(gb)));
  const minSeq = Math.max(1, block.seq_lens[0] ?? 1);
  const maxSeq = Math.max(minSeq * 2, block.seq_lens.at(-1) ?? minSeq * 2);
  const x = (seq: number) => 65 + Math.log(Math.max(1, seq) / minSeq) / Math.log(maxSeq / minSeq) * 440;
  const y = (value: number) => 230 - value / max * 200;
  return <div className="card">
    <h2>{t(lang, 'kvWallHeading')} ({keys.length})</h2>
    {systems.kv_wall_7b_h100 && <div className="seg-group" role="group" aria-label="KV wall target">{['b200', 'h100'].map((id) => <button key={id} type="button" className={`seg-btn ${target === id ? 'active' : ''}`} aria-pressed={target === id} onClick={() => { setTarget(id); setHover(''); setCrosshair(null); }}>{id.toUpperCase()}</button>)}</div>}
    <p className="scope-banner">{block.model_scale} · {block.hw_id} · {tr('weights', '权重')} {fmtNum(block.model_weight_gb, 1)} GB</p>
    <svg viewBox="0 0 540 285" role="img" aria-label="KV and state memory versus log context length" style={{ width: '100%', display: 'block' }}>
      <line x1={65} y1={230} x2={505} y2={230} stroke="var(--line)" />
      <line x1={65} y1={30} x2={65} y2={230} stroke="var(--line)" />
      {available !== undefined && <g><line x1={65} x2={505} y1={y(available)} y2={y(available)} stroke="var(--ink-strong)" strokeDasharray="6 4" /><text x={505} y={Math.max(15, y(available) - 7)} textAnchor="end" fontSize={11} fill="var(--ink-strong)">{tr('HBM − weights', 'HBM 扣除权重')}: {fmtNum(available, 1)} GB</text></g>}
      {Object.entries(block.crossovers).map(([name, raw]) => {
        const value = raw && typeof raw === 'object' ? Number('equal_seq_len' in raw && raw.equal_seq_len != null ? raw.equal_seq_len : 'first_smaller_seq_len' in raw ? raw.first_smaller_seq_len : NaN) : NaN;
        if (!Number.isFinite(value) || value < minSeq || value > maxSeq || (isolated && !name.includes(isolated))) return null;
        const msg = lang === 'zh'
          ? `${name}：在 ${Math.round(value)} 词元处内存交叉`
          : `${name}: equal memory at ${Math.round(value)} tokens`;
        return <g key={name}><line x1={x(value)} x2={x(value)} y1={45} y2={230} stroke="var(--muted)" strokeDasharray="2 5" opacity={.4} /><circle cx={x(value)} cy={230} r={4} fill="var(--muted)" tabIndex={0} aria-label={msg} onMouseEnter={() => setHover(msg)} onFocus={() => setHover(msg)}><title>{msg}</title></circle></g>;
      })}
      {keys.map((key, index) => {
        const points = block.curves[key] ?? [];
        const color = COLORS[index % COLORS.length] ?? 'var(--blue)';
        const pts = points.map((point, i) => ({ size: gb(point), seq: typeof point === 'number' ? block.seq_lens[i] ?? minSeq : point.seq_len }));
        return <g key={key} opacity={isolated && isolated !== key ? .12 : 1}>
          <path d={pts.map((point, i) => `${i ? 'L' : 'M'} ${x(point.seq)} ${y(point.size)}`).join(' ')} stroke={color} fill="none" strokeWidth={isolated === key ? 3 : 2} />
          {(!isolated || isolated === key) && pts.map((point) => { const label = lang === 'zh' ? `${key} · 上下文 ${point.seq.toLocaleString()} · ${fmtNum(point.size, 3)} GB` : `${key} · context ${point.seq.toLocaleString()} · ${fmtNum(point.size, 3)} GB`; return <circle key={point.seq} cx={x(point.seq)} cy={y(point.size)} r={4} fill={color} tabIndex={0} aria-label={label} onMouseEnter={() => { setHover(label); setCrosshair(point); }} onFocus={() => { setHover(label); setCrosshair(point); }}><title>{label}</title></circle>; })}
        </g>;
      })}
      {crosshair && <g pointerEvents="none"><line x1={x(crosshair.seq)} x2={x(crosshair.seq)} y1={30} y2={230} stroke="var(--ink-strong)" strokeDasharray="3 3" /><line x1={65} x2={505} y1={y(crosshair.size)} y2={y(crosshair.size)} stroke="var(--ink-strong)" strokeDasharray="3 3" /><text x={72} y={42} textAnchor="start" fill="var(--ink-strong)" fontSize={11}>{crosshair.seq.toLocaleString()} {tr('tokens', '词元')} · {fmtNum(crosshair.size, 3)} GB</text></g>}
      <text x={58} y={40} textAnchor="end" fill="var(--muted)" fontSize={11}>{fmtNum(max, 0)} GB</text>
      <text x={58} y={230} textAnchor="end" fill="var(--muted)" fontSize={11}>0</text>
      <text x={65} y={249} fill="var(--muted)" fontSize={11}>{minSeq.toLocaleString()}</text><text x={505} y={249} textAnchor="end" fill="var(--muted)" fontSize={11}>{maxSeq.toLocaleString()}</text>
      <text x={285} y={275} textAnchor="middle" fill="var(--muted)" fontSize={12}>{tr('Context length (log)', '上下文长度（对数）')}</text>
    </svg>
    <div role="status" className="scope-banner">{hover || tr('Hover or focus a point for memory details. Select a legend item to isolate its curve.', '悬停或聚焦数据点查看内存详情，点击图例可单独显示该曲线。')}</div>
    <div className="constellation-legend">{keys.map((key, i) => <button key={key} type="button" className="legend-dot" aria-pressed={isolated === key} onClick={() => setIsolated(isolated === key ? null : key)} style={{ color: 'var(--ink-strong)', background: 'transparent', border: '1px solid var(--line)', borderRadius: 6, padding: 4 }}><i style={{ background: COLORS[i % COLORS.length] }} />{key}</button>)}</div>
    <details className="disclosure"><summary>{tr('State / KV crossover annotations', '状态与 KV 内存交叉点')}</summary><ul>{Object.entries(block.crossovers).map(([name, raw]) => { const value = raw && typeof raw === 'object' ? Number('equal_seq_len' in raw && raw.equal_seq_len != null ? raw.equal_seq_len : 'first_smaller_seq_len' in raw ? raw.first_smaller_seq_len : NaN) : NaN; return <li key={name}>{name}: {Number.isFinite(value) ? `${tr('crossover at', '交叉点')} ${fmtNum(value, 0)} ${tr('tokens', '词元')}` : tr('no finite crossover', '无有限交叉点')}</li>; })}</ul></details>
    <p className="scope-banner">{block.assumptions}</p>
  </div>;
}
