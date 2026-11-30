import { useState } from 'react';
import type { IsoFlopRow, Lang, PresetRecord } from '../lib/types';
import type { CurveMetric } from '../lib/math';
import { comparisonConfig, configProvenance, differingConfigKeys, normalizeRadar, radarAxes, RADAR_CONTEXT_TOKENS } from '../lib/compare';
import { DialogShell } from './DialogShell';
import { LearningChart } from './LearningChart';
interface Props { names: string[]; presets: Map<string, PresetRecord>; runs: IsoFlopRow[]; lang: Lang; onClose: () => void }
const colors = ['var(--blue)', 'var(--rose)', 'var(--sage)'];
export function CompareModal({ names, presets, runs, lang, onClose }: Props) {
  const [metric, setMetric] = useState<CurveMetric>('val_bpb');
  const selected = [...new Set(names)].slice(0, 3);
  const rows = selected.flatMap(name => { const r = runs.find(row => row.preset === name); return r ? [r] : []; });
  const configs = selected.map(name => comparisonConfig(name, presets, runs));
  const diff = differingConfigKeys(configs);
  const colorMap = new Map(selected.map((name, i) => [name, colors[i] ?? 'var(--blue)']));
  const xy = (axis: number, scale: number) => {
    const a = axis * Math.PI / 3 - Math.PI / 2;
    return [220 + Math.cos(a) * 125 * scale, 175 + Math.sin(a) * 125 * scale] as const;
  };
  const polygon = (values: number[]) => values.map((v, i) => xy(i, v).join(',')).join(' ');
  return <DialogShell label={lang === 'zh' ? '预设对比' : 'Preset comparison'} onClose={onClose}>
    <div className="compare-modal">
      <header className="modal-head"><h2>{lang === 'zh' ? '预设对比' : 'Preset comparison'}</h2><button type="button" className="btn-secondary" onClick={onClose}>{lang === 'zh' ? '关闭' : 'Close'} ×</button></header>
      <div className="compare-legend">{selected.map(name => <span key={name} style={{ color: colorMap.get(name) }}>● {name}{!rows.some(r => r.preset === name) ? (lang === 'zh' ? ' · 无测量数据' : ' · no measured run') : ''}</span>)}</div>
      <p>{lang === 'zh' ? 'T0 合成诊断。雷达图按当前全部运行逐轴归一化；越外越优，常量轴取 0.5。缺失测量不绘制。' : 'T0 synthetic diagnostics. Each radar axis is normalized across all available runs; outward is better, constant axes are 0.5. Missing measurements are omitted.'}</p>
      <p>{lang === 'zh' ? `状态成本按 ${RADAR_CONTEXT_TOKENS} 词元上下文摊销：每词元缓存字节 + 固定状态字节 / ${RADAR_CONTEXT_TOKENS}。` : `State cost assumes a ${RADAR_CONTEXT_TOKENS}-token context: cache bytes/token + fixed-state bytes / ${RADAR_CONTEXT_TOKENS}.`}</p>
      <svg viewBox="0 0 440 350" style={{ width: '100%', maxHeight: 350 }} role="img" aria-label={lang === 'zh' ? '六维归一化性能雷达图' : 'Six-axis normalized performance radar'}>
        {[0.25, 0.5, 0.75, 1].map(v => <polygon key={v} points={polygon(Array(6).fill(v))} fill="none" stroke="var(--line)" />)}
        {radarAxes.map((axis, i) => { const [x, y] = xy(i, 1); const [lx, ly] = xy(i, 1.26); return <g key={axis.key}><line x1={220} y1={175} x2={x} y2={y} stroke="var(--line)" /><text x={lx} y={ly} textAnchor="middle" fill="var(--ink-soft)" fontSize={12}>{axis[lang]}</text></g>; })}
        {rows.map(row => { const scores = normalizeRadar(row, runs); if (scores.some(v => v === null)) return null; return <polygon key={row.preset} points={polygon(scores as number[])} fill={colorMap.get(row.preset)} fillOpacity={0.12} stroke={colorMap.get(row.preset)} strokeWidth={2}><title>{row.preset}</title></polygon>; })}
      </svg>
      <label>{lang === 'zh' ? '学习曲线指标' : 'Learning curve metric'} <select value={metric} onChange={e => setMetric(e.target.value as CurveMetric)}>{(['val_bpb', 'val_loss', 'mqar_acc', 'induction_acc'] as const).map(value => <option key={value} value={value}>{lang === 'zh' ? ({ val_bpb: '验证 BPB', val_loss: '验证损失', mqar_acc: '关联召回准确率', induction_acc: '归纳准确率' }[value]) : ({ val_bpb: 'Validation BPB', val_loss: 'Validation loss', mqar_acc: 'MQAR accuracy', induction_acc: 'Induction accuracy' }[value])}</option>)}</select></label>
      {rows.length ? <LearningChart runs={rows} metric={metric} cursorStep={Math.max(1, ...rows.flatMap(r => r.learning_curve.map(p => p.step)))} colorMap={colorMap} focusedPreset={null} lang={lang} /> : <p>{lang === 'zh' ? '所选预设暂无运行数据。' : 'No measured runs for these presets.'}</p>}
      <h3>{lang === 'zh' ? '配置差异' : 'Configuration differences'}</h3>
      {diff.length ? <div className="table-wrap"><table className="ed-table"><thead><tr><th>{lang === 'zh' ? '配置项' : 'Field'}</th>{selected.map(name => <th key={name}>{name} <small style={{ display: 'block', fontWeight: 400, color: 'var(--muted)' }}>{configProvenance(name, runs) === 'calibrated' ? (lang === 'zh' ? 'T0 校准' : 'T0 Calibrated') : (lang === 'zh' ? '目录默认' : 'Catalog Default')}</small></th>)}</tr></thead><tbody>{diff.map(key => <tr key={key}><th>{key}</th>{configs.map((config, i) => <td key={selected[i] ?? i}>{config[key] === undefined ? '—' : String(config[key])}</td>)}</tr>)}</tbody></table></div> : <p>{lang === 'zh' ? '可用配置中没有差异。' : 'No differences in the available configurations.'}</p>}
    </div>
  </DialogShell>;
}
