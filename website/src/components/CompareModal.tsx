import { useState } from 'react';
import type { IsoFlopRow, Lang, PresetRecord } from '../lib/types';
import { fmtBytes, fmtCount, fmtFlops, fmtNum, fmtPct, type CurveMetric } from '../lib/math';
import {
  comparisonConfig,
  configProvenance,
  differingConfigKeys,
  mds6RadarAxes,
  normalizeMds6Radar,
  normalizeRadar,
  radarAxes,
  RADAR_CONTEXT_TOKENS,
} from '../lib/compare';
import {
  extractMds6Scores,
  extractNoiseFloor,
  extractProbeScore,
  extractSeedStd,
  resolveFairnessDisplay,
} from '../lib/tracks';
import { t } from '../lib/i18n';
import { DialogShell } from './DialogShell';
import { LearningChart } from './LearningChart';

interface Props { names: string[]; presets: Map<string, PresetRecord>; runs: IsoFlopRow[]; lang: Lang; onClose: () => void }
const colors = ['var(--blue)', 'var(--rose)', 'var(--sage)'];

export function CompareModal({ names, presets, runs, lang, onClose }: Props) {
  const [metric, setMetric] = useState<CurveMetric>('val_bpb');
  const [radarMode, setRadarMode] = useState<'perf' | 'mds6'>('perf');
  const selected = [...new Set(names)].slice(0, 3);
  const rows = selected.flatMap(name => { const r = runs.find(row => row.preset === name); return r ? [r] : []; });
  const configs = selected.map(name => comparisonConfig(name, presets, runs));
  const diff = differingConfigKeys(configs);
  const colorMap = new Map(selected.map((name, i) => [name, colors[i] ?? 'var(--blue)']));

  const auditedCosts = selected.map((name) => {
    const p = presets.get(name);
    if (p?.cost_audit) {
      return {
        name,
        flops_per_token: p.cost_audit.flops_per_token,
        params_active: p.cost_audit.params_active,
        kv_or_state_bytes_per_token: p.cost_audit.kv_or_state_bytes_per_token,
        fixed_state_bytes: p.cost_audit.fixed_state_bytes,
      };
    }
    const r = runs.find((row) => row.preset === name);
    return {
      name,
      flops_per_token: r?.flops_per_token ?? 0,
      params_active: r?.params_active ?? 0,
      kv_or_state_bytes_per_token: r?.kv_or_state_bytes_per_token ?? 0,
      fixed_state_bytes: r?.fixed_state_bytes ?? 0,
    };
  });

  const costMetrics = [
    { key: 'flops_per_token', label: lang === 'zh' ? 'FLOPs / 词元' : 'FLOPs / tok', fmt: fmtFlops },
    { key: 'params_active', label: lang === 'zh' ? '激活参数' : 'Active Params', fmt: fmtCount },
    { key: 'kv_or_state_bytes_per_token', label: lang === 'zh' ? 'KV / 词元' : 'KV / tok', fmt: fmtBytes },
    { key: 'fixed_state_bytes', label: lang === 'zh' ? '固定状态字节' : 'Fixed State', fmt: fmtBytes },
  ] as const;

  const xy = (axis: number, scale: number) => {
    const a = axis * Math.PI / 3 - Math.PI / 2;
    return [220 + Math.cos(a) * 125 * scale, 175 + Math.sin(a) * 125 * scale] as const;
  };
  const polygon = (values: number[]) => values.map((v, i) => xy(i, v).join(',')).join(' ');

  return (
    <DialogShell label={lang === 'zh' ? '预设对比' : 'Preset comparison'} onClose={onClose}>
      <div className="compare-modal">
        <header className="modal-head">
          <h2>{lang === 'zh' ? '预设对比' : 'Preset comparison'}</h2>
          <button type="button" className="btn-secondary" onClick={onClose}>{lang === 'zh' ? '关闭' : 'Close'} ×</button>
        </header>
        <div className="compare-legend">
          {selected.map(name => (
            <span key={name} style={{ color: colorMap.get(name) }}>
              ● {name}{!rows.some(r => r.preset === name) ? (lang === 'zh' ? ' · 仅目录审计' : ' · catalog audited') : ''}
            </span>
          ))}
        </div>

        {/* Audited Cost & State Delta visual bars (works for ALL presets) */}
        <div className="card" style={{ padding: 14, marginBottom: 14, background: 'var(--surface-tint)' }}>
          <strong style={{ display: 'block', fontSize: 13.5, color: 'var(--ink-strong)', marginBottom: 10 }}>
            {lang === 'zh' ? '静态审计开销与状态对比（支持全目录预设）' : 'Audited Cost & State Delta (all catalog presets)'}
          </strong>
          <div className="two-col" style={{ gap: 12 }}>
            {costMetrics.map((cm) => {
              const vals = auditedCosts.map((c) => c[cm.key]);
              const maxVal = Math.max(1, ...vals);
              const anchorVal = vals[0] ?? 0;
              return (
                <div key={cm.key} className="kv-item" style={{ background: 'var(--surface)' }}>
                  <span style={{ marginBottom: 6, fontWeight: 600 }}>{cm.label}</span>
                  <div style={{ display: 'grid', gap: 6 }}>
                    {auditedCosts.map((c, idx) => {
                      const val = c[cm.key];
                      const pct = Math.max(val > 0 ? 4 : 0, (val / maxVal) * 100);
                      const deltaPct = idx > 0 && anchorVal > 0 ? ((val - anchorVal) / anchorVal) * 100 : null;
                      return (
                        <div key={c.name}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, gap: 6 }}>
                            <span className="mono" style={{ color: colorMap.get(c.name) }}>{c.name}</span>
                            <span className="mono nowrap-num" style={{ color: 'var(--ink-strong)' }}>
                              {cm.fmt(val)}
                              {deltaPct !== null && (
                                <small style={{ color: deltaPct <= 0 ? 'var(--sage)' : 'var(--rose)', marginLeft: 5 }}>
                                  ({deltaPct >= 0 ? '+' : ''}{deltaPct.toFixed(0)}%)
                                </small>
                              )}
                            </span>
                          </div>
                          <div style={{ height: 6, borderRadius: 999, background: 'var(--surface-subtle)', overflow: 'hidden', marginTop: 2 }}>
                            <div style={{ width: `${pct.toFixed(1)}%`, height: '100%', background: colorMap.get(c.name) }} />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, margin: '10px 0 8px' }}>
          <div className="seg-group" role="tablist" aria-label={lang === 'zh' ? '雷达图维度切换' : 'Radar axis mode'}>
            <button
              type="button"
              role="tab"
              aria-selected={radarMode === 'perf'}
              className={`seg-btn ${radarMode === 'perf' ? 'active' : ''}`}
              onClick={() => setRadarMode('perf')}
            >
              {lang === 'zh' ? '综合性能雷达' : 'Performance Radar'}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={radarMode === 'mds6'}
              className={`seg-btn ${radarMode === 'mds6' ? 'active' : ''}`}
              onClick={() => setRadarMode('mds6')}
            >
              {lang === 'zh' ? 'MDS-6 六维诊断雷达' : 'MDS-6 6-Axis Radar'}
            </button>
          </div>
        </div>

        {radarMode === 'perf' ? (
          <>
            <p>{lang === 'zh' ? 'T0 合成诊断。雷达图按当前全部运行逐轴归一化；越外越优，常量轴取 0.5。缺失测量不绘制。' : 'T0 synthetic diagnostics. Each radar axis is normalized across all available runs; outward is better, constant axes are 0.5. Missing measurements are omitted.'}</p>
            <p>{lang === 'zh' ? `状态成本按 ${RADAR_CONTEXT_TOKENS} 词元上下文摊销：每词元缓存字节 + 固定状态字节 / ${RADAR_CONTEXT_TOKENS}。` : `State cost assumes a ${RADAR_CONTEXT_TOKENS}-token context: cache bytes/token + fixed-state bytes / ${RADAR_CONTEXT_TOKENS}.`}</p>
            <svg viewBox="0 0 440 350" style={{ width: '100%', maxHeight: 350 }} role="img" aria-label={lang === 'zh' ? '六维归一化性能雷达图' : 'Six-axis normalized performance radar'}>
              {[0.25, 0.5, 0.75, 1].map(v => <polygon key={v} points={polygon(Array(6).fill(v))} fill="none" stroke="var(--line)" />)}
              {radarAxes.map((axis, i) => { const [x, y] = xy(i, 1); const [lx, ly] = xy(i, 1.26); return <g key={axis.key}><line x1={220} y1={175} x2={x} y2={y} stroke="var(--line)" /><text x={lx} y={ly} textAnchor="middle" fill="var(--ink-soft)" fontSize={12}>{axis[lang]}</text></g>; })}
              {rows.map(row => { const scores = normalizeRadar(row, runs); if (scores.some(v => v === null)) return null; return <polygon key={row.preset} points={polygon(scores as number[])} fill={colorMap.get(row.preset)} fillOpacity={0.12} stroke={colorMap.get(row.preset)} strokeWidth={2}><title>{row.preset}</title></polygon>; })}
            </svg>
          </>
        ) : (
          <>
            <p>
              {lang === 'zh'
                ? 'MDS-6 六维机理诊断雷达（归一化得分 0–1，越外越强）：关联召回、状态跟踪、复制/归纳、长程斜率、分词 BPB 与尖峰稳健度。'
                : 'MDS-6 six-axis mechanistic diagnostic radar (0–1 absolute normalized scores; outward is stronger): recall/NIAH, state tracking, copy/induction, context slope, tokenizer BPB, and spike health.'}
            </p>
            <svg viewBox="0 0 440 350" style={{ width: '100%', maxHeight: 350 }} role="img" aria-label={lang === 'zh' ? 'MDS-6 六维诊断雷达图' : 'MDS-6 six-axis diagnostic radar'}>
              {[0.25, 0.5, 0.75, 1].map(v => <polygon key={v} points={polygon(Array(6).fill(v))} fill="none" stroke="var(--line)" />)}
              {mds6RadarAxes.map((axis, i) => {
                const [x, y] = xy(i, 1);
                const [lx, ly] = xy(i, 1.26);
                return (
                  <g key={axis.key}>
                    <line x1={220} y1={175} x2={x} y2={y} stroke="var(--line)" />
                    <text x={lx} y={ly} textAnchor="middle" fill="var(--ink-soft)" fontSize={11.5}>{axis[lang]}</text>
                  </g>
                );
              })}
              {rows.map(row => {
                const scores = normalizeMds6Radar(row);
                if (scores.some(v => v === null)) return null;
                return (
                  <polygon
                    key={row.preset}
                    points={polygon(scores as number[])}
                    fill={colorMap.get(row.preset)}
                    fillOpacity={0.14}
                    stroke={colorMap.get(row.preset)}
                    strokeWidth={2}
                  >
                    <title>{row.preset}</title>
                  </polygon>
                );
              })}
            </svg>
            {!rows.some((r) => normalizeMds6Radar(r).every((v) => v !== null)) && (
              <div className="scope-banner" style={{ marginBottom: 12 }}>
                {lang === 'zh'
                  ? '所选实测运行暂未附带完整 MDS-6 (`lmhub-diag-v1`) 六维诊断字段；T0-v2 导出更新后将自动绘制。'
                  : 'Selected runs do not attach full MDS-6 (`lmhub-diag-v1`) 6-axis scores yet; polygons populate once T0-v2 diagnostics are exported.'}
              </div>
            )}
          </>
        )}

        <h3>{lang === 'zh' ? '原始 KPI 对比表' : 'Raw KPI comparison'}</h3>
        <div className="table-wrap" style={{ marginBottom: 14 }}>
          <table className="ed-table">
            <thead>
              <tr>
                <th>{lang === 'zh' ? '指标' : 'Metric'}</th>
                {selected.map((name) => (
                  <th key={name} className="num" style={{ color: colorMap.get(name) }}>
                    {name}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              <tr>
                <th>{t(lang, 'valBpb')}</th>
                {selected.map((name) => {
                  const r = rows.find((x) => x.preset === name);
                  const std = r ? extractSeedStd(r, 'val_bpb') : null;
                  return (
                    <td key={name} className="num mono">
                      {r ? `${fmtNum(r.val_bpb, 4)}${std !== null ? ` ± ${fmtNum(std, 3)}` : ''}` : '—'}
                    </td>
                  );
                })}
              </tr>
              <tr>
                <th>{t(lang, 'valLoss')}</th>
                {selected.map((name) => {
                  const r = rows.find((x) => x.preset === name);
                  return <td key={name} className="num mono">{r ? fmtNum(r.val_loss, 4) : '—'}</td>;
                })}
              </tr>
              <tr>
                <th>{t(lang, 'mqarAcc')}</th>
                {selected.map((name) => {
                  const r = rows.find((x) => x.preset === name);
                  return <td key={name} className="num mono">{r ? fmtPct(r.mqar_acc, 1) : '—'}</td>;
                })}
              </tr>
              <tr>
                <th>{t(lang, 'inductionAcc')}</th>
                {selected.map((name) => {
                  const r = rows.find((x) => x.preset === name);
                  const val = r ? extractProbeScore(r.copy_induction, r.induction_acc) : undefined;
                  return <td key={name} className="num mono">{val !== undefined ? fmtPct(val, 1) : '—'}</td>;
                })}
              </tr>
              <tr>
                <th>{t(lang, 'stateTrackWord')}</th>
                {selected.map((name) => {
                  const r = rows.find((x) => x.preset === name);
                  const val = r ? extractProbeScore(r.state_tracking, r.state_track_acc) : undefined;
                  return <td key={name} className="num mono">{val !== undefined ? fmtPct(val, 1) : '—'}</td>;
                })}
              </tr>
              <tr>
                <th>{t(lang, 'mds6Word')}</th>
                {selected.map((name) => {
                  const r = rows.find((x) => x.preset === name);
                  const mds = r ? extractMds6Scores(r.mds6) : null;
                  return (
                    <td key={name} className="num mono">
                      {mds?.composite !== null && mds?.composite !== undefined ? `${fmtNum(mds.composite, 3)} (${mds.aboveCount}/${mds.totalAxes})` : '—'}
                    </td>
                  );
                })}
              </tr>
              <tr>
                <th>{t(lang, 'tokPerSec')}</th>
                {selected.map((name) => {
                  const r = rows.find((x) => x.preset === name);
                  return <td key={name} className="num mono">{r ? Math.round(r.tokens_per_sec).toLocaleString() : '—'}</td>;
                })}
              </tr>
              <tr>
                <th>{t(lang, 'paramsActive')} / {t(lang, 'paramsTotal')}</th>
                {selected.map((name) => {
                  const cost = auditedCosts.find((c) => c.name === name);
                  const r = rows.find((x) => x.preset === name);
                  const pTotal = presets.get(name)?.cost_audit.params_total ?? r?.params_total;
                  return (
                    <td key={name} className="num mono">
                      {cost ? fmtCount(cost.params_active) : '—'} / {pTotal !== undefined ? fmtCount(pTotal) : '—'}
                    </td>
                  );
                })}
              </tr>
              <tr>
                <th>{t(lang, 'kvPerTok')} · {t(lang, 'fixedState')}</th>
                {selected.map((name) => {
                  const cost = auditedCosts.find((c) => c.name === name);
                  return (
                    <td key={name} className="num mono">
                      {cost ? `${fmtBytes(cost.kv_or_state_bytes_per_token)} · ${fmtBytes(cost.fixed_state_bytes)}` : '—'}
                    </td>
                  );
                })}
              </tr>
              <tr>
                <th>{t(lang, 'flopsPerTok')} ({t(lang, 'relErrWord')})</th>
                {selected.map((name) => {
                  const cost = auditedCosts.find((c) => c.name === name);
                  const r = rows.find((x) => x.preset === name);
                  return (
                    <td key={name} className="num mono">
                      {cost ? fmtFlops(cost.flops_per_token) : '—'}{r ? ` (${fmtPct(r.rel_flops_err, 2)})` : ''}
                    </td>
                  );
                })}
              </tr>
              <tr>
                <th>{t(lang, 'fairnessWord')}</th>
                {selected.map((name) => {
                  const r = rows.find((x) => x.preset === name);
                  if (!r) return <td key={name} className="num">—</td>;
                  const fair = resolveFairnessDisplay(r, lang);
                  const nf = extractNoiseFloor(r);
                  return (
                    <td key={name} className="num">
                      <span className={`status-badge ${fair.tone}`} title={fair.tooltip}>
                        {fair.label}
                      </span>
                      {nf.above !== null && (
                        <div style={{ fontSize: 11, color: 'var(--muted)', marginTop: 2 }}>
                          {nf.above ? t(lang, 'aboveNoiseLabel') : t(lang, 'withinNoiseLabel')}
                        </div>
                      )}
                    </td>
                  );
                })}
              </tr>
            </tbody>
          </table>
        </div>
        <label>{lang === 'zh' ? '学习曲线指标' : 'Learning curve metric'} <select value={metric} onChange={e => setMetric(e.target.value as CurveMetric)}>{(['val_bpb', 'val_loss', 'mqar_acc', 'induction_acc'] as const).map(value => <option key={value} value={value}>{lang === 'zh' ? ({ val_bpb: '验证 BPB', val_loss: '验证损失', mqar_acc: '关联召回准确率', induction_acc: '归纳准确率' }[value]) : ({ val_bpb: 'Validation BPB', val_loss: 'Validation loss', mqar_acc: 'MQAR accuracy', induction_acc: 'Induction accuracy' }[value])}</option>)}</select></label>
        {rows.length ? <LearningChart runs={rows} metric={metric} cursorStep={Math.max(1, ...rows.flatMap(r => r.learning_curve.map(p => p.step)))} colorMap={colorMap} focusedPreset={null} lang={lang} /> : <p>{lang === 'zh' ? '所选预设暂无实测学习曲线（上方已展示静态审计成本对比）。' : 'No measured T0 curves for these presets (static audited cost bars shown above).'}</p>}
        <h3>{lang === 'zh' ? '配置差异' : 'Configuration differences'}</h3>
        {diff.length ? <div className="table-wrap"><table className="ed-table"><thead><tr><th>{lang === 'zh' ? '配置项' : 'Field'}</th>{selected.map(name => <th key={name}>{name} <small style={{ display: 'block', fontWeight: 400, color: 'var(--muted)' }}>{configProvenance(name, runs) === 'calibrated' ? (lang === 'zh' ? 'T0 校准' : 'T0 Calibrated') : (lang === 'zh' ? '目录默认' : 'Catalog Default')}</small></th>)}</tr></thead><tbody>{diff.map(key => <tr key={key}><th>{key}</th>{configs.map((config, i) => <td key={selected[i] ?? i}>{config[key] === undefined ? '—' : String(config[key])}</td>)}</tr>)}</tbody></table></div> : <p>{lang === 'zh' ? '可用配置中没有差异。' : 'No differences in the available configurations.'}</p>}
      </div>
    </DialogShell>
  );
}
