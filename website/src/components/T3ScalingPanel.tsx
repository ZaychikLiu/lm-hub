import { useState } from 'react';
import type { Lang, T3ScalingManifest } from '../lib/types';
const ROADMAP = [
  ['T3', '10²⁰ FLOPs · Size sweep', '10²⁰ FLOPs · 规模扫描', 'Open cells', '开放认领'],
  ['T4', '10²¹ FLOPs · Refine fit', '10²¹ FLOPs · 拟合精修', 'Planned', '规划中'],
  ['T5', '10²² FLOPs · Forecast test', '10²² FLOPs · 预测检验', 'Planned', '规划中'],
  ['C200', 'Held-out blind target', '预留盲测目标', 'Reserved', '预留'],
] as const;


export function T3ScalingPanel({ t3, lang, onNavigateContribute }: { t3: T3ScalingManifest; lang: Lang; onNavigateContribute: (cellId?: string) => void }) {
  // T3 state
  const [t3Hw, setT3Hw] = useState<'a100_80gb' | 'h200_sxm'>('h200_sxm');
  const [t3Scenario, setT3Scenario] = useState<'lower' | 'central' | 'higher'>('central');
  const [t3Unit, setT3Unit] = useState<'days' | 'hours'>('days');
  const [selectedCellId, setSelectedCellId] = useState(t3.cells[0]?.id ?? 'dense_L16');

  const selectedCell = t3.cells.find((c) => c.id === selectedCellId) ?? t3.cells[0];
  const selectedBudget = selectedCell?.planned_budgets?.[t3Hw]?.[t3Scenario];
  const totalT3Value = t3.cells.reduce((acc, cell) => {
    const spec = cell.planned_budgets?.[t3Hw]?.[t3Scenario];
    return acc + (spec ? (t3Unit === 'days' ? spec.eight_gpu_days : spec.gpu_hours) : 0);
  }, 0);


return (
<div style={{ display: 'grid', gap: 18 }}>
          <div className="t3-roadmap">
            {ROADMAP.map(([stage, descEn, descZh, statusEn, statusZh], i) => (
              <div key={stage} className={`t3-stage ${i === 0 ? 'active' : ''}`}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
                  <strong className="mono" style={{ fontSize: 16, color: 'var(--ink-strong)' }}>{stage}</strong>
                  <span className={`status-badge ${i === 0 ? 'open' : 'info'}`}>{lang === 'zh' ? statusZh : statusEn}</span>
                </div>
                <div style={{ fontSize: 12.5, color: 'var(--ink-soft)' }}>{lang === 'zh' ? descZh : descEn}</div>
              </div>
            ))}
          </div>

          <div className="card">
            <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 12, marginBottom: 14 }}>
              <div>
                <h2 style={{ margin: '0 0 4px', fontSize: 17, color: 'var(--ink-strong)' }}>
                  {lang === 'zh' ? 'T3 开放扩展计划（10²⁰ FLOPs · 16 单元）' : 'T3 Open Scaling Sweep (10²⁰ FLOPs · 16 Planned Cells)'}
                </h2>
                <div style={{ fontSize: 12.5, color: 'var(--muted)' }}>
                  {t3.protocol} · seq={t3.seq_len} · head_dim={t3.head_dim} · {t3.cells.filter((c) => c.status === 'open').length} / {t3.cells.length} {lang === 'zh' ? '开放认领' : 'open'}
                </div>
              </div>

              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                <div className="seg-group" role="group" aria-label="T3 GPU">
                  {(['a100_80gb', 'h200_sxm'] as const).map((g) => (
                    <button key={g} type="button" className={`seg-btn ${t3Hw === g ? 'active' : ''}`} onClick={() => setT3Hw(g)}>
                      {g === 'a100_80gb' ? 'A100-80GB' : 'H200-SXM'}
                    </button>
                  ))}
                </div>
                <div className="seg-group" role="group" aria-label={lang === 'zh' ? 'T3 吞吐假设' : 'T3 throughput assumption'}>
                  {(['lower', 'central', 'higher'] as const).map((s) => (
                    <button key={s} type="button" className={`seg-btn ${t3Scenario === s ? 'active' : ''}`} onClick={() => setT3Scenario(s)}>
                      {lang === 'zh' ? ({ lower: '保守下界', central: '中性基准', higher: '乐观上界' }[s]) : s}
                    </button>
                  ))}
                </div>
                <div className="seg-group" role="group" aria-label={lang === 'zh' ? 'T3 单位' : 'T3 unit'}>
                  <button type="button" className={`seg-btn ${t3Unit === 'days' ? 'active' : ''}`} onClick={() => setT3Unit('days')}>
                    {lang === 'zh' ? '8 卡节点日' : '8-GPU days'}
                  </button>
                  <button type="button" className={`seg-btn ${t3Unit === 'hours' ? 'active' : ''}`} onClick={() => setT3Unit('hours')}>
                    {lang === 'zh' ? '卡时 (GPU-hours)' : 'GPU-hours'}
                  </button>
                </div>
              </div>
            </div>

            <div className="two-col" style={{ alignItems: 'start' }}>
              <div>
                <div className="t3-grid">
                  {t3.cells.map((cell) => {
                    const spec = cell.planned_budgets?.[t3Hw]?.[t3Scenario];
                    const budgetStr = spec
                      ? t3Unit === 'days'
                        ? `${spec.eight_gpu_days.toFixed(2)} ${lang === 'zh' ? '天' : 'd'}`
                        : `${Math.round(spec.gpu_hours)} h`
                      : '—';
                    return (
                      <button
                        key={cell.id}
                        type="button"
                        className={`t3-cell-btn ${selectedCell?.id === cell.id ? 'active' : ''}`}
                        onClick={() => setSelectedCellId(cell.id)}
                      >
                        <div style={{ display: 'flex', justifyContent: 'space-between', gap: 4 }}>
                          <strong className="mono" style={{ fontSize: 12.5 }}>{cell.id}</strong>
                          <span className="status-badge open" style={{ padding: '1px 6px', fontSize: 10.5 }}>{cell.status}</span>
                        </div>
                        <span className="mono" style={{ fontSize: 11.5, color: 'var(--muted)' }}>
                          w={cell.width} · L={cell.depth}
                        </span>
                        <span className="mono nowrap-num" style={{ fontSize: 12, fontWeight: 650, color: 'var(--ink-strong)' }}>
                          {budgetStr}
                        </span>
                      </button>
                    );
                  })}
                </div>
                <div className="scope-banner">
                  <strong>{lang === 'zh' ? '16 单元总预算：' : 'Sweep total (16 cells):'}</strong>{' '}
                  <span className="mono nowrap-num">
                    {t3Unit === 'days'
                      ? `${totalT3Value.toFixed(1)} × ${lang === 'zh' ? '8 卡节点日' : '8-GPU node-days'}`
                      : `${Math.round(totalT3Value).toLocaleString()} ${lang === 'zh' ? 'GPU 卡时' : 'GPU-hours'}`}
                  </span>{' '}
                  · {t3.budget_scope}
                </div>
              </div>

              {selectedCell && (
                <aside className="card" style={{ background: 'var(--surface-tint)', padding: 16 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                    <div>
                      <span className="status-badge open">{selectedCell.status}</span>
                      <h3 className="mono" style={{ margin: '6px 0 0', fontSize: 16 }}>{selectedCell.id}</h3>
                    </div>
                    <button
                      type="button"
                      className="btn-primary"
                      onClick={() => onNavigateContribute(selectedCell.id)}
                    >
                      {lang === 'zh' ? '认领此格子' : 'Claim cell'} →
                    </button>
                  </div>
                  <div className="kv-grid" style={{ marginBottom: 12 }}>
                    <div className="kv-item">
                      <span>{lang === 'zh' ? '家族 / 深度' : 'Family / Depth'}</span>
                      <strong className="mono">{selectedCell.family} · {selectedCell.depth_label}</strong>
                    </div>
                    <div className="kv-item">
                      <span>{lang === 'zh' ? '宽度 / 头维度' : 'Width / Head dim'}</span>
                      <strong className="mono">{selectedCell.width} / {selectedCell.head_dim}</strong>
                    </div>
                    <div className="kv-item">
                      <span>{lang === 'zh' ? '单卡有效算力 (TFLOP/s)' : 'Effective TFLOP/s'}</span>
                      <strong className="mono">{selectedBudget?.effective_tflops_per_gpu ?? '—'}</strong>
                    </div>
                    <div className="kv-item">
                      <span>{lang === 'zh' ? (t3Unit === 'days' ? '预计 8 卡节点日' : '预计卡时') : `Estimated ${t3Unit === 'days' ? '8-GPU days' : 'GPU-hours'}`}</span>
                      <strong className="mono nowrap-num">
                        {selectedBudget
                          ? t3Unit === 'days'
                            ? `${selectedBudget.eight_gpu_days.toFixed(2)} ${lang === 'zh' ? '天' : 'd'}`
                            : `${Math.round(selectedBudget.gpu_hours)} h`
                          : '—'}
                      </strong>
                    </div>
                  </div>
                  <div className="mono" style={{ fontSize: 11.5, color: 'var(--muted)' }}>
                    protocol_fingerprint: #{t3.protocol_fingerprint.slice(0, 14)}
                  </div>
                </aside>
              )}
            </div>
          </div>

</div>
);
}
