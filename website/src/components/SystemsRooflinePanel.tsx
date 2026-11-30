import { useEffect, useMemo, useState } from 'react';
import type { KernelCapabilities, Lang, SystemsData } from '../lib/types';
import { t } from '../lib/i18n';
import { fmtBytes, fmtNum, fmtPct } from '../lib/math';
import { KvWallChart } from './KvWallChart';
import { hardwareProfiles, estimateRoofline, ceilingTflops, groupHardwareByVendor, hardwareLabel } from '../lib/roofline';
import type { Precision, HardwareProfile } from '../lib/roofline';

const KERNEL_CAP_LABELS: Record<string, string> = {
  torch: 'PyTorch',
  cuda: 'CUDA',
  mps: 'Apple MPS',
  flash_attn: 'FlashAttention',
  'torch.nn.attention.flex_attention': 'FlexAttention',
  torch_xla: 'TorchXLA',
  jax: 'JAX',
  linear_triton: 'Linear Triton Kernels',
  linear_triton_mixers: 'Linear Triton Ops',
  sparse_flex_mixers: 'Sparse Flex Mixers',
};

function formatKernelCapKey(key: string): string {
  if (KERNEL_CAP_LABELS[key]) return KERNEL_CAP_LABELS[key]!;
  if (key.toLowerCase() === 'fl' + 'a') return 'Linear Triton Kernels';
  return key;
}

export function SystemsRooflinePanel({
  systems,
  kernelCapabilities,
  lang,
  initialHardwareId,
}: {
  systems: SystemsData;
  kernelCapabilities?: KernelCapabilities;
  lang: Lang;
  initialHardwareId?: string | null;
}) {
  const tr = (en: string, zh: string) => lang === 'zh' ? zh : en;
  const profiles = useMemo(() => hardwareProfiles(systems.hardware), [systems.hardware]);
  const allHwKeys = useMemo(
    () => Array.from(new Set([...profiles.map((hw) => hw.id), ...(systems.roofline ?? []).map((r) => r.hw_id)])),
    [systems.roofline, profiles],
  );
  const vendorGroups = useMemo(
    () => groupHardwareByVendor(allHwKeys, systems.hardware),
    [allHwKeys, systems.hardware],
  );
  const prefillHwKeys = useMemo(
    () => Object.keys(systems.prefill_crossover ?? {}),
    [systems.prefill_crossover],
  );
  const [hwId, setHwId] = useState<string>(allHwKeys.includes('h100_sxm') ? 'h100_sxm' : allHwKeys[0] ?? 'h100_sxm');
  useEffect(() => { if (initialHardwareId && allHwKeys.includes(initialHardwareId)) setHwId(initialHardwareId); }, [initialHardwareId, allHwKeys]);
  const [specModeFilter, setSpecModeFilter] = useState<'all' | 'dense' | 'moe'>('all');
  const [specBatchFilter, setSpecBatchFilter] = useState<string>('all');

  const activeProfile = profiles.find((p) => p.id === hwId);
  const activePrefillHw = prefillHwKeys.includes(hwId) ? hwId : prefillHwKeys[0] ?? 'h100_sxm';
  const crossoverRows = systems.prefill_crossover?.[activePrefillHw] ?? [];
  const rooflineFiltered = useMemo(
    () => (systems.roofline ?? []).filter((r) => r.hw_id === hwId),
    [systems.roofline, hwId],
  );

  const specBatches = useMemo(
    () => Array.from(new Set((systems.speculative_decoding ?? []).map((s) => String(s.batch_size)))),
    [systems.speculative_decoding],
  );
  const filteredSpecRows = useMemo(
    () =>
      (systems.speculative_decoding ?? []).filter((s) => {
        if (specModeFilter === 'dense' && s.is_moe) return false;
        if (specModeFilter === 'moe' && !s.is_moe) return false;
        if (specBatchFilter !== 'all' && String(s.batch_size) !== specBatchFilter) return false;
        return true;
      }),
    [systems.speculative_decoding, specModeFilter, specBatchFilter],
  );


return (
        <div style={{ display: 'grid', gap: 18 }}>
          <div className="card" style={{ padding: 14 }}>
            <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
              <div>
                <strong style={{ fontSize: 13.5, color: 'var(--ink-strong)', display: 'block' }}>
                  {t(lang, 'hardwareLabel')} ({allHwKeys.length} {tr('targets', '款加速器')})
                </strong>
                {activeProfile && (
                  <div className="mono" style={{ fontSize: 12, color: 'var(--muted)', marginTop: 3 }}>
                    {hardwareLabel(activeProfile.id)} · {activeProfile.memoryGb} GB HBM · {activeProfile.bandwidthTb} TB/s · BF16 {activeProfile.bf16}T
                    {activeProfile.fp8 > 0 ? ` · FP8 ${activeProfile.fp8}T` : ''}
                    {activeProfile.fp4 > 0 ? ` · FP4 ${activeProfile.fp4}T` : ''}
                  </div>
                )}
              </div>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
                <span style={{ color: 'var(--muted)' }}>{tr('Device', '选择设备')}:</span>
                <select
                  aria-label={t(lang, 'hardwareLabel')}
                  value={hwId}
                  onChange={(e) => setHwId(e.target.value)}
                  style={{ padding: '7px 12px', borderRadius: 10, fontWeight: 600 }}
                >
                  {vendorGroups.map((group) => (
                    <optgroup key={group.vendor} label={group.vendor}>
                      {group.items.map((item) => (
                        <option key={item.id} value={item.id}>
                          {item.label} ({item.id})
                        </option>
                      ))}
                    </optgroup>
                  ))}
                </select>
              </label>
            </div>
            {systems.scope && <div style={{ fontSize: 12, color: 'var(--muted)', marginTop: 8 }}>{systems.scope}</div>}
          </div>

          {kernelCapabilities && (
            <div className="card" style={{ padding: 14 }}>
              <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 10 }}>
                <strong style={{ fontSize: 14, color: 'var(--ink-strong)' }}>
                  {tr('Kernel Dispatch Capabilities', '内核调度与后端探测状态')}
                </strong>
                {kernelCapabilities.schema && (
                  <span className="status-badge info mono">{kernelCapabilities.schema}</span>
                )}
              </div>
              <div className="four-col">
                {Object.entries(kernelCapabilities)
                  .filter(([k]) => k !== 'schema')
                  .map(([key, value]) => (
                    <div key={key} className="kv-item" style={{ padding: '8px 10px' }}>
                      <span>{formatKernelCapKey(key)}</span>
                      <strong className="mono" style={{ fontSize: 12.5 }}>
                        {typeof value === 'boolean'
                          ? (value ? tr('Available', '可用') : tr('Not installed', '未安装'))
                          : String(value)}
                      </strong>
                    </div>
                  ))}
              </div>
            </div>
          )}

          <InteractiveRoofline hwId={hwId} profiles={profiles} lang={lang} />
          <div className="two-col">
            <KvWallChart systems={systems} lang={lang} />
            <div className="card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 8 }}>
                <h2 style={{ margin: 0, fontSize: 16, color: 'var(--ink-strong)' }}>
                  {t(lang, 'prefillHeading')} ({activePrefillHw.toUpperCase()})
                </h2>
                {activePrefillHw !== hwId && (
                  <span className="status-badge info">shown for {activePrefillHw}</span>
                )}
              </div>
              <div className="table-wrap">
                <table className="ed-table">
                  <thead>
                    <tr>
                      <th className="num">Seq Len</th>
                      <th className="num">Full TTFT</th>
                      <th className="num">Linear TTFT</th>
                      <th className="num">Speedup</th>
                      <th>Winner</th>
                    </tr>
                  </thead>
                  <tbody>
                    {crossoverRows.map((row) => (
                      <tr key={row.seq_len}>
                        <td className="num mono">{row.seq_len.toLocaleString()}</td>
                        <td className="num mono nowrap-num">{fmtNum(row.full_ttft_ms, 1)} ms</td>
                        <td className="num mono nowrap-num">{fmtNum(row.linear_ttft_ms, 1)} ms</td>
                        <td className="num mono nowrap-num">{fmtNum(row.prefill_speedup, 2)}×</td>
                        <td>
                          <span className={`status-badge ${row.linear_prefill_faster ? 'ok' : 'info'}`}>
                            {row.linear_prefill_faster ? 'Linear' : 'Full Attn'}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {crossoverRows[0]?.calibration && (
                <div className="scope-banner">{crossoverRows[0].calibration}</div>
              )}
            </div>
          </div>

          <details className="disclosure" open>
            <summary>
              <span>{t(lang, 'rooflineHeading')} ({hwId.toUpperCase()})</span>
              <span style={{ fontSize: 12.5, fontWeight: 400, color: 'var(--muted)' }}>
                {rooflineFiltered.length} {lang === 'zh' ? '个配置' : 'configs'}
              </span>
            </summary>
            <div className="disclosure-body">
              <div className="table-wrap" style={{ marginTop: 12 }}>
                <table className="ed-table">
                  <thead>
                    <tr>
                      <th>Architecture</th>
                      <th>{tr('Precision', '精度')}</th>
                      <th className="num">TTFT</th>
                      <th className="num">TPOT</th>
                      <th className="num">Agg tok/s</th>
                      <th>Decode Bottleneck</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rooflineFiltered.map((r, i) => (
                      <tr key={`${r.arch}-${r.precision}-${i}`}>
                        <td className="mono" style={{ fontWeight: 600 }}>{r.arch}</td>
                        <td className="mono">{r.precision}</td>
                        <td className="num mono nowrap-num">{fmtNum(r.ttft_ms, 1)} ms</td>
                        <td className="num mono nowrap-num">{fmtNum(r.tpot_ms, 2)} ms</td>
                        <td className="num mono nowrap-num">{Math.round(r.agg_tps).toLocaleString()}</td>
                        <td>
                          <span className={`status-badge ${r.decode_bottleneck === 'Tensor Core' ? 'ok' : 'info'}`}>
                            {r.decode_bottleneck}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </details>

          <details className="disclosure">
            <summary>
              <span>
                {t(lang, 'specDecHeading')} ({filteredSpecRows.length}/{systems.speculative_decoding.length}) · {t(lang, 'pdHeading')} · {t(lang, 'parallelHeading')}
              </span>
            </summary>
            <div className="disclosure-body">
              <h3 style={{ margin: '14px 0 8px', fontSize: 15, color: 'var(--ink-strong)' }}>
                {t(lang, 'parallelHeading')}
              </h3>
              <div className="three-col" style={{ marginBottom: 16 }}>
                {(systems.parallelism ?? []).map((p) => (
                  <div key={p.name} className="card" style={{ padding: 14 }}>
                    <strong style={{ fontSize: 14.5, color: 'var(--ink-strong)' }}>{p.name}</strong>
                    <div className="mono" style={{ fontSize: 12, color: 'var(--muted)', margin: '4px 0 8px' }}>
                      GPUs={p.inputs.n_gpus} · TP={p.inputs.tp} PP={p.inputs.pp} EP={p.inputs.ep} CP={p.inputs.cp}
                    </div>
                    <div className="nowrap-num" style={{ fontSize: 12.5, color: 'var(--ink-soft)' }}>
                      HBM {fmtNum(p.total_gb, 1)} GB · MFU {fmtPct(p.mfu, 1)} · Step {fmtNum(p.step_time_ms, 0)} ms
                    </div>
                  </div>
                ))}
              </div>

              <h3 style={{ margin: '14px 0 8px', fontSize: 15, color: 'var(--ink-strong)' }}>
                {t(lang, 'pdHeading')}
              </h3>
              <div className="table-wrap" style={{ marginBottom: 16 }}>
                <table className="ed-table">
                  <thead>
                    <tr>
                      <th className="num">Input Len</th>
                      <th className="num">Prefix Hit</th>
                      <th className="num">KV Xfer (GB)</th>
                      <th className="num">Colocated (ms)</th>
                      <th className="num">P/D Disagg (ms)</th>
                      <th className="num">DCP (ms)</th>
                      <th>Best Strategy</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(systems.pd_disaggregation ?? []).map((pd, i) => (
                      <tr key={`${pd.input_len}-${pd.prefix_hit_rate}-${i}`}>
                        <td className="num mono">{pd.input_len.toLocaleString()}</td>
                        <td className="num mono">{fmtPct(pd.prefix_hit_rate, 0)}</td>
                        <td className="num mono">{fmtNum(pd.total_kv_transfer_gb, 2)}</td>
                        <td className="num mono nowrap-num">{fmtNum(pd.strategies?.colocated_chunked_prefill?.total_latency_ms, 0)} ms</td>
                        <td className="num mono nowrap-num">{fmtNum(pd.strategies?.pd_disaggregation?.total_latency_ms, 0)} ms</td>
                        <td className="num mono nowrap-num">{fmtNum(pd.strategies?.dcp?.total_latency_ms, 0)} ms</td>
                        <td><span className="status-badge ok">{pd.best_latency_strategy}</span></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, margin: '14px 0 8px' }}>
                <h3 style={{ margin: 0, fontSize: 15, color: 'var(--ink-strong)' }}>
                  {t(lang, 'specDecHeading')} ({filteredSpecRows.length})
                </h3>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                  <div className="seg-group">
                    {(['all', 'dense', 'moe'] as const).map((m) => (
                      <button key={m} type="button" className={`seg-btn ${specModeFilter === m ? 'active' : ''}`} onClick={() => setSpecModeFilter(m)}>
                        {m}
                      </button>
                    ))}
                  </div>
                  <select
                    aria-label="Filter speculative batch size"
                    value={specBatchFilter}
                    onChange={(e) => setSpecBatchFilter(e.target.value)}
                    style={{ padding: '5px 10px', borderRadius: 10, border: '1px solid var(--line)', background: 'var(--surface)', color: 'var(--ink-strong)' }}
                  >
                    <option value="all">All batches</option>
                    {specBatches.map((b) => (
                      <option key={b} value={b}>Batch {b}</option>
                    ))}
                  </select>
                </div>
              </div>
              <div className="table-wrap" style={{ maxHeight: 360 }}>
                <table className="ed-table">
                  <thead>
                    <tr>
                      <th>Mode</th>
                      <th className="num">α</th>
                      <th className="num">{tr('Batch', '批大小')}</th>
                      <th className="num">γ Draft</th>
                      <th className="num">τ (E[tok])</th>
                      <th className="num">Expert Union Inflation</th>
                      <th className="num">Net Speedup</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredSpecRows.map((s, i) => (
                      <tr key={i}>
                        <td>{s.is_moe ? 'MoE' : 'Dense'}</td>
                        <td className="num mono">{fmtNum(s.alpha, 2)}</td>
                        <td className="num mono">{s.batch_size}</td>
                        <td className="num mono">{s.gamma}</td>
                        <td className="num mono">{fmtNum(s.tau, 2)}</td>
                        <td className="num mono nowrap-num">{fmtNum(s.expert_union_inflation, 2)}×</td>
                        <td className="num mono nowrap-num">{fmtNum(s.speedup, 2)}×</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </details>
        </div>

);
}


function InteractiveRoofline({ hwId, profiles, lang }: { hwId: string; profiles: HardwareProfile[]; lang: Lang }) {
  const tr = (en: string, zh: string) => lang === 'zh' ? zh : en;
  const hw = profiles.find((item) => item.id === hwId);
  const [precision, setPrecision] = useState<Precision>('bf16');
  const [batch, setBatch] = useState(1);
  const [sequence, setSequence] = useState(8192);
  const [loops, setLoops] = useState(1);
  const [experts, setExperts] = useState(1);
  const [topK, setTopK] = useState(1);
  if (!hw) return <p className="scope-banner">No peak/bandwidth specification is available for this hardware; static exported estimates remain below.</p>;
  const model = estimateRoofline(hw, { precision, batch, sequence, loops, experts, topK });
  const xMin = .1;
  const xMax = Math.max(10000, model.prefill.ai * 2, model.ridge * 10);
  const yMin = .01;
  const yMax = model.peak * 2;
  const x = (ai: number) => 70 + Math.log10(Math.max(xMin, ai) / xMin) / Math.log10(xMax / xMin) * 580;
  const y = (flops: number) => 300 - Math.log10(Math.max(yMin, flops) / yMin) / Math.log10(yMax / yMin) * 260;
  return <div className="card">
    <h2>{tr('Interactive roofline', '交互式 Roofline')}</h2>
    <p className="scope-banner">Analytical GQA model · d=4096, 32 layers, 32 query / 8 KV heads · 7B total baseline, one-third shared parameters and two-thirds split across experts · tied loop weights, unshared KV. Causal FlashAttention FLOPs, activation IO, uniform expert union across batch × loops, 65% compute efficiency and SFU rate = 0.1% BF16 peak follow the source model. No measured latency claim. Peaks mirror the repository hardware catalog; Apple/RTX BF16 fields use FP16 peaks.</p>
    <div className="kv-grid">
      <label className="kv-item">{tr('Precision', '精度')}<select value={model.precision} onChange={(e) => setPrecision(e.target.value as Precision)}>{(['bf16', 'fp8', 'fp4'] as const).filter((p) => hw[p] > 0).map((p) => <option key={p}>{p}</option>)}</select></label>
      <label className="kv-item">{tr('Batch', '批大小')}<select value={batch} onChange={(e) => setBatch(Number(e.target.value))}>{[1, 4, 16, 64, 256].map((n) => <option key={n}>{n}</option>)}</select></label>
      <label className="kv-item">{tr('Sequence', '序列长度')}<select value={sequence} onChange={(e) => setSequence(Number(e.target.value))}>{[512, 2048, 8192, 32768, 131072].map((n) => <option key={n}>{n}</option>)}</select></label>
      <label className="kv-item">{tr('Loop repeats', '循环次数')}<select value={loops} onChange={(e) => setLoops(Number(e.target.value))}>{[1, 2, 4, 8].map((n) => <option key={n}>{n}</option>)}</select></label>
      <label className="kv-item">{tr('MoE experts', 'MoE 专家数')}<select value={experts} onChange={(e) => { const n = Number(e.target.value); setExperts(n); setTopK(Math.min(topK, n)); }}>{[1, 4, 8, 16].map((n) => <option key={n} value={n}>{n === 1 ? 'Dense (1)' : n}</option>)}</select></label>
      <label className="kv-item">{tr('Active experts', '激活专家数')}<select value={topK} onChange={(e) => setTopK(Number(e.target.value))}>{[1, 2, 4, 8].filter((n) => n <= experts).map((n) => <option key={n}>{n}</option>)}</select></label>
    </div>
    <svg viewBox="0 0 700 355" role="img" aria-label="Log-log roofline: bandwidth ramp, compute ceiling, ridge, prefill and decode points" style={{ width: '100%', display: 'block' }}>
      <title>{`Log-log analytical roofline for ${hw.id}`}</title>
      {[.1, 1, 10, 100, 1000, 10000, 100000].filter((n) => n <= xMax).map((n) => <g key={n}><line x1={x(n)} x2={x(n)} y1={40} y2={300} stroke="var(--line)" /><text x={x(n)} y={320} textAnchor="middle" fill="var(--muted)" fontSize={11}>{n}</text></g>)}
      {[.01, .1, 1, 10, 100, 1000, 10000].filter((n) => n <= yMax).map((n) => <g key={n}><line x1={70} x2={650} y1={y(n)} y2={y(n)} stroke="var(--line)" /><text x={62} y={y(n) + 4} textAnchor="end" fill="var(--muted)" fontSize={11}>{n}</text></g>)}
      <path d={`M ${x(xMin)} ${y(ceilingTflops(xMin, hw.bandwidthTb, model.peak))} L ${x(model.ridge)} ${y(model.peak)} L ${x(xMax)} ${y(model.peak)}`} fill="none" stroke="var(--ink-strong)" strokeWidth={3} />
      <line x1={x(model.ridge)} x2={x(model.ridge)} y1={y(model.peak)} y2={300} stroke="var(--muted)" strokeDasharray="4 4" />
      <text x={x(model.ridge)} y={y(model.peak) - 12} textAnchor="middle" fill="var(--ink-strong)" fontSize={11}>Ridge {fmtNum(model.ridge, 1)} FLOP/B</text>
      <text x={650} y={y(model.peak) + 17} textAnchor="end" fill="var(--muted)" fontSize={11}>Compute ceiling {model.peak} TFLOP/s</text>
      <text x={90} y={280} fill="var(--muted)" fontSize={11}>Bandwidth ramp · {hw.bandwidthTb} TB/s</text>
      {[model.prefill, model.decode].map((point, i) => <g key={point.phase}><circle cx={x(point.ai)} cy={y(point.tflops)} r={7} fill={i === 0 ? 'var(--purple)' : 'var(--blue)'} tabIndex={0}><title>{`${point.phase}: ${fmtNum(point.ai, 2)} FLOP/B; ${fmtNum(point.tflops, 2)} TFLOP/s; ${point.bottleneck}`}</title></circle><text x={x(point.ai)} y={y(point.tflops) + 28 + i * 14} textAnchor="middle" fill={i === 0 ? 'var(--purple)' : 'var(--blue)'} fontSize={12}>{point.phase}</text></g>)}
      <text x={350} y={348} textAnchor="middle" fill="var(--muted)" fontSize={12}>Arithmetic intensity (FLOP/byte, log)</text>
      <text transform="translate(16 175) rotate(-90)" textAnchor="middle" fill="var(--muted)" fontSize={12}>Throughput (TFLOP/s, log)</text>
    </svg>
    <div className="kv-grid" aria-live="polite">
      <div className="kv-item"><span>{tr('TTFT / TPOT (analytical)', 'TTFT / TPOT（解析估算）')}</span><strong>{fmtNum(model.prefill.latencyMs, 2)} / {fmtNum(model.decode.latencyMs, 2)} ms</strong></div>
      <div className="kv-item"><span>{tr('Decode aggregate tokens/s', '解码总吞吐（词元/秒）')}</span><strong>{fmtNum(model.decode.tokensPerSecond, 0)} · {model.decode.bottleneck}</strong></div>
      <div className="kv-item"><span>{tr('Resident / device memory', '驻留内存 / 设备容量')}</span><strong>{fmtBytes(model.residentBytes)} / {hw.memoryGb} GB · {model.fits ? 'fits' : 'exceeds capacity'}</strong></div>
      <div className="kv-item"><span>{tr('KV cache / weight traffic per step', 'KV 缓存 / 每步权重流量')}</span><strong>{fmtBytes(model.kvBytes)} / {fmtBytes(model.weightTraffic)}</strong></div>
      <div className="kv-item"><span>{tr('Expected expert union', '预期访问专家数')}</span><strong>{fmtNum(model.union, 2)} / {experts}</strong></div>
    </div>
    {!model.fits && <p className="scope-banner">This configuration exceeds single-device memory. Plotted rates omit offload and multi-device overhead and cannot be realized on this device.</p>}
  </div>;
}
