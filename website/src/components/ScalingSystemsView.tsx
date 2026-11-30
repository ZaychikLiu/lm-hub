import React, { useEffect, useMemo, useState } from 'react';
import type {
  ConfigSummary,
  KvWallPoint,
  Lang,
  MuPData,
  PresetRecord,
  ScalingModel,
  SystemsData,
} from '../lib/types';
import { t } from '../lib/i18n';
import {
  estimateArchitectureCost,
  fmtBytes,
  fmtCount,
  fmtFlops,
  fmtNum,
  fmtPct,
} from '../lib/math';
import { ArchDiagram } from './ArchDiagram';

interface ScalingSystemsViewProps {
  scaling: ScalingModel[];
  mup: MuPData;
  systems: SystemsData;
  presets: PresetRecord[];
  composerPreset: PresetRecord | null;
  lang: Lang;
}

const DEFAULT_CFG: Partial<ConfigSummary> & { seq_len: number; loop_repeats: number } = {
  d_model: 768,
  n_layers: 12,
  n_heads: 12,
  n_kv_heads: 4,
  head_dim: 64,
  d_ff: 2048,
  mixer: 'gqa',
  pe: 'rope',
  residual: 'prenorm',
  norm: 'rmsnorm',
  ffn: 'swiglu',
  loop_mode: 'none',
  memory_aug: 'none',
  moe_num_experts: 8,
  moe_top_k: 2,
  chunk_size: 16,
  seq_len: 2048,
  loop_repeats: 2,
};

function kvPointGb(pt: number | KvWallPoint): number {
  if (typeof pt === 'number') return pt;
  return pt.total_gb ?? (pt.kv_gb ?? 0) + (pt.state_gb ?? 0);
}

export const ScalingSystemsView: React.FC<ScalingSystemsViewProps> = ({
  scaling,
  mup,
  systems,
  presets,
  composerPreset,
  lang,
}) => {
  const hwKeys = Object.keys(systems.prefill_crossover ?? {});
  const [hwId, setHwId] = useState<string>(hwKeys[0] ?? 'h100_sxm');
  const [cfg, setCfg] = useState<Partial<ConfigSummary> & { seq_len: number; loop_repeats: number }>(() =>
    composerPreset ? { ...DEFAULT_CFG, ...composerPreset.config_summary } : DEFAULT_CFG,
  );
  const [selectedPresetName, setSelectedPresetName] = useState<string>(
    composerPreset?.name ?? presets[0]?.name ?? 'dense_gqa',
  );

  useEffect(() => {
    if (composerPreset) {
      setCfg({ ...DEFAULT_CFG, ...composerPreset.config_summary });
      setSelectedPresetName(composerPreset.name);
    }
  }, [composerPreset]);

  const estimate = useMemo(() => estimateArchitectureCost(cfg), [cfg]);

  // Scaling SVG geometry with empty-array guard
  const allRungs = scaling.flatMap((m) => m.rungs.map((r) => ({ preset: m.preset, ...r })));
  const minN = allRungs.length ? Math.max(1, Math.min(...allRungs.map((r) => r.N))) : 1e5;
  const maxN = allRungs.length ? Math.max(minN * 2, Math.max(...allRungs.map((r) => r.N))) : 1e7;
  const minL = allRungs.length ? Math.min(...allRungs.map((r) => r.loss)) : 4;
  const maxL = allRungs.length ? Math.max(...allRungs.map((r) => r.loss)) : 6;
  const sw = 520;
  const sh = 248;
  const spad = { l: 58, r: 24, t: 18, b: 38 };
  const sMapX = (N: number) =>
    spad.l +
    ((Math.log10(Math.max(1, N)) - Math.log10(minN)) / Math.max(1e-6, Math.log10(maxN) - Math.log10(minN))) *
      (sw - spad.l - spad.r);
  const sMapY = (loss: number) =>
    sh - spad.b - ((loss - minL) / Math.max(1e-6, maxL - minL)) * (sh - spad.t - spad.b);

  // KV Wall SVG geometry (supports {seq_len, kv_gb, state_gb, total_gb} objects cleanly!)
  const seqLens = systems.kv_wall?.seq_lens ?? [];
  const kvKeys = Object.keys(systems.kv_wall?.curves ?? {}).slice(0, 7);
  const kvMax = Math.max(
    1,
    ...kvKeys.flatMap((k) => (systems.kv_wall.curves[k] ?? []).map(kvPointGb)),
  );
  const kvMinLog = Math.log10(Math.max(512, seqLens[0] ?? 1024));
  const kvMaxLog = Math.log10(Math.max(1024, seqLens[seqLens.length - 1] ?? 1048576));
  const kvMapX = (seqLen: number, idx: number) => {
    if (seqLen > 0) {
      return spad.l + ((Math.log10(seqLen) - kvMinLog) / Math.max(1e-6, kvMaxLog - kvMinLog)) * (sw - spad.l - spad.r);
    }
    return spad.l + (idx / Math.max(1, seqLens.length - 1)) * (sw - spad.l - spad.r);
  };

  const crossoverRows = systems.prefill_crossover?.[hwId] ?? [];
  const rooflineFiltered = useMemo(
    () => (systems.roofline ?? []).filter((r) => r.hw_id === hwId).slice(0, 14),
    [systems.roofline, hwId],
  );

  const mupRows = useMemo(() => {
    const normalize = (src: unknown): Array<[string, number]> => {
      if (Array.isArray(src)) {
        return src.map((x: Record<string, unknown>, i) => [
          String(x.metric ?? `m${i}`),
          Number(x.slope ?? 0),
        ]);
      }
      if (src && typeof src === 'object') {
        return Object.entries(src as Record<string, unknown>).map(([k, v]) => [k, Number(v)]);
      }
      return [];
    };
    const spMap = new Map(normalize(mup.parameterizations?.SP?.slopes));
    const mupMap = new Map(normalize(mup.parameterizations?.muP?.slopes));
    const keys = Array.from(new Set([...spMap.keys(), ...mupMap.keys()]));
    return keys.map((k) => ({ key: k, sp: spMap.get(k) ?? 0, mup: mupMap.get(k) ?? 0 }));
  }, [mup]);

  const handlePresetLoad = (name: string) => {
    setSelectedPresetName(name);
    const found = presets.find((p) => p.name === name);
    if (found) {
      const effectiveMixer = name.includes('hybrid_kda_mla')
        ? 'hybrid_kda_mla'
        : name.includes('hybrid')
          ? 'hybrid_3_1'
          : found.config_summary.mixer;
      const defaultRepeats = name === 'loop_urm' ? 4 : 2;
      setCfg((prev) => ({
        ...prev,
        ...found.config_summary,
        mixer: effectiveMixer,
        loop_repeats: defaultRepeats,
      }));
    }
  };

  const handleWidthLayersChange = (val: string) => {
    const [d, L] = val.split('|').map(Number);
    const heads = d <= 64 ? 4 : d <= 256 ? 8 : d <= 1024 ? 12 : 16;
    const kvHeads = Math.max(2, Math.floor(heads / 2));
    const hd = Math.max(8, Math.floor(d / heads));
    setCfg({
      ...cfg,
      d_model: d,
      n_layers: L,
      n_heads: heads,
      n_kv_heads: kvHeads,
      head_dim: hd,
      d_ff: Math.round((d * 8) / 3),
    });
  };

  return (
    <section className="section-block">
      <div className="section-head">
        <div>
          <div className="section-eyebrow">{t(lang, 'scaleEyebrow')}</div>
          <h1>
            {t(lang, 'scaleTitlePrefix')}
            <em>{t(lang, 'scaleTitleEm')}</em>
          </h1>
          <p className="section-desc">{t(lang, 'scaleDesc')}</p>
        </div>

        <div className="seg-group" role="tablist" aria-label={t(lang, 'hardwareLabel')}>
          {hwKeys.map((k) => (
            <button
              key={k}
              type="button"
              role="tab"
              aria-selected={hwId === k}
              className={`seg-btn ${hwId === k ? 'active' : ''}`}
              onClick={() => setHwId(k)}
            >
              {k.toUpperCase()}
            </button>
          ))}
        </div>
      </div>

      {/* Row 1: Scaling + μP Coordinate Check */}
      <div className="two-col" style={{ marginBottom: 18 }}>
        <div className="card">
          <h2 style={{ margin: '0 0 8px', fontSize: 16, color: 'var(--ink-strong)' }}>
            {t(lang, 'scalingHeading')}
          </h2>
          <svg viewBox={`0 0 ${sw} ${sh}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
            <line x1={spad.l} y1={sh - spad.b} x2={sw - spad.r} y2={sh - spad.b} stroke="var(--line)" />
            <line x1={spad.l} y1={spad.t} x2={spad.l} y2={sh - spad.b} stroke="var(--line)" />
            {scaling.map((model, idx) => {
              const stroke = idx === 0 ? 'var(--blue)' : 'var(--purple)';
              const sorted = [...model.rungs].sort((a, b) => a.N - b.N);
              const d = sorted
                .map((r, i) => `${i === 0 ? 'M' : 'L'} ${sMapX(r.N).toFixed(1)} ${sMapY(r.loss).toFixed(1)}`)
                .join(' ');
              return (
                <g key={model.preset}>
                  <path d={d} fill="none" stroke={stroke} strokeWidth={2.2} />
                  {sorted.map((r, i) => (
                    <circle key={i} cx={sMapX(r.N)} cy={sMapY(r.loss)} r={3.5} fill={stroke} />
                  ))}
                </g>
              );
            })}
            <text x={spad.l} y={sh - 8} fontSize={12} fill="var(--muted)">
              {fmtCount(minN)}
            </text>
            <text x={sw / 2} y={sh - 8} textAnchor="middle" fontSize={12} fill="var(--muted)">
              Parameters N (log)
            </text>
            <text x={sw - spad.r} y={sh - 8} textAnchor="end" fontSize={12} fill="var(--muted)">
              {fmtCount(maxN)}
            </text>
            <text x={spad.l - 8} y={spad.t + 10} textAnchor="end" fontSize={12} fill="var(--muted)">
              {fmtNum(maxL, 2)}
            </text>
            <text x={spad.l - 8} y={sh - spad.b - 4} textAnchor="end" fontSize={12} fill="var(--muted)">
              {fmtNum(minL, 2)}
            </text>
          </svg>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, marginTop: 8, fontSize: 12.5 }}>
            {scaling.map((m, idx) => (
              <span key={m.preset} style={{ color: idx === 0 ? 'var(--blue)' : 'var(--purple)' }}>
                ● <strong className="mono">{m.preset}</strong> R²={fmtNum(m.fit?.r2, 3)}
              </span>
            ))}
          </div>
          {scaling[0]?.fit?.warnings?.length ? (
            <div style={{ marginTop: 8, fontSize: 12, color: 'var(--amber)' }}>
              {lang === 'zh' ? '提示' : 'Note'}: {scaling[0].fit.warnings[0]}
            </div>
          ) : null}
        </div>

        <div className="card">
          <h2 style={{ margin: '0 0 8px', fontSize: 16, color: 'var(--ink-strong)' }}>
            {t(lang, 'mupHeading')}
          </h2>
          <p style={{ margin: '0 0 10px', fontSize: 13, color: 'var(--ink-soft)' }}>
            {lang === 'zh'
              ? '斜率越接近 0 表示跨宽度激活/更新尺度越稳定（对每行更平坦的一侧标绿）。'
              : 'Slopes closer to 0 indicate scale-invariant width transfer (flatter parameterization per row highlighted in green).'}
          </p>
          <div className="table-wrap">
            <table className="ed-table">
              <thead>
                <tr>
                  <th>Activation / Grad</th>
                  <th className="num">SP Slope</th>
                  <th className="num">μP Slope</th>
                </tr>
              </thead>
              <tbody>
                {mupRows.map((row) => {
                  const spFlatter = Math.abs(row.sp) < Math.abs(row.mup);
                  return (
                    <tr key={row.key}>
                      <td className="mono">{row.key}</td>
                      <td className={`num mono ${spFlatter ? 'delta-good' : 'delta-bad'}`}>
                        {fmtNum(row.sp, 3)}
                      </td>
                      <td className={`num mono ${!spFlatter ? 'delta-good' : 'delta-bad'}`}>
                        {fmtNum(row.mup, 3)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Row 2: Wired Systems (KV Wall + Prefill Crossover) */}
      <div className="two-col" style={{ marginBottom: 18 }}>
        <div className="card">
          <h2 style={{ margin: '0 0 8px', fontSize: 16, color: 'var(--ink-strong)' }}>
            {t(lang, 'kvWallHeading')}
          </h2>
          <svg viewBox={`0 0 ${sw} ${sh}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
            <line x1={spad.l} y1={sh - spad.b} x2={sw - spad.r} y2={sh - spad.b} stroke="var(--line)" />
            <line x1={spad.l} y1={spad.t} x2={spad.l} y2={sh - spad.b} stroke="var(--line)" />
            {kvKeys.map((arch, idx) => {
              const rawPts = systems.kv_wall.curves[arch] ?? [];
              const palette = ['#965C66', '#526B85', '#74638C', '#3F6F65', '#B56754', '#5B6296', '#926F23'];
              const color = palette[idx % palette.length];
              const d = rawPts
                .map((pt, i) => {
                  const gb = kvPointGb(pt);
                  const sl = typeof pt === 'number' ? seqLens[i] ?? 0 : pt.seq_len;
                  const x = kvMapX(sl, i);
                  const y = sh - spad.b - (gb / kvMax) * (sh - spad.t - spad.b);
                  return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
                })
                .join(' ');
              return <path key={arch} d={d} fill="none" stroke={color} strokeWidth={2.1} />;
            })}
            <text x={spad.l} y={sh - 8} fontSize={12} fill="var(--muted)">
              {seqLens[0] ? `${seqLens[0] / 1024}K` : ''}
            </text>
            <text x={sw / 2} y={sh - 8} textAnchor="middle" fontSize={12} fill="var(--muted)">
              Context Length (log)
            </text>
            <text x={sw - spad.r} y={sh - 8} textAnchor="end" fontSize={12} fill="var(--muted)">
              {seqLens.length ? `${Math.round(seqLens[seqLens.length - 1] / 1024)}K ctx` : ''}
            </text>
            <text x={spad.l - 8} y={spad.t + 10} textAnchor="end" fontSize={12} fill="var(--muted)">
              {fmtNum(kvMax, 0)} GB
            </text>
            <text x={spad.l - 8} y={sh - spad.b - 4} textAnchor="end" fontSize={12} fill="var(--muted)">
              0 GB
            </text>
          </svg>
          <div className="constellation-legend">
            {kvKeys.map((arch, idx) => {
              const palette = ['#965C66', '#526B85', '#74638C', '#3F6F65', '#B56754', '#5B6296', '#926F23'];
              return (
                <span key={arch} className="legend-dot">
                  <i style={{ background: palette[idx % palette.length] }} />
                  <span className="mono">{arch}</span>
                </span>
              );
            })}
          </div>
        </div>

        <div className="card">
          <h2 style={{ margin: '0 0 8px', fontSize: 16, color: 'var(--ink-strong)' }}>
            {t(lang, 'prefillHeading')} ({hwId.toUpperCase()})
          </h2>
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
                    <td className="num mono">{fmtNum(row.full_ttft_ms, 1)} ms</td>
                    <td className="num mono">{fmtNum(row.linear_ttft_ms, 1)} ms</td>
                    <td className="num mono">{fmtNum(row.prefill_speedup, 2)}×</td>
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
        </div>
      </div>

      {/* Row 3: Interactive 5-Axis Composer */}
      <div className="card" style={{ marginBottom: 18 }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 12, marginBottom: 14 }}>
          <h2 style={{ margin: 0, fontSize: 17, color: 'var(--ink-strong)' }}>
            {t(lang, 'composerHeading')}
          </h2>
          <label className="composer-preset-label">
            <span style={{ color: 'var(--muted)' }}>{t(lang, 'loadPresetLabel')}:</span>
            <select
              className="composer-preset-select"
              value={selectedPresetName}
              onChange={(e) => handlePresetLoad(e.target.value)}
              style={{
                padding: '6px 10px',
                borderRadius: 10,
                border: '1px solid var(--line)',
                background: 'var(--surface)',
                color: 'var(--ink-strong)',
              }}
            >
              {presets.map((p) => (
                <option key={p.name} value={p.name}>
                  {p.title} ({p.name})
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="two-col">
          <div>
            <div className="kv-grid" style={{ marginBottom: 12 }}>
              <label className="kv-item">
                <span>Sequence Mixer</span>
                <select
                  value={cfg.mixer}
                  onChange={(e) => setCfg({ ...cfg, mixer: e.target.value })}
                  style={{ width: '100%', marginTop: 4, background: 'transparent', border: 0, color: 'var(--ink-strong)', fontWeight: 600 }}
                >
                  {['gqa', 'mha', 'mla', 'swa', 'gdn', 'gdn2', 'stable_gdn2', 'kda', 'deltanet', 'gla', 'gsa', 'dsa', 'moba', 'hybrid_3_1', 'hybrid_kda_mla', 'yoco'].map((m) => (
                    <option key={m} value={m}>{m}</option>
                  ))}
                </select>
              </label>

              <label className="kv-item">
                <span>Residual Highway</span>
                <select
                  value={cfg.residual}
                  onChange={(e) => setCfg({ ...cfg, residual: e.target.value })}
                  style={{ width: '100%', marginTop: 4, background: 'transparent', border: 0, color: 'var(--ink-strong)', fontWeight: 600 }}
                >
                  {['prenorm', 'standard', 'attnres', 'block_attnres', 'hc', 'mhc', 'mhar', 'msar', 'simplehc'].map((r) => (
                    <option key={r} value={r}>{r}</option>
                  ))}
                </select>
              </label>

              <label className="kv-item">
                <span>FFN / MoE & Loop</span>
                <select
                  value={`${cfg.ffn}|${cfg.loop_mode}`}
                  onChange={(e) => {
                    const [ffn, loop_mode] = e.target.value.split('|');
                    setCfg({ ...cfg, ffn, loop_mode });
                  }}
                  style={{ width: '100%', marginTop: 4, background: 'transparent', border: 0, color: 'var(--ink-strong)', fontWeight: 600 }}
                >
                  <option value="swiglu|none">Dense SwiGLU (1×)</option>
                  <option value="conv_swiglu|none">ConvSwiGLU (1×)</option>
                  <option value="relu2|none">Dense ReLU² (1×)</option>
                  <option value="moe|none">MoE 8e/2a (1×)</option>
                  <option value="latent_moe|none">Latent MoE (1×)</option>
                  <option value="conv_swiglu|fixed_recursive">URM ConvSwiGLU + TBPTL (4×)</option>
                  <option value="swiglu|ouro">Ouro Multi-Exit (2× Loop)</option>
                  <option value="swiglu|prc">Huginn P-R-C (2× Loop)</option>
                  <option value="swiglu|deeploop">DeepLoop (2× Loop)</option>
                  <option value="swiglu|mor">MoR Router (2× Loop)</option>
                </select>
              </label>

              <label className="kv-item">
                <span>d_model / Layers</span>
                <select
                  value={`${cfg.d_model}|${cfg.n_layers}`}
                  onChange={(e) => handleWidthLayersChange(e.target.value)}
                  style={{ width: '100%', marginTop: 4, background: 'transparent', border: 0, color: 'var(--ink-strong)', fontWeight: 600 }}
                >
                  <option value="32|4">d=32 · L=4 (Micro Suite)</option>
                  <option value="128|4">d=128 · L=4 (Dev)</option>
                  <option value="512|12">d=512 · L=12 (Small)</option>
                  <option value="768|12">d=768 · L=12 (Base)</option>
                  <option value="1024|24">d=1024 · L=24 (Medium)</option>
                  <option value="2048|28">d=2048 · L=28 (Large)</option>
                </select>
              </label>
            </div>

            <div className="kv-item">
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5 }}>
                <span>Sequence Length: <strong>{cfg.seq_len}</strong></span>
                <span>Attn Kernel Share: <strong>{fmtPct(estimate.attnSharePct, 1)}</strong></span>
              </div>
              <input
                type="range"
                min={512}
                max={32768}
                step={512}
                value={cfg.seq_len}
                onChange={(e) => setCfg({ ...cfg, seq_len: Number(e.target.value) })}
                style={{ width: '100%', marginTop: 6, accentColor: 'var(--blue)' }}
              />
            </div>
          </div>

          <div>
            <ArchDiagram config={cfg} accent="var(--blue)" />
            <div className="kv-grid" style={{ marginTop: 10 }}>
              <div className="kv-item">
                <span>{t(lang, 'paramsTotal')} / {t(lang, 'paramsActive')}</span>
                <strong>{fmtCount(estimate.paramsTotal)} · {fmtCount(estimate.paramsActive)}</strong>
              </div>
              <div className="kv-item">
                <span>{t(lang, 'flopsPerTok')} (6N+Attn)</span>
                <strong>{fmtFlops(estimate.flopsPerToken)}</strong>
              </div>
              <div className="kv-item">
                <span>{t(lang, 'kvPerTok')}</span>
                <strong>{fmtBytes(estimate.kvOrStateBytesPerToken)}</strong>
              </div>
              <div className="kv-item">
                <span>{t(lang, 'fixedState')}</span>
                <strong>{fmtBytes(estimate.fixedStateBytes)}</strong>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Disclosure 1: Hardware Roofline */}
      <details className="disclosure">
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
                  <th>Precision</th>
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
                    <td className="num mono">{fmtNum(r.ttft_ms, 1)} ms</td>
                    <td className="num mono">{fmtNum(r.tpot_ms, 2)} ms</td>
                    <td className="num mono">{Math.round(r.agg_tps).toLocaleString()}</td>
                    <td>
                      <span className={`status-badge ${r.decode_bottleneck === 'compute' ? 'ok' : 'info'}`}>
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

      {/* Disclosure 2: Speculative Decoding, P/D Disaggregation & 3D+ Parallelism */}
      <details className="disclosure">
        <summary>
          <span>
            {t(lang, 'specDecHeading')} · {t(lang, 'pdHeading')} · {t(lang, 'parallelHeading')}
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
                <div style={{ fontSize: 12.5, color: 'var(--ink-soft)' }}>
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
                    <td className="num mono">{fmtNum(pd.strategies?.colocated_chunked_prefill?.total_latency_ms, 0)}</td>
                    <td className="num mono">{fmtNum(pd.strategies?.pd_disaggregation?.total_latency_ms, 0)}</td>
                    <td className="num mono">{fmtNum(pd.strategies?.dcp?.total_latency_ms, 0)}</td>
                    <td>
                      <span className="status-badge ok">{pd.best_latency_strategy}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <h3 style={{ margin: '14px 0 8px', fontSize: 15, color: 'var(--ink-strong)' }}>
            {t(lang, 'specDecHeading')}
          </h3>
          <div className="table-wrap">
            <table className="ed-table">
              <thead>
                <tr>
                  <th>Mode</th>
                  <th className="num">α</th>
                  <th className="num">Batch</th>
                  <th className="num">γ Draft</th>
                  <th className="num">τ (E[tok])</th>
                  <th className="num">Expert Union Inflation</th>
                  <th className="num">Net Speedup</th>
                </tr>
              </thead>
              <tbody>
                {(systems.speculative_decoding ?? []).slice(0, 24).map((s, i) => (
                  <tr key={i}>
                    <td>{s.is_moe ? 'MoE' : 'Dense'}</td>
                    <td className="num mono">{fmtNum(s.alpha, 2)}</td>
                    <td className="num mono">{s.batch_size}</td>
                    <td className="num mono">{s.gamma}</td>
                    <td className="num mono">{fmtNum(s.tau, 2)}</td>
                    <td className="num mono">{fmtNum(s.expert_union_inflation, 2)}×</td>
                    <td className="num mono">{fmtNum(s.speedup, 2)}×</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </details>
    </section>
  );
};
