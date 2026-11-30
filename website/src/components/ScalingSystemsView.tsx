import React, { useEffect, useMemo, useState } from 'react';
import type {
  ConfigSummary,
  KvWallBlock,
  KvWallPoint,
  Lang,
  MuPData,
  MuPWidthRow,
  PresetRecord,
  ScalingModel,
  SystemsData,
  T3ScalingManifest,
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
  scalingScope?: string;
  mup: MuPData;
  systems: SystemsData;
  t3: T3ScalingManifest;
  presets: PresetRecord[];
  composerPreset: PresetRecord | null;
  initialSubTab?: 't3' | 'systems' | 'composer';
  lang: Lang;
  onNavigateContribute: (cellId?: string) => void;
}

type SubTab = 't3' | 'systems' | 'composer';

const KV_COLORS = [
  'var(--kv-0)',
  'var(--kv-1)',
  'var(--kv-2)',
  'var(--kv-3)',
  'var(--kv-4)',
  'var(--kv-5)',
  'var(--kv-6)',
  'var(--kv-7)',
  'var(--kv-8)',
  'var(--kv-9)',
  'var(--kv-10)',
  'var(--kv-11)',
];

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

const ROADMAP = [
  ['T3', '10²⁰ FLOPs · Size sweep', 'Open cells'],
  ['T4', '10²¹ FLOPs · Refine fit', 'Planned'],
  ['T5', '10²² FLOPs · Forecast test', 'Planned'],
  ['C200', 'Held-out blind target', 'Reserved'],
] as const;

const CORE_MIXERS = [
  'gqa', 'mha', 'mqa', 'mla', 'yoco', 'yoco_pp', 'swa',
  'gdn', 'gdn2', 'stable_gdn2', 'kda', 'deltanet', 'deltaproduct',
  'gla', 'gsa', 'retnet', 'hgrn2', 'mamba2', 'mamba3', 'rwkv7',
  'titans', 'ttt_linear', 'ttt_mlp', 'lact', 'comba', 'mesanet',
  'path', 'rodimus', 'mom', 'ham', 'cyfa', 'kla', 'eda', 'lightning', 'mlstm',
  'dsa', 'qsa', 'nsa', 'seer', 'moba', 'hysparse2',
  'hybrid_3_1', 'hybrid_kda_mla',
];

const CORE_RESIDUALS = [
  'prenorm', 'simple_hc', 'hc', 'mhc', 'mhc_lite', 'go_mhc', 'xhc',
  'attnres', 'block_attnres', 'lr_attnres', 'mhar', 'msar',
  'moda', 'ngpt', 'unet_skip', 'whitematter',
];

const CORE_FFN_MODES = ['swiglu', 'conv_swiglu', 'relu2', 'moe', 'latent_moe'];
const CORE_LOOP_MODES = [
  'none', 'prc', 'foil', 'fixed_recursive', 'ouro', 'huginn',
  'deeploop', 'discoloop', 'mor', 'ut_act', 'circle', 'loopformer', 'yoco_u',
];
const CORE_MEMORY_AUGS = ['none', 'engram', 'oe', 'pkm', 'xgram'];
const CORE_MOE_ROUTER_MODES = ['shared', 'per_step', 'step_conditioned'];

export const ScalingSystemsView: React.FC<ScalingSystemsViewProps> = ({
  scaling,
  scalingScope,
  mup,
  systems,
  t3,
  presets,
  composerPreset,
  initialSubTab,
  lang,
  onNavigateContribute,
}) => {
  const [subTab, setSubTab] = useState<SubTab>(initialSubTab ?? (composerPreset ? 'composer' : 't3'));

  useEffect(() => {
    if (initialSubTab) setSubTab(initialSubTab);
  }, [initialSubTab]);

  useEffect(() => {
    if (composerPreset) {
      setCfg({ ...DEFAULT_CFG, ...composerPreset.config_summary });
      setSelectedPresetName(composerPreset.name);
      setSubTab('composer');
    }
  }, [composerPreset]);

  // T3 state
  const [t3Hw, setT3Hw] = useState<'a100_80gb' | 'h200_sxm'>('h200_sxm');
  const [t3Scenario, setT3Scenario] = useState<'lower' | 'central' | 'higher'>('central');
  const [t3Unit, setT3Unit] = useState<'days' | 'hours'>('days');
  const [selectedCellId, setSelectedCellId] = useState(t3.cells[0]?.id ?? 'dense_L16');

  // Systems state: ALL 10 GPUs unlocked for Roofline!
  const allHwKeys = useMemo(
    () => Array.from(new Set((systems.roofline ?? []).map((r) => r.hw_id))),
    [systems.roofline],
  );
  const prefillHwKeys = useMemo(
    () => Object.keys(systems.prefill_crossover ?? {}),
    [systems.prefill_crossover],
  );
  const [hwId, setHwId] = useState<string>(allHwKeys.includes('h100_sxm') ? 'h100_sxm' : allHwKeys[0] ?? 'h100_sxm');
  const [kvTarget, setKvTarget] = useState<'b200' | 'h100'>('b200');
  const [specModeFilter, setSpecModeFilter] = useState<'all' | 'dense' | 'moe'>('all');
  const [specBatchFilter, setSpecBatchFilter] = useState<string>('all');

  // Composer state
  const [cfg, setCfg] = useState<Partial<ConfigSummary> & { seq_len: number; loop_repeats: number }>(() =>
    composerPreset ? { ...DEFAULT_CFG, ...composerPreset.config_summary } : DEFAULT_CFG,
  );
  const [selectedPresetName, setSelectedPresetName] = useState<string>(
    composerPreset?.name ?? presets[0]?.name ?? 'dense_gqa',
  );
  const estimate = useMemo(() => estimateArchitectureCost(cfg), [cfg]);

  // Dynamic options so ALL 143 presets appear cleanly in Composer dropdowns
  const mixerOptions = useMemo(
    () => Array.from(new Set([...CORE_MIXERS, cfg.mixer ?? 'gqa'])),
    [cfg.mixer],
  );
  const residualOptions = useMemo(
    () => Array.from(new Set([...CORE_RESIDUALS, cfg.residual ?? 'prenorm'])),
    [cfg.residual],
  );
  const ffnOptions = useMemo(
    () => Array.from(new Set([...CORE_FFN_MODES, cfg.ffn ?? 'swiglu'])),
    [cfg.ffn],
  );
  const loopOptions = useMemo(
    () => Array.from(new Set([...CORE_LOOP_MODES, cfg.loop_mode ?? 'none'])),
    [cfg.loop_mode],
  );
  const memoryOptions = useMemo(
    () => Array.from(new Set([...CORE_MEMORY_AUGS, cfg.memory_aug ?? 'none'])),
    [cfg.memory_aug],
  );
  const widthLayerValue = `${cfg.d_model ?? 768}|${cfg.n_layers ?? 12}`;
  const widthLayerOptions = useMemo(
    () =>
      Array.from(
        new Set([
          '32|4',
          '128|4',
          '512|12',
          '768|12',
          '1024|24',
          '2048|28',
          widthLayerValue,
        ]),
      ),
    [widthLayerValue],
  );

  // Scaling SVG
  const allRungs = scaling.flatMap((m) => m.rungs.map((r) => ({ preset: m.preset, ...r })));
  const minN = allRungs.length ? Math.max(1, Math.min(...allRungs.map((r) => r.N))) : 1e5;
  const maxN = allRungs.length ? Math.max(minN * 2, Math.max(...allRungs.map((r) => r.N))) : 1e7;
  const minL = allRungs.length ? Math.min(...allRungs.map((r) => r.loss)) : 4;
  const maxL = allRungs.length ? Math.max(...allRungs.map((r) => r.loss)) : 6;
  const sw = 520;
  const sh = 246;
  const spad = { l: 58, r: 24, t: 18, b: 38 };
  const sMapX = (N: number) =>
    spad.l +
    ((Math.log10(Math.max(1, N)) - Math.log10(minN)) / Math.max(1e-6, Math.log10(maxN) - Math.log10(minN))) *
      (sw - spad.l - spad.r);
  const sMapY = (loss: number) =>
    sh - spad.b - ((loss - minL) / Math.max(1e-6, maxL - minL)) * (sh - spad.t - spad.b);

  // KV Wall Block selector (ALL 12 curves unlocked!)
  const activeKvBlock: KvWallBlock =
    kvTarget === 'h100' && systems.kv_wall_7b_h100 ? systems.kv_wall_7b_h100 : systems.kv_wall;
  const seqLens = activeKvBlock?.seq_lens ?? [];
  const kvKeys = Object.keys(activeKvBlock?.curves ?? {});
  const kvMax = Math.max(1, ...kvKeys.flatMap((k) => (activeKvBlock.curves[k] ?? []).map(kvPointGb)));
  const kvMinLog = Math.log10(Math.max(512, seqLens[0] ?? 1024));
  const kvMaxLog = Math.log10(Math.max(1024, seqLens[seqLens.length - 1] ?? 1048576));
  const kvMapX = (seqLen: number, idx: number) =>
    seqLen > 0
      ? spad.l + ((Math.log10(seqLen) - kvMinLog) / Math.max(1e-6, kvMaxLog - kvMinLog)) * (sw - spad.l - spad.r)
      : spad.l + (idx / Math.max(1, seqLens.length - 1)) * (sw - spad.l - spad.r);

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

  const spWidths = (mup.parameterizations?.SP?.widths ?? []).filter(
    (w): w is MuPWidthRow => typeof w === 'object' && w !== null && 'width' in w,
  );
  const mupWidths = (mup.parameterizations?.muP?.widths ?? []).filter(
    (w): w is MuPWidthRow => typeof w === 'object' && w !== null && 'width' in w,
  );

  const selectedCell = t3.cells.find((c) => c.id === selectedCellId) ?? t3.cells[0];
  const selectedBudget = selectedCell?.planned_budgets?.[t3Hw]?.[t3Scenario];
  const totalT3Value = t3.cells.reduce((acc, cell) => {
    const spec = cell.planned_budgets?.[t3Hw]?.[t3Scenario];
    return acc + (spec ? (t3Unit === 'days' ? spec.eight_gpu_days : spec.gpu_hours) : 0);
  }, 0);

  const handlePresetLoad = (name: string) => {
    setSelectedPresetName(name);
    const found = presets.find((p) => p.name === name);
    if (found) {
      const effectiveMixer = name.includes('hybrid_kda_mla')
        ? 'hybrid_kda_mla'
        : name.includes('hybrid')
          ? 'hybrid_3_1'
          : found.config_summary.mixer;
      const cs = found.config_summary;
      const defaultRepeats =
        typeof cs.loop_repeats === 'number' && cs.loop_repeats > 0
          ? cs.loop_repeats
          : name === 'loop_urm' || name === 'loop_urm_moe'
            ? 4
            : 2;
      setCfg((prev) => ({
        ...prev,
        ...cs,
        mixer: effectiveMixer,
        loop_repeats: defaultRepeats,
        loop_share_global_kv: Boolean(cs.loop_share_global_kv),
        moe_loop_router_mode: cs.moe_loop_router_mode ?? 'shared',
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

        <div className="seg-group" role="tablist" aria-label="Scaling and systems view">
          <button
            type="button"
            role="tab"
            aria-selected={subTab === 't3'}
            className={`seg-btn ${subTab === 't3' ? 'active' : ''}`}
            onClick={() => setSubTab('t3')}
          >
            {t(lang, 'subScalingMup')}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={subTab === 'systems'}
            className={`seg-btn ${subTab === 'systems' ? 'active' : ''}`}
            onClick={() => setSubTab('systems')}
          >
            {t(lang, 'subSystemsRoofline')}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={subTab === 'composer'}
            className={`seg-btn ${subTab === 'composer' ? 'active' : ''}`}
            onClick={() => setSubTab('composer')}
          >
            {t(lang, 'subComposer')}
          </button>
        </div>
      </div>

      {/* SUB-TAB 1: T3 16-Cell Planner + T0 Scaling & μP */}
      {subTab === 't3' && (
        <div style={{ display: 'grid', gap: 18 }}>
          <div className="t3-roadmap">
            {ROADMAP.map(([stage, desc, status], i) => (
              <div key={stage} className={`t3-stage ${i === 0 ? 'active' : ''}`}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
                  <strong className="mono" style={{ fontSize: 16, color: 'var(--ink-strong)' }}>{stage}</strong>
                  <span className={`status-badge ${i === 0 ? 'open' : 'info'}`}>{status}</span>
                </div>
                <div style={{ fontSize: 12.5, color: 'var(--ink-soft)' }}>{desc}</div>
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
                  {t3.protocol} · seq={t3.seq_len} · head_dim={t3.head_dim} · {t3.cells.filter((c) => c.status === 'open').length} / {t3.cells.length} open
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
                <div className="seg-group" role="group" aria-label="T3 throughput assumption">
                  {(['lower', 'central', 'higher'] as const).map((s) => (
                    <button key={s} type="button" className={`seg-btn ${t3Scenario === s ? 'active' : ''}`} onClick={() => setT3Scenario(s)}>
                      {s}
                    </button>
                  ))}
                </div>
                <div className="seg-group" role="group" aria-label="T3 unit">
                  <button type="button" className={`seg-btn ${t3Unit === 'days' ? 'active' : ''}`} onClick={() => setT3Unit('days')}>
                    8-GPU days
                  </button>
                  <button type="button" className={`seg-btn ${t3Unit === 'hours' ? 'active' : ''}`} onClick={() => setT3Unit('hours')}>
                    GPU-hours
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
                        ? `${spec.eight_gpu_days.toFixed(2)} d`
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
                  <strong>Sweep total (16 cells):</strong>{' '}
                  <span className="mono nowrap-num">
                    {t3Unit === 'days' ? `${totalT3Value.toFixed(1)} × 8-GPU node-days` : `${Math.round(totalT3Value).toLocaleString()} GPU-hours`}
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
                      <span>Family / Depth</span>
                      <strong className="mono">{selectedCell.family} · {selectedCell.depth_label}</strong>
                    </div>
                    <div className="kv-item">
                      <span>Width / Head dim</span>
                      <strong className="mono">{selectedCell.width} / {selectedCell.head_dim}</strong>
                    </div>
                    <div className="kv-item">
                      <span>Effective TFLOP/s</span>
                      <strong className="mono">{selectedBudget?.effective_tflops_per_gpu ?? '—'}</strong>
                    </div>
                    <div className="kv-item">
                      <span>Estimated {t3Unit === 'days' ? '8-GPU days' : 'GPU-hours'}</span>
                      <strong className="mono nowrap-num">
                        {selectedBudget
                          ? t3Unit === 'days'
                            ? `${selectedBudget.eight_gpu_days.toFixed(2)} d`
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

          {/* T0 IsoWidth + μP Coordinate Check */}
          <div className="two-col">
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
                <text x={spad.l} y={sh - 8} fontSize={12} fill="var(--muted)">{fmtCount(minN)}</text>
                <text x={sw / 2} y={sh - 8} textAnchor="middle" fontSize={12} fill="var(--muted)">Parameters N (log)</text>
                <text x={sw - spad.r} y={sh - 8} textAnchor="end" fontSize={12} fill="var(--muted)">{fmtCount(maxN)}</text>
                <text x={spad.l - 8} y={spad.t + 10} textAnchor="end" fontSize={12} fill="var(--muted)">{fmtNum(maxL, 2)}</text>
                <text x={spad.l - 8} y={sh - spad.b - 4} textAnchor="end" fontSize={12} fill="var(--muted)">{fmtNum(minL, 2)}</text>
              </svg>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, marginTop: 8, fontSize: 12.5 }}>
                {scaling.map((m, idx) => (
                  <span key={m.preset} style={{ color: idx === 0 ? 'var(--blue)' : 'var(--purple)' }}>
                    ● <strong className="mono">{m.preset}</strong> R²={fmtNum(m.fit?.r2, 3)}
                  </span>
                ))}
              </div>
              {scalingScope && <div className="scope-banner">{scalingScope}</div>}
            </div>

            <div className="card">
              <h2 style={{ margin: '0 0 8px', fontSize: 16, color: 'var(--ink-strong)' }}>
                {t(lang, 'mupHeading')}
              </h2>
              <p style={{ margin: '0 0 10px', fontSize: 13, color: 'var(--ink-soft)' }}>
                {lang === 'zh'
                  ? '斜率越接近 0 表示跨宽度激活/更新尺度越稳定（对每行更平坦的一侧标绿）。'
                  : 'Slopes closer to 0 indicate scale-invariant width transfer (flatter parameterization highlighted in green).'}
              </p>
              <div className="table-wrap" style={{ marginBottom: 12 }}>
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
                          <td className={`num mono ${spFlatter ? 'delta-good' : 'delta-bad'}`}>{fmtNum(row.sp, 3)}</td>
                          <td className={`num mono ${!spFlatter ? 'delta-good' : 'delta-bad'}`}>{fmtNum(row.mup, 3)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              {spWidths.length > 0 && mupWidths.length > 0 && (
                <div className="table-wrap">
                  <table className="ed-table">
                    <thead>
                      <tr>
                        <th className="num">Width</th>
                        <th className="num">SP act_rms</th>
                        <th className="num">μP act_rms</th>
                        <th className="num">SP loss</th>
                        <th className="num">μP loss</th>
                      </tr>
                    </thead>
                    <tbody>
                      {spWidths.map((row) => {
                        const mp = mupWidths.find((x) => x.width === row.width);
                        return (
                          <tr key={row.width}>
                            <td className="num mono">{row.width}</td>
                            <td className="num mono">{fmtNum(row.act_rms, 3)}</td>
                            <td className="num mono">{fmtNum(mp?.act_rms, 3)}</td>
                            <td className="num mono">{fmtNum(row.final_loss, 3)}</td>
                            <td className="num mono">{fmtNum(mp?.final_loss, 3)}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
              {mup.scope && <div className="scope-banner">{mup.scope}</div>}
            </div>
          </div>
        </div>
      )}

      {/* SUB-TAB 2: Systems & Roofline (ALL 10 GPUs + ALL 12 KV Curves + Filtered SpecDec) */}
      {subTab === 'systems' && (
        <div style={{ display: 'grid', gap: 18 }}>
          <div className="card" style={{ padding: 14 }}>
            <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10 }}>
              <strong style={{ fontSize: 13.5, color: 'var(--ink-strong)' }}>
                {t(lang, 'hardwareLabel')} ({allHwKeys.length} targets)
              </strong>
              <div className="seg-group" role="tablist" aria-label={t(lang, 'hardwareLabel')}>
                {allHwKeys.map((k) => (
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
            {systems.scope && <div style={{ fontSize: 12, color: 'var(--muted)', marginTop: 8 }}>{systems.scope}</div>}
          </div>

          <div className="two-col">
            <div className="card">
              <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 8 }}>
                <h2 style={{ margin: 0, fontSize: 16, color: 'var(--ink-strong)' }}>
                  {t(lang, 'kvWallHeading')} ({kvKeys.length})
                </h2>
                {systems.kv_wall_7b_h100 && (
                  <div className="seg-group" role="group" aria-label="KV wall target">
                    <button type="button" className={`seg-btn ${kvTarget === 'b200' ? 'active' : ''}`} onClick={() => setKvTarget('b200')}>
                      B200 ({systems.kv_wall.model_scale})
                    </button>
                    <button type="button" className={`seg-btn ${kvTarget === 'h100' ? 'active' : ''}`} onClick={() => setKvTarget('h100')}>
                      H100 ({systems.kv_wall_7b_h100.model_scale})
                    </button>
                  </div>
                )}
              </div>

              <svg viewBox={`0 0 ${sw} ${sh}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
                <line x1={spad.l} y1={sh - spad.b} x2={sw - spad.r} y2={sh - spad.b} stroke="var(--line)" />
                <line x1={spad.l} y1={spad.t} x2={spad.l} y2={sh - spad.b} stroke="var(--line)" />
                {kvKeys.map((arch, idx) => {
                  const rawPts = activeKvBlock.curves[arch] ?? [];
                  const color = KV_COLORS[idx % KV_COLORS.length];
                  const d = rawPts
                    .map((pt, i) => {
                      const gb = kvPointGb(pt);
                      const sl = typeof pt === 'number' ? seqLens[i] ?? 0 : pt.seq_len;
                      const x = kvMapX(sl, i);
                      const y = sh - spad.b - (gb / kvMax) * (sh - spad.t - spad.b);
                      return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
                    })
                    .join(' ');
                  return <path key={arch} d={d} fill="none" stroke={color} strokeWidth={2} />;
                })}
                <text x={spad.l} y={sh - 8} fontSize={12} fill="var(--muted)">{seqLens[0] ? `${seqLens[0] / 1024}K` : ''}</text>
                <text x={sw / 2} y={sh - 8} textAnchor="middle" fontSize={12} fill="var(--muted)">Context Length (log)</text>
                <text x={sw - spad.r} y={sh - 8} textAnchor="end" fontSize={12} fill="var(--muted)">
                  {seqLens.length ? `${Math.round(seqLens[seqLens.length - 1] / 1024)}K ctx` : ''}
                </text>
                <text x={spad.l - 8} y={spad.t + 10} textAnchor="end" fontSize={12} fill="var(--muted)">{fmtNum(kvMax, 0)} GB</text>
                <text x={spad.l - 8} y={sh - spad.b - 4} textAnchor="end" fontSize={12} fill="var(--muted)">0 GB</text>
              </svg>

              <div className="constellation-legend">
                {kvKeys.map((arch, idx) => (
                  <span key={arch} className="legend-dot">
                    <i style={{ background: KV_COLORS[idx % KV_COLORS.length] }} />
                    <span className="mono">{arch}</span>
                  </span>
                ))}
              </div>
              <div className="scope-banner">{activeKvBlock.assumptions}</div>
            </div>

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
                        <td className="num mono nowrap-num">{fmtNum(r.ttft_ms, 1)} ms</td>
                        <td className="num mono nowrap-num">{fmtNum(r.tpot_ms, 2)} ms</td>
                        <td className="num mono nowrap-num">{Math.round(r.agg_tps).toLocaleString()}</td>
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
                      <th className="num">Batch</th>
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
      )}

      {/* SUB-TAB 3: Interactive 5-Axis Composer */}
      {subTab === 'composer' && (
        <div className="card">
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
                    {mixerOptions.map((m) => (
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
                    {residualOptions.map((r) => (
                      <option key={r} value={r}>{r}</option>
                    ))}
                  </select>
                </label>

                <label className="kv-item">
                  <span>FFN / MoE</span>
                  <select
                    value={cfg.ffn ?? 'swiglu'}
                    onChange={(e) => setCfg({ ...cfg, ffn: e.target.value })}
                    style={{ width: '100%', marginTop: 4, background: 'transparent', border: 0, color: 'var(--ink-strong)', fontWeight: 600 }}
                  >
                    {ffnOptions.map((val) => (
                      <option key={val} value={val}>{val}</option>
                    ))}
                  </select>
                </label>

                <label className="kv-item">
                  <span>Loop Mode</span>
                  <select
                    value={cfg.loop_mode ?? 'none'}
                    onChange={(e) => setCfg({ ...cfg, loop_mode: e.target.value })}
                    style={{ width: '100%', marginTop: 4, background: 'transparent', border: 0, color: 'var(--ink-strong)', fontWeight: 600 }}
                  >
                    {loopOptions.map((val) => (
                      <option key={val} value={val}>{val}</option>
                    ))}
                  </select>
                </label>

                <label className="kv-item">
                  <span>Memory Aug</span>
                  <select
                    value={cfg.memory_aug ?? 'none'}
                    onChange={(e) => setCfg({ ...cfg, memory_aug: e.target.value })}
                    style={{ width: '100%', marginTop: 4, background: 'transparent', border: 0, color: 'var(--ink-strong)', fontWeight: 600 }}
                  >
                    {memoryOptions.map((val) => (
                      <option key={val} value={val}>{val}</option>
                    ))}
                  </select>
                </label>

                <label className="kv-item">
                  <span>d_model / Layers</span>
                  <select
                    value={widthLayerValue}
                    onChange={(e) => handleWidthLayersChange(e.target.value)}
                    style={{ width: '100%', marginTop: 4, background: 'transparent', border: 0, color: 'var(--ink-strong)', fontWeight: 600 }}
                  >
                    {widthLayerOptions.map((wl) => {
                      const [d, L] = wl.split('|');
                      return (
                        <option key={wl} value={wl}>
                          d={d} · L={L}
                        </option>
                      );
                    })}
                  </select>
                </label>

                {(cfg.loop_mode ?? 'none') !== 'none' && (
                  <>
                    <label className="kv-item">
                      <span>Loop Repeats (R)</span>
                      <select
                        value={String(cfg.loop_repeats ?? 2)}
                        onChange={(e) => setCfg({ ...cfg, loop_repeats: Number(e.target.value) })}
                        style={{ width: '100%', marginTop: 4, background: 'transparent', border: 0, color: 'var(--ink-strong)', fontWeight: 600 }}
                      >
                        {[1, 2, 3, 4, 6, 8].map((r) => (
                          <option key={r} value={String(r)}>{r}×</option>
                        ))}
                      </select>
                    </label>

                    <label className="kv-item">
                      <span>Share Global KV</span>
                      <select
                        value={cfg.loop_share_global_kv ? 'true' : 'false'}
                        onChange={(e) => setCfg({ ...cfg, loop_share_global_kv: e.target.value === 'true' })}
                        style={{ width: '100%', marginTop: 4, background: 'transparent', border: 0, color: 'var(--ink-strong)', fontWeight: 600 }}
                      >
                        <option value="false">Unshared (R× KV)</option>
                        <option value="true">Shared (1× KV)</option>
                      </select>
                    </label>
                  </>
                )}

                {(cfg.loop_mode ?? 'none') !== 'none' && (cfg.ffn === 'moe' || cfg.ffn === 'latent_moe') && (
                  <label className="kv-item">
                    <span>MoE Loop Router</span>
                    <select
                      value={cfg.moe_loop_router_mode ?? 'shared'}
                      onChange={(e) => setCfg({ ...cfg, moe_loop_router_mode: e.target.value })}
                      style={{ width: '100%', marginTop: 4, background: 'transparent', border: 0, color: 'var(--ink-strong)', fontWeight: 600 }}
                    >
                      {CORE_MOE_ROUTER_MODES.map((rm) => (
                        <option key={rm} value={rm}>{rm}</option>
                      ))}
                    </select>
                  </label>
                )}
              </div>

              <div className="kv-item">
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5 }}>
                  <span>Sequence Length: <strong className="mono">{cfg.seq_len}</strong></span>
                  <span>Attn Kernel Share: <strong className="mono">{fmtPct(estimate.attnSharePct, 1)}</strong></span>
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
                  <span>Dense-Equiv / Eff Depth</span>
                  <strong>{fmtCount(estimate.paramsDenseEquiv)} · L={estimate.effectiveDepth}</strong>
                </div>
                <div className="kv-item">
                  <span>{t(lang, 'flopsPerTok')} (6N+Attn)</span>
                  <strong>{fmtFlops(estimate.flopsPerToken)}</strong>
                </div>
                <div className="kv-item">
                  <span>{t(lang, 'kvPerTok')} / {t(lang, 'fixedState')}</span>
                  <strong>{fmtBytes(estimate.kvOrStateBytesPerToken)} · {fmtBytes(estimate.fixedStateBytes)}</strong>
                </div>
                <div className="kv-item">
                  <span>Decode Weight Traffic · AI</span>
                  <strong>{fmtBytes(estimate.decodeWeightReadBytes)} · {fmtNum(estimate.decodeArithmeticIntensity, 1)} FLOP/B</strong>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </section>
  );
};
