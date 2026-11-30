import { useEffect, useMemo, useState } from 'react';
import type { ConfigSummary, Lang, PresetRecord } from '../lib/types';
import { t } from '../lib/i18n';
import { estimateArchitectureCost, fmtBytes, fmtCount, fmtFlops, fmtNum, fmtPct } from '../lib/math';
import { createPresetConfig } from '../lib/composerConfig';
import { ArchDiagram } from './ArchDiagram';
const DEFAULT_CFG: Partial<ConfigSummary> & { seq_len: number; loop_repeats: number; moe_balance?: string } = {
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
  moe_balance: 'aux_loss',
};

// Canonical options from lmhub/models/config.py, plus supported hybrid cost models.
const CORE_MIXERS = ["deltaformer", "hymba", "tpa", "mha", "gqa", "mqa", "swa", "mla", "gva", "yoco", "yoco_pp", "fox", "inkling_rel", "wall_attn", "multimax", "lfm2_conv", "hysparse2", "retnet", "gla", "deltanet", "gdn", "kda", "gdn2", "stable_gdn2", "mamba2", "mamba3", "rwkv7", "hgrn2", "deltaproduct", "path", "mesanet", "log_linear", "elu_linear", "elu_norm", "elu_qknorm", "gsa", "nsa", "moba", "dsa", "qsa", "seer", "ttt_linear", "ttt_mlp", "titans", "lact", "fix", "mom", "comba", "rodimus", "ham", "cobs", "entmax_attn", "gau_relu2", "row_l2_attn", "mova", "kv_mirror", "cyfa", "gsa2", "kla", "eda", "lightning", "nha", "csa2", "ksa", "orthros", "maglev", "mlstm", "hybrid_3_1", "hybrid_kda_mla"];

// Canonical options from lmhub/models/config.py, plus supported hybrid cost models.
const CORE_RESIDUALS = ["denseformer", "laurel", "prenorm", "postnorm", "deepnorm", "perinorm", "value_residual", "hc", "mhc", "mhc_lite", "go_mhc", "ihc", "simple_hc", "xhc", "attnres", "block_attnres", "moda", "msar", "dual_stream_norm", "ngpt", "post_ln_revival", "unet_skip", "mhar", "lr_attnres", "whitematter", "sandwich", "ddl"];

// Canonical options from lmhub/models/config.py, plus supported hybrid cost models.
const CORE_FFN_MODES = ["swiglu", "conv_swiglu", "relu2", "moe", "latent_moe"];
// Canonical options from lmhub/models/config.py, plus supported hybrid cost models.
const CORE_LOOP_MODES = ["none", "abcabc", "aabbcc", "prc", "ouro", "mor", "deeploop", "shift1_fbt", "ut_act", "loopformer", "circle", "benice", "yoco_u", "plt", "discoloop", "foil", "huginn", "fixed_recursive", "fbt_shortcut", "deq"];
// Canonical options from lmhub/models/config.py, plus supported hybrid cost models.
const CORE_MEMORY_AUGS = ["none", "engram", "xgram", "memory_attn", "pkm", "ple_stem", "cartridge", "oe"];
const CORE_MOE_ROUTER_MODES = ['shared', 'per_step', 'step_conditioned'];


export function FiveAxisComposer({ presets, composerPreset, lang }: { presets: PresetRecord[]; composerPreset: PresetRecord | null; lang: Lang }) {
  // Composer state
  const [cfg, setCfg] = useState<Partial<ConfigSummary> & { seq_len: number; loop_repeats: number; moe_balance?: string }>(() =>
    composerPreset ? { ...DEFAULT_CFG, ...composerPreset.config_summary } : DEFAULT_CFG,
  );
  const [selectedPresetName, setSelectedPresetName] = useState<string>(
    composerPreset?.name ?? presets[0]?.name ?? 'dense_gqa',
  );
  const estimate = useMemo(() => estimateArchitectureCost(cfg), [cfg]);

  // Preserve all supplied presets and canonical architecture options.
  const mixerOptions = useMemo(
    () => Array.from(new Set([...CORE_MIXERS, ...presets.map((p) => p.config_summary.mixer).filter((v): v is string => typeof v === 'string'), cfg.mixer ?? 'gqa'])),
    [cfg.mixer, presets],
  );
  const residualOptions = useMemo(
    () => Array.from(new Set([...CORE_RESIDUALS, ...presets.map((p) => p.config_summary.residual).filter((v): v is string => typeof v === 'string'), cfg.residual ?? 'prenorm'])),
    [cfg.residual, presets],
  );
  const ffnOptions = useMemo(
    () => Array.from(new Set([...CORE_FFN_MODES, ...presets.map((p) => p.config_summary.ffn).filter((v): v is string => typeof v === 'string'), cfg.ffn ?? 'swiglu'])),
    [cfg.ffn, presets],
  );
  const loopOptions = useMemo(
    () => Array.from(new Set([...CORE_LOOP_MODES, ...presets.map((p) => p.config_summary.loop_mode).filter((v): v is string => typeof v === 'string'), cfg.loop_mode ?? 'none'])),
    [cfg.loop_mode, presets],
  );
  const memoryOptions = useMemo(
    () => Array.from(new Set([...CORE_MEMORY_AUGS, ...presets.map((p) => p.config_summary.memory_aug).filter((v): v is string => typeof v === 'string'), cfg.memory_aug ?? 'none'])),
    [cfg.memory_aug, presets],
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
          ...presets.map((p) => `${p.config_summary.d_model}|${p.config_summary.n_layers}`),
          widthLayerValue,
        ]),
      ),
    [widthLayerValue, presets],
  );

  const handlePresetLoad = (name: string) => {
    setSelectedPresetName(name);
    const found = presets.find((p) => p.name === name);
    if (found) {
      setCfg(createPresetConfig(found, DEFAULT_CFG));
    }
  };

  const handleWidthLayersChange = (val: string) => {
    const [d = 768, L = 12] = val.split('|').map(Number);
    const heads = [16, 12, 8, 4, 2, 1].find((n) => d % n === 0 && d / n >= 8) ?? 1;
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


  useEffect(() => { const initial = composerPreset ?? presets[0]; if (initial) handlePresetLoad(initial.name); }, [composerPreset, presets]);

return (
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
                {(cfg.ffn === 'moe' || cfg.ffn === 'latent_moe') && <label className="kv-item"><span>{lang === 'zh' ? 'MoE 路由平衡' : 'MoE routing balance'}</span><select value={cfg.moe_balance ?? 'aux_loss'} onChange={(e) => setCfg({ ...cfg, moe_balance: e.target.value })}>{Array.from(new Set(['relu_routing', 'aux_loss', 'aux_free', 'quantile', 'mqb', 'hash', 'expert_choice', 'zero_expert_top_p', ...presets.map((preset) => preset.config_summary.moe_balance).filter((v): v is string => !!v)])).map((mode) => <option key={mode}>{mode}</option>)}</select></label>}
                {(['pe', 'norm'] as const).map((axis) => <label className="kv-item" key={axis}>
                  <span>{axis === 'pe' ? (lang === 'zh' ? '位置编码' : 'Position Encoding') : (lang === 'zh' ? '归一化' : 'Normalization')}</span>
                  <select value={cfg[axis]} onChange={(e) => setCfg({ ...cfg, [axis]: e.target.value })}>
                    {Array.from(new Set([cfg[axis] ?? '', ...(axis === 'pe' ? ["rope", "partial_rope", "yarn", "nope", "fope", "alibi", "grape", "drope", "rope_2d"] : ["rmsnorm", "zero_centered_rmsnorm", "gated_norm", "dyt", "layernorm", "param_free_rmsnorm", "seednorm", "avnorm", "derf"]), ...presets.map((p) => p.config_summary[axis])])).filter(Boolean).map((value) => <option key={value} value={value}>{value}</option>)}
                  </select>
                </label>)}
                <label className="kv-item">
                  <span>{lang === 'zh' ? '序列混合器' : 'Sequence Mixer'}</span>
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
                  <span>{lang === 'zh' ? '残差通路' : 'Residual Highway'}</span>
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
                  <span>{lang === 'zh' ? '前馈 / MoE' : 'FFN / MoE'}</span>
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
                  <span>{lang === 'zh' ? '循环模式' : 'Loop Mode'}</span>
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
                  <span>{lang === 'zh' ? '记忆增强' : 'Memory Aug'}</span>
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
                  <span>{lang === 'zh' ? '宽度 / 层数' : 'd_model / Layers'}</span>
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
                      <span>{lang === 'zh' ? '循环次数 (R)' : 'Loop Repeats (R)'}</span>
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
                      <span>{lang === 'zh' ? '跨循环共享 KV' : 'Share Global KV'}</span>
                      <select
                        value={cfg.loop_share_global_kv ? 'true' : 'false'}
                        onChange={(e) => setCfg({ ...cfg, loop_share_global_kv: e.target.value === 'true' })}
                        style={{ width: '100%', marginTop: 4, background: 'transparent', border: 0, color: 'var(--ink-strong)', fontWeight: 600 }}
                      >
                        <option value="false">{lang === 'zh' ? '不共享 (R× KV)' : 'Unshared (R× KV)'}</option>
                        <option value="true">{lang === 'zh' ? '共享 (1× KV)' : 'Shared (1× KV)'}</option>
                      </select>
                    </label>
                  </>
                )}

                {(cfg.loop_mode ?? 'none') !== 'none' && (cfg.ffn === 'moe' || cfg.ffn === 'latent_moe') && (
                  <label className="kv-item">
                    <span>{lang === 'zh' ? '循环 MoE 路由' : 'MoE Loop Router'}</span>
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
                  <span>{lang === 'zh' ? '序列长度' : 'Sequence Length'}: <strong className="mono">{cfg.seq_len}</strong></span>
                  <span>{lang === 'zh' ? '注意力核占比' : 'Attn Kernel Share'}: <strong className="mono">{fmtPct(estimate.attnSharePct, 1)}</strong></span>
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

);
}
