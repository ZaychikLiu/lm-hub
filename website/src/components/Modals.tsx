import React, { useState } from 'react';
import { DialogShell } from './DialogShell';
import { docsUrl } from '../lib/routes';
import type { ArenaCard, BenchmarkData, IsoFlopRow, Lang, PresetRecord, ResearchAtlas, Theme } from '../lib/types';
import { configLabel, familyLabel, t } from '../lib/i18n';
import { toneForFamily } from '../lib/palette';
import { fmtBytes, fmtCount, fmtFlops, fmtNum, fmtPct } from '../lib/math';
import { HARDWARE } from '../lib/roofline';
import {
  evalModeBadgeTone,
  extractMds6Scores,
  extractNoiseFloor,
  extractProbeScore,
  extractSeedStd,
  formatFairnessReason,
  MDS6_AXES,
  resolveFairnessDisplay,
} from '../lib/tracks';
import { ArchDiagram } from './ArchDiagram';

const FairnessMds6Card: React.FC<{ run: IsoFlopRow; lang: Lang }> = ({ run, lang }) => {
  const fair = resolveFairnessDisplay(run, lang);
  const nf = extractNoiseFloor(run);
  const mds = extractMds6Scores(run.mds6);
  const bpbStd = extractSeedStd(run, 'val_bpb');
  const stateScore = extractProbeScore(run.state_tracking, run.state_track_acc);
  const f = run.fairness;

  return (
    <div className="card" style={{ padding: 12, marginBottom: 14, background: 'var(--surface-tint)' }}>
      <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 8 }}>
        <strong style={{ fontSize: 13, color: 'var(--ink-strong)' }}>
          {t(lang, 'fairnessWord')} · {t(lang, 'mds6Word')}
        </strong>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
          <span className={`status-badge ${fair.tone}`} title={fair.tooltip}>
            {fair.label}
          </span>
          {fair.evalMode && (
            <span className={`status-badge ${evalModeBadgeTone(fair.evalMode)} mono`}>
              {fair.evalMode}
            </span>
          )}
          {nf.above !== null && (
            <span className={`status-badge ${nf.above ? 'ok' : 'warn'}`}>
              {nf.above ? t(lang, 'aboveNoiseLabel') : t(lang, 'withinNoiseLabel')}
            </span>
          )}
        </div>
      </div>

      <div className="kv-grid" style={{ marginBottom: f?.disqualification_reasons?.length || mds ? 10 : 0 }}>
        <div className="kv-item">
          <span>{lang === 'zh' ? '多种子波动 (3× CRN)' : 'Seed Std (3× CRN)'}</span>
          <strong className="mono">{bpbStd !== null ? `±${fmtNum(bpbStd, 4)} bpb` : '—'}</strong>
        </div>
        <div className="kv-item">
          <span>{t(lang, 'stateTrackWord')}</span>
          <strong className="mono">{stateScore !== undefined ? fmtPct(stateScore, 1) : '—'}</strong>
        </div>
        <div className="kv-item">
          <span>{lang === 'zh' ? '三维对齐 / HPO 预算' : 'Triple Align / HPO'}</span>
          <strong className="mono">
            {f
              ? `${f.triple_aligned === false ? '✗' : '✓'} · ${f.hpo_budget_matched === false ? '✗' : f.hpo_budget_matched === true ? '✓' : '—'}`
              : `${(run.triple_alignment as { triple_aligned?: boolean } | null | undefined)?.triple_aligned ? '✓' : '—'}`}
          </strong>
        </div>
        <div className="kv-item">
          <span>{lang === 'zh' ? 'FLOPs / Token / 参数误差' : 'FLOPs / Tok / Param Err'}</span>
          <strong className="mono">
            {fmtPct(f?.rel_flops_err ?? run.rel_flops_err, 2)} · {fmtPct(f?.rel_tokens_err ?? 0, 2)} · {f?.rel_params_err !== undefined ? fmtPct(f.rel_params_err, 1) : '—'}
          </strong>
        </div>
      </div>

      {f?.disqualification_reasons && f.disqualification_reasons.length > 0 && (
        <div style={{ marginBottom: mds ? 10 : 0, fontSize: 12, color: 'var(--rose)' }}>
          <strong>{lang === 'zh' ? '未准入/限制原因：' : 'Ledger flags:'}</strong>{' '}
          {f.disqualification_reasons.map((r) => formatFairnessReason(r, lang)).join('； ')}
        </div>
      )}

      {mds ? (
        <div>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 12, marginBottom: 6 }}>
            <span style={{ color: 'var(--muted)' }}>
              {lang === 'zh' ? 'MDS-6 机理诊断复合分' : 'MDS-6 Composite Score'} ({mds.aboveCount}/{mds.totalAxes} {lang === 'zh' ? '轴过噪' : 'above noise'})
            </span>
            <strong className="mono">{mds.composite !== null ? fmtNum(mds.composite, 4) : '—'}</strong>
          </div>
          <div className="three-col" style={{ gap: 6 }}>
            {MDS6_AXES.map((ax) => {
              const val = mds.axes[ax.key];
              const pct = val !== null ? Math.max(0, Math.min(100, val * 100)) : 0;
              return (
                <div key={ax.key} className="mds6-axis-mini">
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11 }}>
                    <span>{lang === 'zh' ? ax.zh : ax.en}</span>
                    <strong className="mono">{val !== null ? fmtNum(val, 3) : '—'}</strong>
                  </div>
                  <div className="mds6-bar-track">
                    <div className="mds6-bar-fill" style={{ width: `${pct.toFixed(1)}%` }} />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      ) : (
        <div style={{ fontSize: 11.5, color: 'var(--muted)' }}>
          {lang === 'zh' ? 'MDS-6 六维机理诊断与多种子 FairnessLedger 细节将在 T0-v2 导出后显示。' : 'Full MDS-6 6-axis breakdown and 3-seed FairnessLedger details populate after T0-v2 export.'}
        </div>
      )}
    </div>
  );
};

interface ModelDrawerProps {
  preset: PresetRecord | null;
  run?: IsoFlopRow;
  lang: Lang;
  theme: Theme;
  onClose: () => void;
  onPinPreset?: (name: string) => void;
  onLoadInComposer: (preset: PresetRecord) => void;
}

export const ModelDrawer: React.FC<ModelDrawerProps> = ({
  preset,
  run,
  lang,
  theme,
  onClose,
  onLoadInComposer,
  onPinPreset,
}) => {

  const [copyStatus, setCopyStatus] = useState('');
  if (!preset) return null;
  const copy = async (format: string) => {
    const text = format === "JSON" ? JSON.stringify(preset.config_summary, null, 2) : format === "Python" ? `from lmhub.models.registry import get_preset\nconfig = get_preset("${preset.name}")` : `python3 -m lmhub train --preset ${preset.name} --steps 60 --output runs/${preset.name}`;
    try { await navigator.clipboard.writeText(text); setCopyStatus(lang === "zh" ? "已复制" : "Copied"); } catch { setCopyStatus(lang === "zh" ? "复制失败" : "Copy failed"); }
  };
  const tone = toneForFamily(preset.family, theme);
  const cfg = preset.config_summary;

  return (
    <DialogShell label={preset.title} onClose={onClose} drawer>
        <div className="modal-head">
          <div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center', marginBottom: 6 }}>
              <span
                className="family-tag"
                style={{ background: tone.soft, color: tone.ink, display: 'inline-block' }}
              >
                {familyLabel(preset.family, lang)} · {preset.domain_code}
              </span>
              {preset.tier && (
                <span className="status-badge info" style={{ textTransform: 'capitalize' }}>
                  {preset.tier}
                </span>
              )}
            </div>
            <h3>{preset.title}</h3>
            <div className="mono" style={{ fontSize: 12.5, color: 'var(--muted)', marginTop: 2 }}>
              {preset.name} · #{preset.config_fingerprint.slice(0, 10)}
            </div>
          </div>
          <button type="button" className="close-btn" onClick={onClose} aria-label={t(lang, 'closeWord')}>
            ×
          </button>
        </div>

        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 12 }}>
          {['JSON', 'Python', 'CLI'].map((format) => (
            <button key={format} type="button" className="btn-secondary" onClick={() => void copy(format)}>
              {format === 'JSON' ? (lang === 'zh' ? '复制摘要 JSON' : 'Copy Summary JSON') : `${lang === 'zh' ? '复制' : 'Copy'} ${format}`}
            </button>
          ))}
          {onPinPreset && <button type="button" className="btn-secondary" onClick={() => onPinPreset(preset.name)}>{lang === 'zh' ? '加入对比' : 'Pin to compare'}</button>}
          <span role="status">{copyStatus}</span>
        </div>
        <p style={{ margin: '0 0 14px', fontSize: 14.5, color: 'var(--ink)' }}>{preset.tagline}</p>

        <div className="card" style={{ padding: 12, marginBottom: 14 }}>
          <ArchDiagram config={cfg} family={preset.family} accent={tone.ink} />
        </div>

        <div style={{ fontSize: 12, fontWeight: 650, color: 'var(--muted)', marginBottom: 6 }}>
          {lang === 'zh' ? '静态成本预检' : 'Static Preflight Cost Audit'} (d={cfg.d_model}, L={cfg.n_layers}, {lang === 'zh' ? '不分配权重' : 'zero weight alloc'})
        </div>
        <div className="kv-grid" style={{ marginBottom: 14 }}>
          <div className="kv-item">
            <span>{t(lang, 'paramsTotal')}</span>
            <strong>{fmtCount(preset.cost_audit.params_total)}</strong>
          </div>
          <div className="kv-item">
            <span>{t(lang, 'paramsActive')}</span>
            <strong>{fmtCount(preset.cost_audit.params_active)}</strong>
          </div>
          <div className="kv-item">
            <span>{t(lang, 'flopsPerTok')}</span>
            <strong>{fmtFlops(preset.cost_audit.flops_per_token)}</strong>
          </div>
          <div className="kv-item">
            <span>{t(lang, 'kvPerTok')} / {t(lang, 'fixedState')}</span>
            <strong>
              {fmtBytes(preset.cost_audit.kv_or_state_bytes_per_token)} · {fmtBytes(preset.cost_audit.fixed_state_bytes)}
            </strong>
          </div>
        </div>

        {run && (
          <>
            <div className="card" style={{ padding: 14, marginBottom: 14 }}>
              <div style={{ fontSize: 12.5, fontWeight: 650, color: 'var(--ink-strong)', marginBottom: 8 }}>
                {lang === 'zh' ? 'T0 IsoFLOP 实测指标（d=32 校准运行）' : 'T0 Measured IsoFLOP Telemetry (calibrated micro run)'}
              </div>
              <div className="kv-grid">
                <div className="kv-item">
                  <span>{t(lang, 'valBpb')}</span>
                  <strong>{fmtNum(run.val_bpb, 3)}</strong>
                </div>
                <div className="kv-item">
                  <span>{t(lang, 'mqarAcc')}</span>
                  <strong>{fmtPct(run.mqar_acc, 1)}</strong>
                </div>
                <div className="kv-item">
                  <span>{t(lang, 'inductionAcc')}</span>
                  <strong>{fmtPct(run.induction_acc, 1)}</strong>
                </div>
                <div className="kv-item">
                  <span>{t(lang, 'tokPerSec')}</span>
                  <strong>{Math.round(run.tokens_per_sec).toLocaleString()}</strong>
                </div>
              </div>
            </div>
            <FairnessMds6Card run={run} lang={lang} />
          </>
        )}

        <div className="card" style={{ padding: 14, marginBottom: 14 }}>
          <div style={{ fontSize: 12.5, fontWeight: 650, color: 'var(--ink-strong)', marginBottom: 4 }}>
            {lang === 'zh' ? '核心机制' : 'Key Mechanism'}
          </div>
          <p style={{ margin: '0 0 10px', fontSize: 13.5, color: 'var(--ink-soft)' }}>{preset.key_mechanism}</p>
          <div style={{ fontSize: 12.5, fontWeight: 650, color: 'var(--rose)', marginBottom: 4 }}>
            {lang === 'zh' ? '工程边界与注意事项' : 'Design Caveat'}
          </div>
          <p style={{ margin: 0, fontSize: 13.5, color: 'var(--ink-soft)' }}>{preset.design_caveat}</p>
        </div>

        <div className="kv-grid" style={{ marginBottom: 18 }}>
          <div className="kv-item">
            <span>{lang === 'zh' ? '混合器 / 位置编码' : 'Mixer / PE'}</span>
            <strong>{configLabel(cfg.mixer, lang)} · {configLabel(cfg.pe, lang)}</strong>
          </div>
          <div className="kv-item">
            <span>{lang === 'zh' ? '残差 / 归一化' : 'Residual / Norm'}</span>
            <strong>{configLabel(cfg.residual, lang)} · {configLabel(cfg.norm, lang)}</strong>
          </div>
          <div className="kv-item">
            <span>{lang === 'zh' ? '前馈 / 循环' : 'FFN / Loop'}</span>
            <strong>{configLabel(cfg.ffn, lang)} · {configLabel(cfg.loop_mode, lang)}</strong>
          </div>
          <div className="kv-item">
            <span>{lang === 'zh' ? '宽度 / 层数 / 注意力头' : 'Width / Layers / Heads'}</span>
            <strong>d={cfg.d_model} · L={cfg.n_layers} · H={cfg.n_heads}/{cfg.n_kv_heads}</strong>
          </div>
        </div>

        <details className="disclosure" style={{ marginBottom: 18 }}>
          <summary>{lang === 'zh' ? '机制配置' : 'Mechanism configuration'}</summary>
          <div className="kv-grid disclosure-body">
            {Object.entries(cfg)
              .filter(([key, value]) =>
                value !== undefined &&
                value !== null &&
                [
                  'kv_share_mode',
                  'kv_share_tail_layers',
                  'kv_equal_global_only',
                  'talking_heads',
                  'bitnet_ternary',
                  'gka_ridge_ratio',
                  'gka_cheb_iters',
                  'twilight_top_p',
                  'powlu_degree',
                  'attn_temp_mode',
                  'attn_temp_scale',
                  'attn_temp_floor',
                  'hybrid_global_rope_base',
                  'attn_logit_softcap',
                  'use_layer_scalar',
                  'lm_z_loss_coef',
                  'mtp_mode',
                  'hybrid_global_every',
                  'hybrid_global_mixer',
                  'hybrid_global_pe',
                  'kv_lora_rank',
                  'q_lora_rank',
                  'rope_head_dim',
                  'window_size',
                  'dsa_indexer_dim',
                  'chunk_size',
                  'beta_max',
                  'learnable_sink',
                  'output_gate',
                  'stable_gdn2_mode',
                  'situ_beta1',
                  'situ_beta2',
                  'moe_expert_ffn',
                  'moe_bottleneck_norm',
                  'moe_balance',
                  'moe_renorm',
                  'paired_heads',
                  'key_offset',
                  'rope_base',
                  'logit_softcap',
                  'softcap_mode',
                  'qk_norm',
                  'v_norm',
                  'use_value_embed',
                  'value_embed_pattern',
                  'use_smear',
                  'use_backout',
                  'use_xsa',
                  'tie_embeddings',
                  'attnres_separate_sublayers',
                  'lm_loss_mode',
                  'lm_loss_alpha',
                  'tier',
                ].includes(key),
              )
              .map(([key, value]) => (
                <div className="kv-item" key={key}>
                  <span>{configLabel(key, lang)}</span>
                  <strong>{configLabel(String(value), lang)}</strong>
                </div>
              ))}
          </div>
        </details>
        {preset.public_url && <p><a className="btn-secondary" href={preset.public_url} target="_blank" rel="noreferrer">{lang === 'zh' ? '公开来源' : 'Public source'} ↗</a></p>}

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, justifyContent: 'space-between', alignItems: 'center' }}>
          {preset.arxiv_id ? (
            <a
              className="btn-secondary"
              href={`https://arxiv.org/abs/${preset.arxiv_id.replace('arXiv:', '')}`}
              target="_blank"
              rel="noreferrer"
            >
              arXiv:{preset.arxiv_id.replace('arXiv:', '')} ↗
            </a>
          ) : (
            <span />
          )}
          <button
            type="button"
            className="btn-primary"
            onClick={() => {
              onLoadInComposer(preset);
              onClose();
            }}
          >
            {t(lang, 'loadInComposer')}
          </button>
        </div>
    </DialogShell>
  );
};

interface ExperimentModalProps {
  run: IsoFlopRow | null;
  baseline?: IsoFlopRow;
  preset?: PresetRecord;
  lang: Lang;
  onClose: () => void;
  onOpenDrawer: (presetName: string) => void;
}

export const ExperimentModal: React.FC<ExperimentModalProps> = ({
  run,
  baseline,
  preset,
  lang,
  onClose,
  onOpenDrawer,
}) => {

  if (!run) return null;

  const curve = run.learning_curve ?? [];
  const baseCurve = baseline?.learning_curve ?? [];
  const vals = [...curve.map((p) => p.val_bpb), ...baseCurve.map((p) => p.val_bpb)].filter(Number.isFinite);
  const minY = vals.length ? Math.min(...vals) : 0;
  const maxY = vals.length ? Math.max(...vals) : 1;
  const maxStep = Math.max(1, ...(curve.map((p) => p.step)));

  const w = 620;
  const h = 198;
  const pad = { l: 48, r: 16, t: 16, b: 28 };
  const mapX = (s: number) => pad.l + (s / maxStep) * (w - pad.l - pad.r);
  const mapY = (v: number) =>
    h - pad.b - ((v - minY) / Math.max(1e-6, maxY - minY)) * (h - pad.t - pad.b);

  const pathFor = (pts: typeof curve) =>
    pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${mapX(p.step).toFixed(1)} ${mapY(p.val_bpb).toFixed(1)}`).join(' ');

  const hl = run.health;
  const alerts = hl?.alerts ?? [];
  const triple = run.triple_alignment as Record<string, unknown> | null | undefined;

  return (
    <DialogShell label={run.preset} onClose={onClose}>
        <div className="modal-head">
          <div>
            <h3>{preset?.title ?? run.preset}</h3>
            <div className="mono" style={{ fontSize: 12.5, color: 'var(--muted)' }}>
              {run.preset} · {run.optimizer} · d={run.config_summary?.d_model ?? 32} · #{run.config_fingerprint.slice(0, 10)}
            </div>
          </div>
          <button type="button" className="close-btn" onClick={onClose} aria-label={t(lang, 'closeWord')}>
            ×
          </button>
        </div>

        <div className="card" style={{ padding: 14, marginBottom: 14 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5, marginBottom: 6, flexWrap: 'wrap', gap: 6 }}>
            <strong>
              {t(lang, 'valBpb')} {lang === 'zh' ? '对比' : 'vs'} {t(lang, 'baselineAnchor')} ({lang === 'zh' ? `T0 微型 CPU · ${run.steps} 步` : `T0 Micro-CPU · ${run.steps} steps`})
            </strong>
            <span className="mono">
              ΔFLOPs: {fmtPct(run.rel_flops_err, 2)} · cum {fmtPct(run.cumulative_flops_err, 2)}
            </span>
          </div>
          <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
            <line x1={pad.l} y1={h - pad.b} x2={w - pad.r} y2={h - pad.b} stroke="var(--line)" />
            <line x1={pad.l} y1={pad.t} x2={pad.l} y2={h - pad.b} stroke="var(--line)" />
            {baseCurve.length > 1 && (
              <path d={pathFor(baseCurve)} fill="none" stroke="var(--muted)" strokeDasharray="4 4" strokeWidth={1.6} />
            )}
            {curve.length > 1 && (
              <path d={pathFor(curve)} fill="none" stroke="var(--blue)" strokeWidth={2.4} />
            )}
            <text x={pad.l - 6} y={pad.t + 10} textAnchor="end" fontSize={11.5} fill="var(--muted)">
              {fmtNum(maxY, 3)}
            </text>
            <text x={pad.l - 6} y={h - pad.b} textAnchor="end" fontSize={11.5} fill="var(--muted)">
              {fmtNum(minY, 3)}
            </text>
          </svg>
        </div>

        <div className="kv-grid" style={{ marginBottom: 12 }}>
          <div className="kv-item">
            <span>{t(lang, 'valBpb')} / {t(lang, 'valLoss')}</span>
            <strong>{fmtNum(run.val_bpb, 3)} · {fmtNum(run.val_loss, 3)}</strong>
          </div>
          <div className="kv-item">
            <span>{t(lang, 'mqarAcc')} / {t(lang, 'inductionAcc')}</span>
            <strong>{fmtPct(run.mqar_acc, 1)} · {fmtPct(run.induction_acc, 1)}</strong>
          </div>
          <div className="kv-item">
            <span>{lang === 'zh' ? '校准后 T0' : 'Calibrated T0'} {t(lang, 'paramsTotal')} / {t(lang, 'paramsActive')}</span>
            <strong>{fmtCount(run.params_total)} · {fmtCount(run.params_active)}</strong>
          </div>
          <div className="kv-item">
            <span>{lang === 'zh' ? '校准后' : 'Calibrated'} {t(lang, 'kvPerTok')} / {t(lang, 'fixedState')}</span>
            <strong>{fmtBytes(run.kv_or_state_bytes_per_token)} · {fmtBytes(run.fixed_state_bytes)}</strong>
          </div>
        </div>

        {triple && (
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginBottom: 12 }}>
            <span className={`status-badge ${triple.triple_aligned ? 'ok' : 'info'}`}>
              {lang === 'zh' ? '三维对齐：' : 'Triple alignment:'} {String(triple.triple_aligned ?? false)}
            </span>
            {triple.active_param_ratio !== undefined && (
              <span className="status-badge info">active_param_ratio={fmtNum(Number(triple.active_param_ratio), 2)}</span>
            )}
            {triple.cache_bytes_ratio !== undefined && (
              <span className="status-badge info">cache_bytes_ratio={fmtNum(Number(triple.cache_bytes_ratio), 2)}</span>
            )}
          </div>
        )}

        <FairnessMds6Card run={run} lang={lang} />

        <div className="card" style={{ padding: 12, marginBottom: 12, background: 'var(--surface-tint)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
            <strong style={{ fontSize: 13 }}>{lang === 'zh' ? '14 项健康指标快照' : '14-Metric Health Snapshot'}</strong>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {alerts.length ? (
                alerts.map((al) => (
                  <span key={al} className="status-badge warn">{al}</span>
                ))
              ) : (
                <span className="status-badge ok">{t(lang, 'nominalLabel')}</span>
              )}
            </div>
          </div>
          <div className="three-col" style={{ gap: 6, fontSize: 12 }}>
            <div>grad_norm: <strong className="mono">{fmtNum(hl?.grad_norm, 2)}</strong></div>
            <div>lm_head_grad: <strong className="mono">{fmtNum(hl?.lm_head_grad_norm, 2)}</strong></div>
            <div>upd/W RMS: <strong className="mono">{fmtNum(hl?.update_to_weight_rms, 4)}</strong></div>
            <div>max_attn_logit: <strong className="mono">{fmtNum(hl?.max_attn_logit, 2)}</strong></div>
            <div>attn_entropy: <strong className="mono">{fmtNum(hl?.attn_entropy, 2)}</strong></div>
            <div>hidden_rms_max: <strong className="mono">{fmtNum(hl?.hidden_rms_max, 2)}</strong></div>
            <div>absmax/RMS: <strong className="mono">{fmtNum(hl?.absmax_to_rms, 2)}</strong></div>
            {(['moe_max_vio', 'moe_load_cv', 'moe_dead_frac', 'moe_tie_ratio'] as const).map((key) => <div key={key}>{key}: <strong className="mono">{fmtNum(hl?.[key], 3)}</strong></div>)}
            <div>effective_rank: <strong className="mono">{fmtNum(hl?.effective_rank, 1)}</strong></div>
            <div>nll_p99: <strong className="mono">{fmtNum(hl?.nll_p99, 2)}</strong></div>
          </div>
        </div>

        {run.calibration && (
          <div style={{ fontSize: 12.5, color: 'var(--ink-soft)', marginBottom: 14 }}>
            {lang === 'zh' ? '校准：' : 'Calibration:'} <span className="mono">{run.calibration.adjusted_field}={run.calibration.calibrated_width}</span> ({lang === 'zh' ? '相对误差' : 'rel error'}{' '}
            {fmtPct(run.calibration.rel_error, 2)}, {run.admitted ? (lang === 'zh' ? '已准入' : 'admitted') : (lang === 'zh' ? '未准入' : 'not admitted')}).
          </div>
        )}

        <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 10 }}>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => {
              onClose();
              onOpenDrawer(run.preset);
            }}
          >
            {lang === 'zh' ? '查看完整预设档案 (d=128)' : 'Open Catalog Preset (d=128)'}
          </button>
          <button type="button" className="btn-primary" onClick={onClose}>
            {t(lang, 'closeWord')}
          </button>
        </div>
    </DialogShell>
  );
};

interface ProtocolModalProps {
  open: boolean;
  fingerprint: string;
  scope: string;
  lang: Lang;
  onClose: () => void;
}

export const ProtocolModal: React.FC<ProtocolModalProps> = ({
  open,
  fingerprint,
  scope,
  lang,
  onClose,
}) => {

  if (!open) return null;

  const title = lang === 'zh' ? 'LM Hub 等算力公平评测协议' : 'LM Hub Fair Compute-Matched Protocol';

  return (
    <DialogShell label={title} onClose={onClose}>
        <div className="modal-head">
          <div>
            <h3>{title}</h3>
            <div className="mono" style={{ fontSize: 12.5, color: 'var(--muted)' }}>
              #{fingerprint.slice(0, 16)}
            </div>
          </div>
          <button type="button" className="close-btn" onClick={onClose} aria-label={t(lang, 'closeWord')}>
            ×
          </button>
        </div>

        <ul style={{ margin: '0 0 16px', paddingLeft: 20, fontSize: 14, color: 'var(--ink)' }}>
          <li>
            {lang === 'zh'
              ? '等算力准入门槛：所有主干架构校准后需满足 1% 预检（受控消融套件为 1.5%）与 2% 累计 FLOPs 偏差约束。'
              : 'Compute admission: IsoFLOP runs calibrate width dimensions within 1% preflight (1.5% for ablation arms) and 2% cumulative FLOPs bounds.'}
          </li>
          <li>
            {lang === 'zh'
              ? '三维度对照汇报：同步展示总参数、激活参数、几何平均有效参数以及每 Token KV / 固定递归状态字节数。'
              : 'Triple alignment disclosure: total params, active params, geometric-mean effective params, per-token KV bytes, and fixed recurrent state bytes are reported side by side.'}
          </li>
          <li>
            {lang === 'zh'
              ? '训练-推理一致性检查：线性与分块递归算子要求 FP32 前向最大绝对误差 < 1e-4，并同步检验批不变性。'
              : 'Train-infer parity preflight: chunkwise and recurrent linear kernels require FP32 max_abs_diff < 1e-4 plus batch-invariance checks.'}
          </li>
          <li>
            {lang === 'zh'
              ? '全量数值稳定性遥测：连续追踪注意力最大 Logit、熵、更新/权重 RMS、有效秩、MoE 均衡指标及 NLL P99。'
              : '14-metric health telemetry: tracks logit maxima, entropy, update/weight RMS, effective rank, MoE load balance, and NLL P99.'}
          </li>
        </ul>

        <div className="card" style={{ padding: 12, fontSize: 12.5, color: 'var(--muted)', marginBottom: 14 }}>
          {scope}
        </div>

        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <a className="btn-secondary" href={docsUrl(lang, "protocol/overview")}>
            {lang === 'zh' ? '完整协议文档 ↗' : 'Full Protocol Docs ↗'}
          </a>
          <button type="button" className="btn-primary" onClick={onClose}>
            {t(lang, 'closeWord')}
          </button>
        </div>
    </DialogShell>
  );
};

interface DisclosureModalProps {
  card: ArenaCard | null;
  lang: Lang;
  onClose: () => void;
  onOpenDrawer: (presetName: string) => void;
}

export const DisclosureModal: React.FC<DisclosureModalProps> = ({
  card,
  lang,
  onClose,
  onOpenDrawer,
}) => {

  if (!card) return null;

  return (
    <DialogShell label={card.title} onClose={onClose}>
        <div className="modal-head">
          <div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 6 }}>
              <span className="status-badge open">{card.tier}</span>
              <span className="status-badge ok">{card.status}</span>
              <span className="status-badge info">{card.humanInvolvement}</span>
            </div>
            <h3>{card.title}</h3>
            <div className="mono" style={{ fontSize: 12, color: 'var(--muted)' }}>
              {card.methodId} · modelHash #{card.modelHash} · protocol #{card.protocolHash.slice(0, 12)}
            </div>
          </div>
          <button type="button" className="close-btn" onClick={onClose} aria-label={t(lang, 'closeWord')}>
            ×
          </button>
        </div>

        <p style={{ margin: '0 0 12px', fontSize: 14, color: 'var(--ink)' }}>{card.noveltySummary}</p>

        <div className="kv-grid" style={{ marginBottom: 14 }}>
          <div className="kv-item">
            <span>{t(lang, 'flopsPerTok')}</span>
            <strong>{fmtFlops(card.verificationMetrics.flops_per_token)}</strong>
          </div>
          <div className="kv-item">
            <span>{t(lang, 'paramsTotal')}</span>
            <strong>{fmtCount(card.verificationMetrics.params_total)}</strong>
          </div>
          <div className="kv-item">
            <span>{lang === 'zh' ? '筛选信号' : 'Selection Signal'}</span>
            <strong className="mono">{card.selectionSignal}</strong>
          </div>
          <div className="kv-item">
            <span>{lang === 'zh' ? '候选 / 正式尝试' : 'Candidates / Formal'}</span>
            <strong className="mono">{card.candidatesTrained} / {card.formalAttempts}</strong>
          </div>
        </div>

        <div className="card" style={{ padding: 12, marginBottom: 14, background: 'var(--surface-tint)', fontSize: 12.5, color: 'var(--ink-soft)' }}>
          <strong style={{ color: 'var(--rose)' }}>{lang === 'zh' ? '注意：' : 'Caveat:'}</strong> {card.designCaveat}
        </div>

        <div className="kv-grid" style={{ marginBottom: 16 }}>
          {Object.entries(card.artifacts ?? {}).map(([k, v]) => (
            <div key={k} className="kv-item">
              <span>{lang === 'zh' ? `产物:${k}` : `artifact:${k}`}</span>
              <strong className="mono" style={{ fontSize: 12 }}>{v ?? (lang === 'zh' ? '无' : 'none')}</strong>
            </div>
          ))}
        </div>

        <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 10 }}>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => {
              onClose();
              onOpenDrawer(card.methodId);
            }}
          >
            {lang === 'zh' ? '打开模型卡' : 'Open Model Card'}
          </button>
          <button type="button" className="btn-primary" onClick={onClose}>
            {t(lang, 'closeWord')}
          </button>
        </div>
    </DialogShell>
  );
};

interface AutopilotReceiptModalProps {
  open: boolean;
  atlas: ResearchAtlas | null;
  benchmark: BenchmarkData;
  lang: Lang;
  onClose: () => void;
}

function escapeXml(value: string): string {
  return value
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&apos;');
}

function buildReceiptSvg(
  rows: Array<[string, string]>,
  headerTitle: string,
  subtitle: string,
  footer: string,
  fingerprint: string,
): string {
  const width = 520;
  const startY = 104;
  const lineH = 27;
  const height = startY + rows.length * lineH + 92;
  const rowXml = rows
    .map(([label, val], idx) => {
      const y = startY + idx * lineH;
      return [
        `<text x="32" y="${y}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="13" fill="#4e5860">${escapeXml(label)}</text>`,
        `<text x="${width - 32}" y="${y}" text-anchor="end" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="13" font-weight="700" fill="#2c343a">${escapeXml(val)}</text>`,
        `<line x1="32" y1="${y + 8}" x2="${width - 32}" y2="${y + 8}" stroke="#e6e2e3" stroke-dasharray="2 4"/>`,
      ].join('');
    })
    .join('');
  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}">
  <rect width="${width}" height="${height}" rx="14" fill="#fbf9f7" stroke="#dfe6ec" stroke-width="1.5"/>
  <text x="32" y="40" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="15" font-weight="700" fill="#2c343a">${escapeXml(headerTitle)}</text>
  <text x="32" y="60" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11.5" fill="#5c6672">${escapeXml(subtitle)}</text>
  <line x1="32" y1="74" x2="${width - 32}" y2="74" stroke="#2c343a" stroke-dasharray="4 3"/>
  ${rowXml}
  <line x1="32" y1="${height - 54}" x2="${width - 32}" y2="${height - 54}" stroke="#2c343a" stroke-dasharray="4 3"/>
  <text x="32" y="${height - 32}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11" fill="#4e5860">${escapeXml(footer)}</text>
  <text x="${width - 32}" y="${height - 14}" text-anchor="end" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10.5" fill="#5c6672">#${escapeXml(fingerprint.slice(0, 12))}</text>
</svg>`;
}

export const AutopilotReceiptModal: React.FC<AutopilotReceiptModalProps> = ({
  open,
  atlas,
  benchmark,
  lang,
  onClose,
}) => {
  const [statusMsg, setStatusMsg] = useState('');
  if (!open) return null;

  const presetCount = atlas?.preset_count ?? atlas?.presets.length ?? 258;
  const optCount = atlas?.landscape?.optimizer_count ?? benchmark.optimizers?.results?.length ?? 29;
  const hwCount =
    benchmark.hardware_count ??
    benchmark.systems.hardware?.length ??
    benchmark.hardware?.length ??
    atlas?.landscape?.hardware_count ??
    atlas?.hardware_count ??
    HARDWARE.length;
  const labCount = benchmark.conjectures?.lab_count ?? 42;
  const unknownOpsTotal = atlas
    ? atlas.presets.reduce((sum, p) => sum + Object.keys(p.cost_audit?.unknown_ops ?? {}).length, 0)
    : 0;
  const fingerprint =
    benchmark.protocol_fingerprint ??
    benchmark.isoflop?.results?.[0]?.protocol_fingerprint ??
    'v0.6';

  const receiptHeader = lang === 'zh' ? 'LM HUB // 零委员会观测台' : 'LM HUB // ZERO-COMMITTEE OBSERVATORY';
  const rows: Array<[string, string]> = lang === 'zh'
    ? [
        ['人类提示驱动者:', '1'],
        ['指导委员会:', '0'],
        ['众包 PR:', '0'],
        ['宏大宣言:', '0'],
        ['已审计架构数:', String(presetCount)],
        ['优化器 / 硬件:', `${optCount} / ${hwCount}`],
        ['确定性验证实验:', `${labCount}（100% 通过）`],
        ['未知成本算子:', String(unknownOpsTotal)],
        ['虚报 T2 / T3 分数:', '0（显式保持 OPEN）'],
        ['人类介入等级:', 'L0–L1（自动构建，人工策展）'],
      ]
    : [
        ['Human Prompt Drivers:', '1'],
        ['Steering Committees:', '0'],
        ['Crowdsourced PRs:', '0'],
        ['Grand Manifestos Written:', '0'],
        ['Audited Architectures:', String(presetCount)],
        ['Optimizers / Hardware:', `${optCount} / ${hwCount}`],
        ['Deterministic Labs:', `${labCount} (100% pass)`],
        ['Cost-Audit Unknown Ops:', String(unknownOpsTotal)],
        ['Fabricated T2 / T3 Scores:', '0 (explicitly OPEN)'],
        ['Human Involvement:', 'L0–L1 (Autopilot-built, human-curated)'],
      ];

  const footerQuote = lang === 'zh'
    ? '献给后 Agent 时代的一次严谨工程自娱：不虚构规模分数，不写空泛宏大理论。'
    : 'Built for personal amusement in the post-agent era. No grand theory claimed.';
  const plainText = [
    receiptHeader,
    '===========================================',
    ...rows.map(([k, v]) => `${k.padEnd(28)} ${v}`),
    '===========================================',
    footerQuote,
    `${lang === 'zh' ? '协议指纹' : 'Protocol'}: #${fingerprint.slice(0, 12)}`,
  ].join('\n');

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(plainText);
      setStatusMsg(lang === 'zh' ? '小票文本已复制' : 'Receipt text copied');
    } catch {
      setStatusMsg(lang === 'zh' ? '复制失败' : 'Copy failed');
    }
  };

  const handleDownloadSvg = () => {
    const svg = buildReceiptSvg(
      rows,
      receiptHeader,
      lang === 'zh' ? '1 位研究者 · 0 个委员会 · 等算力 LM 观测台' : '1 Human · 0 Committees · Compute-Matched LM Observatory',
      footerQuote,
      fingerprint,
    );
    const blob = new Blob([svg], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'lm-hub-receipt.svg';
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    setStatusMsg(lang === 'zh' ? '已下载 SVG 小票' : 'Downloaded SVG receipt');
  };

  const title = lang === 'zh' ? '零委员会研发小票' : 'Zero-Committee Observatory Receipt';

  return (
    <DialogShell label={title} onClose={onClose}>
      <div className="modal-head">
        <div>
          <h3>{title}</h3>
          <div className="mono" style={{ fontSize: 12, color: 'var(--muted)' }}>
            {lang === 'zh' ? '瑞士实验室计量凭据 · 实时读取已验证清单' : 'Swiss-lab telemetry receipt · live audited registry counts'}
          </div>
        </div>
        <button type="button" className="close-btn" onClick={onClose} aria-label={t(lang, 'closeWord')}>
          ×
        </button>
      </div>

      <div className="receipt-paper mono">
        <div className="receipt-header">
          <strong>{receiptHeader}</strong>
          <span>#{fingerprint.slice(0, 12)}</span>
        </div>
        <div className="receipt-divider" />
        <div className="receipt-rows">
          {rows.map(([label, val]) => (
            <div key={label} className="receipt-row">
              <span>{label}</span>
              <strong>{val}</strong>
            </div>
          ))}
        </div>
        <div className="receipt-divider" />
        <p className="receipt-footer">“{footerQuote}”</p>
      </div>

      <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginTop: 16 }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
          <button type="button" className="btn-secondary" onClick={() => void handleCopy()}>
            {lang === 'zh' ? '复制小票文本' : 'Copy Receipt Text'}
          </button>
          <button type="button" className="btn-primary" onClick={handleDownloadSvg}>
            {lang === 'zh' ? '下载 SVG 小票' : 'Download SVG Receipt'}
          </button>
          <span role="status" className="mono" style={{ fontSize: 12, color: 'var(--sage)' }}>
            {statusMsg}
          </span>
        </div>
        <button type="button" className="btn-secondary" onClick={onClose}>
          {t(lang, 'closeWord')}
        </button>
      </div>
    </DialogShell>
  );
};
