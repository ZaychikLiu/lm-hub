import React, { useEffect, useRef } from 'react';
import type { IsoFlopRow, Lang, PresetRecord, Theme } from '../lib/types';
import { familyLabel, t } from '../lib/i18n';
import { toneForFamily } from '../lib/palette';
import { fmtBytes, fmtCount, fmtFlops, fmtNum, fmtPct } from '../lib/math';
import { ArchDiagram } from './ArchDiagram';

interface ModelDrawerProps {
  preset: PresetRecord | null;
  run?: IsoFlopRow;
  lang: Lang;
  theme: Theme;
  onClose: () => void;
  onLoadInComposer: (preset: PresetRecord) => void;
}

export const ModelDrawer: React.FC<ModelDrawerProps> = ({
  preset,
  run,
  lang,
  theme,
  onClose,
  onLoadInComposer,
}) => {
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!preset) return;
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [preset, onClose]);

  if (!preset) return null;
  const tone = toneForFamily(preset.family, theme);
  const cfg = preset.config_summary;

  return (
    <div className="drawer-backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-label={preset.title}>
      <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <div>
            <span
              className="family-tag"
              style={{ background: tone.soft, color: tone.ink, display: 'inline-block', marginBottom: 6 }}
            >
              {familyLabel(preset.family, lang)} · {preset.domain_code}
            </span>
            <h3>{preset.title}</h3>
            <div className="mono" style={{ fontSize: 12.5, color: 'var(--muted)', marginTop: 2 }}>
              {preset.name} · #{preset.config_fingerprint.slice(0, 10)}
            </div>
          </div>
          <button ref={closeRef} type="button" className="close-btn" onClick={onClose} aria-label={t(lang, 'closeWord')}>
            ×
          </button>
        </div>

        <p style={{ margin: '0 0 14px', fontSize: 14.5, color: 'var(--ink)' }}>{preset.tagline}</p>

        <div className="card" style={{ padding: 12, marginBottom: 14 }}>
          <ArchDiagram config={cfg} accent={tone.ink} />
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
          <div className="card" style={{ padding: 14, marginBottom: 14 }}>
            <div style={{ fontSize: 12.5, fontWeight: 600, color: 'var(--ink-strong)', marginBottom: 8 }}>
              {lang === 'zh' ? 'IsoFLOP 实测指标' : 'Measured IsoFLOP Telemetry'}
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
        )}

        <div className="card" style={{ padding: 14, marginBottom: 14 }}>
          <div style={{ fontSize: 12.5, fontWeight: 600, color: 'var(--ink-strong)', marginBottom: 4 }}>
            {lang === 'zh' ? '核心机制' : 'Key Mechanism'}
          </div>
          <p style={{ margin: '0 0 10px', fontSize: 13.5, color: 'var(--ink-soft)' }}>{preset.key_mechanism}</p>
          <div style={{ fontSize: 12.5, fontWeight: 600, color: 'var(--rose)', marginBottom: 4 }}>
            {lang === 'zh' ? '工程边界与注意事项' : 'Design Caveat'}
          </div>
          <p style={{ margin: 0, fontSize: 13.5, color: 'var(--ink-soft)' }}>{preset.design_caveat}</p>
        </div>

        <div className="kv-grid" style={{ marginBottom: 18 }}>
          <div className="kv-item">
            <span>Mixer / PE</span>
            <strong>{cfg.mixer} · {cfg.pe}</strong>
          </div>
          <div className="kv-item">
            <span>Residual / Norm</span>
            <strong>{cfg.residual} · {cfg.norm}</strong>
          </div>
          <div className="kv-item">
            <span>FFN / Loop</span>
            <strong>{cfg.ffn} · {cfg.loop_mode}</strong>
          </div>
          <div className="kv-item">
            <span>Width / Layers / Heads</span>
            <strong>d={cfg.d_model} · L={cfg.n_layers} · H={cfg.n_heads}/{cfg.n_kv_heads}</strong>
          </div>
        </div>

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
      </div>
    </div>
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
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!run) return;
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [run, onClose]);

  if (!run) return null;

  const curve = run.learning_curve ?? [];
  const baseCurve = baseline?.learning_curve ?? [];
  const vals = [...curve.map((p) => p.val_bpb), ...baseCurve.map((p) => p.val_bpb)].filter(Number.isFinite);
  const minY = vals.length ? Math.min(...vals) : 0;
  const maxY = vals.length ? Math.max(...vals) : 1;
  const maxStep = Math.max(1, ...(curve.map((p) => p.step)));

  const w = 620;
  const h = 210;
  const pad = { l: 48, r: 16, t: 16, b: 28 };
  const mapX = (s: number) => pad.l + (s / maxStep) * (w - pad.l - pad.r);
  const mapY = (v: number) =>
    h - pad.b - ((v - minY) / Math.max(1e-6, maxY - minY)) * (h - pad.t - pad.b);

  const pathFor = (pts: typeof curve) =>
    pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${mapX(p.step).toFixed(1)} ${mapY(p.val_bpb).toFixed(1)}`).join(' ');

  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-label={run.preset}>
      <div className="modal-dialog" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <div>
            <h3>{preset?.title ?? run.preset}</h3>
            <div className="mono" style={{ fontSize: 12.5, color: 'var(--muted)' }}>
              {run.preset} · {run.optimizer} · #{run.config_fingerprint.slice(0, 10)}
            </div>
          </div>
          <button ref={closeRef} type="button" className="close-btn" onClick={onClose} aria-label={t(lang, 'closeWord')}>
            ×
          </button>
        </div>

        <div className="card" style={{ padding: 14, marginBottom: 14 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5, marginBottom: 6 }}>
            <strong>{t(lang, 'valBpb')} vs {t(lang, 'baselineAnchor')}</strong>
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

        <div className="kv-grid" style={{ marginBottom: 14 }}>
          <div className="kv-item">
            <span>{t(lang, 'valBpb')} / {t(lang, 'valLoss')}</span>
            <strong>{fmtNum(run.val_bpb, 3)} · {fmtNum(run.val_loss, 3)}</strong>
          </div>
          <div className="kv-item">
            <span>{t(lang, 'mqarAcc')} / {t(lang, 'inductionAcc')}</span>
            <strong>{fmtPct(run.mqar_acc, 1)} · {fmtPct(run.induction_acc, 1)}</strong>
          </div>
          <div className="kv-item">
            <span>{t(lang, 'paramsTotal')} / {t(lang, 'paramsActive')}</span>
            <strong>{fmtCount(run.params_total)} · {fmtCount(run.params_active)}</strong>
          </div>
          <div className="kv-item">
            <span>Max Attn Logit / Effective Rank</span>
            <strong>{fmtNum(run.health?.max_attn_logit, 2)} · {fmtNum(run.health?.effective_rank, 1)}</strong>
          </div>
        </div>

        {run.calibration && (
          <div style={{ fontSize: 12.5, color: 'var(--ink-soft)', marginBottom: 16 }}>
            Calibration: <span className="mono">{run.calibration.adjusted_field}={run.calibration.calibrated_width}</span> (rel error{' '}
            {fmtPct(run.calibration.rel_error, 2)}, {run.admitted ? 'admitted' : 'not admitted'}).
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
            {lang === 'zh' ? '查看模型档案' : 'Open Model Card'}
          </button>
          <button type="button" className="btn-primary" onClick={onClose}>
            {t(lang, 'closeWord')}
          </button>
        </div>
      </div>
    </div>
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
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const title = lang === 'zh' ? 'LM Hub 等算力公平评测协议' : 'LM Hub Fair Compute-Matched Protocol';

  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-label={title}>
      <div className="modal-dialog" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <div>
            <h3>{title}</h3>
            <div className="mono" style={{ fontSize: 12.5, color: 'var(--muted)' }}>
              #{fingerprint.slice(0, 16)}
            </div>
          </div>
          <button ref={closeRef} type="button" className="close-btn" onClick={onClose} aria-label={t(lang, 'closeWord')}>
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

        <div className="card" style={{ padding: 12, fontSize: 12.5, color: 'var(--muted)' }}>
          {scope}
        </div>
      </div>
    </div>
  );
};
