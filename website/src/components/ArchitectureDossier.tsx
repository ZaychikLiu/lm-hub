import React, { useEffect, useMemo, useState } from 'react';
import { DialogShell } from './DialogShell';
import type { IsoFlopRow, Lang, PresetRecord } from '../lib/types';
import { configLabel, familyLabel, t } from '../lib/i18n';
import { fmtBytes, fmtCount, fmtFlops, fmtNum, fmtPct } from '../lib/math';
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
import { TabList } from './TabList';
import { EpistemicBadge } from './EpistemicBadge';

interface ArchitectureDossierProps {
  open: boolean;
  loading?: boolean;
  presetName: string | null;
  preset: PresetRecord | null;
  run: IsoFlopRow | null;
  anchorPreset: PresetRecord | null;
  lang: Lang;
  pinned?: boolean;
  onClose: () => void;
  onCompare?: (name: string) => void;
  onOpenComposer?: (preset: PresetRecord) => void;
}

type DossierTab = 'overview' | 'diff' | 'fairness' | 'reproduce';

export const ArchitectureDossier: React.FC<ArchitectureDossierProps> = ({
  open,
  loading = false,
  presetName,
  preset,
  run,
  anchorPreset,
  lang,
  pinned = false,
  onClose,
  onCompare,
  onOpenComposer,
}) => {
  const [tab, setTab] = useState<DossierTab>('overview');
  const [copiedRepro, setCopiedRepro] = useState(false);
  useEffect(() => {
    setTab('overview');
    setCopiedRepro(false);
  }, [presetName]);
  const title = preset?.title ?? run?.preset ?? presetName ?? 'Architecture Dossier';

  const cfg = preset?.config_summary ?? run?.config_summary;
  const anchorCfg = anchorPreset?.config_summary;

  const diffRows = useMemo(() => {
    if (!cfg) return [];
    const anchorRecord = (anchorCfg ?? {}) as unknown as Record<string, unknown>;
    const currentRecord = cfg as unknown as Record<string, unknown>;
    const keys = Array.from(new Set([...Object.keys(anchorRecord), ...Object.keys(currentRecord)]));
    return keys
      .filter((k) => JSON.stringify(anchorRecord[k]) !== JSON.stringify(currentRecord[k]))
      .map((k) => ({
        key: k,
        anchor: anchorRecord[k],
        current: currentRecord[k],
      }));
  }, [cfg, anchorCfg]);

  const fair = run ? resolveFairnessDisplay(run, lang) : null;
  const nf = run ? extractNoiseFloor(run) : null;
  const mds = run ? extractMds6Scores(run.mds6) : null;
  const bpbStd = run ? extractSeedStd(run, 'val_bpb') : null;
  const stateScore = run ? extractProbeScore(run.state_tracking, run.state_track_acc) : undefined;

  const reproCmd = `python3 -m lmhub.cli inspect --preset ${preset?.name ?? run?.preset ?? presetName ?? 'dense_gqa'}\npython3 -m lmhub.cli cost --preset ${preset?.name ?? run?.preset ?? presetName ?? 'dense_gqa'}`;

  return (
    <DialogShell
      open={open}
      onClose={onClose}
      ariaLabel={title}
      backdropClassName="dossier-backdrop"
      dialogClassName="dossier-drawer"
    >
      <div className="dossier-head">
        <div style={{ minWidth: 0 }}>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, alignItems: 'center', marginBottom: 4 }}>
            <span className="pill mono">{preset?.name ?? run?.preset ?? presetName}</span>
            <span className="pill">{familyLabel(preset?.family ?? run?.family ?? 'others', lang)}</span>
            {run && <EpistemicBadge kind="measured" lang={lang} />}
            {!run && preset && <EpistemicBadge kind="analytical" lang={lang} detail={lang === 'zh' ? '成本审计' : 'Cost Audit'} />}
          </div>
          <h2 style={{ margin: 0, fontSize: 19, color: 'var(--ink-strong)' }}>{title}</h2>
          {preset?.tagline && <p className="card-sub" style={{ marginTop: 4 }}>{preset.tagline}</p>}
        </div>
        <div style={{ display: 'flex', gap: 6, flexShrink: 0 }}>
          {(preset?.name || run?.preset) && onCompare && (
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => onCompare(preset?.name ?? run!.preset)}
            >
              {pinned ? (lang === 'zh' ? '✓ 已固定对比' : '✓ Pinned') : (lang === 'zh' ? '+ 对比' : '+ Compare')}
            </button>
          )}
          <button type="button" className="btn btn-sm" onClick={onClose}>
            {t(lang, 'closeWord')}
          </button>
        </div>
      </div>

      <div className="dossier-tabs">
        <TabList
          ariaLabel="Dossier Sections"
          value={tab}
          onChange={setTab}
          options={[
            { id: 'overview', label: t(lang, 'dossierOverview') },
            { id: 'diff', label: t(lang, 'dossierConfigDiff'), count: diffRows.length },
            { id: 'fairness', label: t(lang, 'dossierFairness') },
            { id: 'reproduce', label: t(lang, 'dossierReproduce') },
          ]}
        />
      </div>

      <div className="dossier-body">
        {loading && !preset && !run ? (
          <div className="empty-state">
            {lang === 'zh' ? '正在按需加载架构图谱档案...' : 'Loading Architecture Atlas dossier...'}
          </div>
        ) : !preset && !run ? (
          <div className="empty-state">
            {lang === 'zh'
              ? `未找到预设 "${presetName ?? ''}" 的图谱或实测记录。`
              : `No catalog entry or benchmark run found for "${presetName ?? ''}".`}
          </div>
        ) : (
          <>
            {tab === 'overview' && (
              <>
                {cfg && (
                  <div className="surface-inset">
                    <div className="kv-grid" style={{ marginBottom: 12 }}>
                      <div className="kv-item">
                        <span>{t(lang, 'mixerWord')}</span>
                        <strong className="mono">{configLabel(cfg.mixer ?? 'gqa', lang)}</strong>
                      </div>
                      <div className="kv-item">
                        <span>{t(lang, 'peWord')}</span>
                        <strong className="mono">{configLabel(cfg.pe ?? 'rope', lang)}</strong>
                      </div>
                      <div className="kv-item">
                        <span>{t(lang, 'residualWord')}</span>
                        <strong className="mono">{configLabel(cfg.residual ?? 'prenorm', lang)}</strong>
                      </div>
                      <div className="kv-item">
                        <span>{t(lang, 'ffnWord')}</span>
                        <strong className="mono">{configLabel(cfg.ffn ?? 'swiglu', lang)}</strong>
                      </div>
                      <div className="kv-item">
                        <span>{t(lang, 'loopWord')}</span>
                        <strong className="mono">{configLabel(cfg.loop_mode ?? 'none', lang)}</strong>
                      </div>
                      <div className="kv-item">
                        <span>{t(lang, 'memoryWord')}</span>
                        <strong className="mono">{configLabel(cfg.memory_aug ?? 'none', lang)}</strong>
                      </div>
                    </div>
                    <ArchDiagram config={cfg} family={preset?.family ?? run?.family} lang={lang} />
                  </div>
                )}

                {run && (
                  <div className="kv-grid">
                    <div className="kv-item">
                      <span>{t(lang, 'valBpb')}</span>
                      <strong className="mono">{fmtNum(run.val_bpb, 4)}</strong>
                    </div>
                    <div className="kv-item">
                      <span>{t(lang, 'mqarAcc')}</span>
                      <strong className="mono">{fmtPct(run.mqar_acc, 1)}</strong>
                    </div>
                    <div className="kv-item">
                      <span>{t(lang, 'inductionAcc')}</span>
                      <strong className="mono">{fmtPct(run.induction_acc, 1)}</strong>
                    </div>
                    <div className="kv-item">
                      <span>{t(lang, 'tokPerSec')}</span>
                      <strong className="mono">{fmtCount(run.tokens_per_sec)}</strong>
                    </div>
                    <div className="kv-item">
                      <span>{t(lang, 'flopsPerTok')}</span>
                      <strong className="mono">{fmtFlops(run.flops_per_token)}</strong>
                    </div>
                    <div className="kv-item">
                      <span>{t(lang, 'kvPerTok')}</span>
                      <strong className="mono">{fmtBytes(run.kv_or_state_bytes_per_token)}</strong>
                    </div>
                  </div>
                )}

                {preset?.key_mechanism && (
                  <div className="surface-inset">
                    <strong style={{ fontSize: 13, color: 'var(--ink-strong)' }}>
                      {lang === 'zh' ? '核心机制' : 'Key Mechanism'}
                    </strong>
                    <p style={{ margin: '6px 0 0', fontSize: 13 }}>{preset.key_mechanism}</p>
                    {preset.design_caveat && (
                      <p style={{ margin: '8px 0 0', fontSize: 12.5, color: 'var(--muted)' }}>
                        <strong>{t(lang, 'caveatWord')}:</strong> {preset.design_caveat}
                      </p>
                    )}
                    {preset.arxiv_id && (
                      <p style={{ margin: '8px 0 0', fontSize: 12.5 }}>
                        <a href={`https://arxiv.org/abs/${preset.arxiv_id}`} target="_blank" rel="noreferrer">
                          arXiv:{preset.arxiv_id} ↗
                        </a>
                      </p>
                    )}
                  </div>
                )}

                {preset && onOpenComposer && (
                  <div>
                    <button type="button" className="btn-primary" onClick={() => onOpenComposer(preset)}>
                      {t(lang, 'loadInComposer')}
                    </button>
                  </div>
                )}
              </>
            )}

            {tab === 'diff' && (
              <div className="table-wrap">
                {diffRows.length === 0 ? (
                  <div className="empty-state">
                    {lang === 'zh' ? '配置与 Dense GQA 基线锚点完全一致。' : 'Configuration matches the Dense GQA anchor identically.'}
                  </div>
                ) : (
                  <table className="ed-table">
                    <thead>
                      <tr>
                        <th>{lang === 'zh' ? '超参数字段' : 'Config Key'}</th>
                        <th>Dense GQA</th>
                        <th>{preset?.name ?? run?.preset}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {diffRows.map((d) => (
                        <tr key={d.key}>
                          <td className="mono">{d.key}</td>
                          <td className="mono" style={{ color: 'var(--muted)' }}>{JSON.stringify(d.anchor)}</td>
                          <td className="mono" style={{ fontWeight: 650 }}>{JSON.stringify(d.current)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            )}

            {tab === 'fairness' && (
              run ? (
                <div className="surface-inset" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, alignItems: 'center' }}>
                    {fair && (
                      <>
                        <span className={`status-badge ${fair.tone}`} title={fair.tooltip}>{fair.label}</span>
                        <span className={`status-badge ${fair.vsAnchorTone}`}>{fair.vsAnchorLabel}</span>
                      </>
                    )}
                    {fair?.evalMode && (
                      <span className={`status-badge ${evalModeBadgeTone(fair.evalMode)} mono`}>{fair.evalMode}</span>
                    )}
                    {nf && nf.above !== null && (
                      <span className={`status-badge ${nf.above ? 'ok' : 'warn'}`}>
                        {nf.above ? t(lang, 'aboveNoiseLabel') : t(lang, 'withinNoiseLabel')}
                      </span>
                    )}
                  </div>

                  <div className="kv-grid">
                    <div className="kv-item">
                      <span>{lang === 'zh' ? '多种子标准误 (3× CRN)' : 'Seed Std (3× CRN)'}</span>
                      <strong className="mono">{bpbStd !== null ? `±${fmtNum(bpbStd, 4)} bpb` : '—'}</strong>
                    </div>
                    <div className="kv-item">
                      <span>{t(lang, 'stateTrackWord')}</span>
                      <strong className="mono">{stateScore !== undefined ? fmtPct(stateScore, 1) : '—'}</strong>
                    </div>
                    <div className="kv-item">
                      <span>{t(lang, 'relErrWord')}</span>
                      <strong className="mono">{fmtPct(run.fairness?.rel_flops_err ?? run.rel_flops_err, 2)}</strong>
                    </div>
                    <div className="kv-item">
                      <span>{lang === 'zh' ? '参数相对差' : 'Param Rel Err'}</span>
                      <strong className="mono">
                        {run.fairness?.rel_params_err !== undefined ? fmtPct(run.fairness.rel_params_err, 1) : '—'}
                      </strong>
                    </div>
                  </div>

                  {fair && fair.reasons.length > 0 && (
                    <div className="scope-banner warn">
                      <strong>{lang === 'zh' ? '公平性审计标记：' : 'Audit Flags:'}</strong>{' '}
                      {fair.reasons.map((r) => formatFairnessReason(r, lang)).join(' · ')}
                    </div>
                  )}

                  {mds && (
                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 8, fontSize: 12.5 }}>
                        <span>
                          {lang === 'zh' ? 'MDS-6 六维复合得分' : 'MDS-6 Composite Score'} ({mds.aboveCount}/{mds.totalAxes}{' '}
                          {lang === 'zh' ? '维度高于噪声基线' : 'axes above noise'})
                        </span>
                        <strong className="mono">{mds.composite !== null ? fmtNum(mds.composite, 4) : '—'}</strong>
                      </div>
                      <div className="three-col" style={{ gap: 8 }}>
                        {MDS6_AXES.map((ax) => {
                          const v = mds.axes[ax.key];
                          const pct = v !== null ? Math.max(0, Math.min(100, v * 100)) : 0;
                          return (
                            <div key={ax.key} className="mds6-axis-mini">
                              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5 }}>
                                <span>{lang === 'zh' ? ax.zh : ax.en}</span>
                                <strong className="mono">{v !== null ? fmtNum(v, 3) : '—'}</strong>
                              </div>
                              <div className="mds6-bar-track">
                                <div className="mds6-bar-fill" style={{ width: `${pct}%` }} />
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </div>
              ) : (
                <div className="empty-state">
                  {lang === 'zh'
                    ? '该预设目前收录于 258 架构成本审计目录，暂无 T0-v2 多随机种子实测条目。'
                    : 'Catalog-audited preset (analytical cost verified); no T0-v2 multi-seed run attached.'}
                </div>
              )
            )}

            {tab === 'reproduce' && (
              <div className="surface-inset" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                  <strong style={{ fontSize: 13, color: 'var(--ink-strong)' }}>
                    {lang === 'zh' ? '本地复现与算力审计命令' : 'Local Cost & Inspection Commands'}
                  </strong>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => {
                      navigator.clipboard?.writeText(reproCmd).catch(() => {});
                      setCopiedRepro(true);
                    }}
                  >
                    {copiedRepro ? (lang === 'zh' ? '✓ 已复制' : '✓ Copied') : (lang === 'zh' ? '复制命令' : 'Copy')}
                  </button>
                </div>
                <pre className="code-block">{reproCmd}</pre>
                {preset?.public_url && (
                  <a href={preset.public_url} target="_blank" rel="noreferrer" style={{ fontSize: 12.5 }}>
                    {lang === 'zh' ? '在 GitHub 源码中查看实现 ↗' : 'View Implementation in GitHub ↗'}
                  </a>
                )}
              </div>
            )}
          </>
        )}
      </div>
    </DialogShell>
  );
};
