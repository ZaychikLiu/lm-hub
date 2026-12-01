import React, { useEffect, useMemo, useState } from 'react';
import type {
  AblationArm,
  AblationSuite,
  ConjectureLab,
  Lang,
  Theme,
  VerticalTracks,
} from '../lib/types';
import { configLabel, t } from '../lib/i18n';
import {
  extractNoiseFloor,
  extractSeedStd,
  resolveFairnessDisplay,
} from '../lib/tracks';
import { fmtCount, fmtFlops, fmtNum, fmtPct, fmtSigned } from '../lib/math';
import { fuzzyMatch } from '../lib/routes';
import { TabList } from './TabList';
import { EpistemicBadge } from './EpistemicBadge';
import { TermTooltip } from './TermTooltip';

interface AblationsViewProps {
  suitesInput: Record<string, AblationSuite> | AblationSuite[];
  labs?: ConjectureLab[];
  verticalTracks?: VerticalTracks | null;
  labsLoading?: boolean;
  initialSub?: string;
  initialSuiteId?: string | null;
  initialLabId?: string | null;
  lang: Lang;
  theme: Theme;
  onSelectLab?: (lab: ConjectureLab) => void;
  onRequestLabs?: () => void;
  onSubChange?: (sub: string) => void;
}

type AblationsSub = 'suites' | 'labs' | 'tracks';

const SUITE_ZH_DESCRIPTIONS: Record<string, string> = {
  short_conv_placement: '在同一 GDN 骨架上仅改变短卷积位置或算子（Q/K/V/输出投影与动态门控）。',
  hybrid_ratio: '固定 8 层全使用 NoPE，使 7:1 混合比例精确落地。',
  attention_modifiers: '每次仅加入单一注意力修饰包；Smear+Backout 作为联合包测试。',
  residual_highways: '固定稠密骨架与归一化，对比不同深度残差通道机制。',
  attnres_2x2x2_factorial: '8 个析因单元与 12 条单因子边；相对锚点差值不等同于主效应因果。',
  moe_balancing: '固定专家容量；在 Aux-Loss 基线上切换无辅助损失与共享专家池。',
  loop_depth_triple_aligned: '固定 4 物理层参数预算，沿等效深度 R 与三重对齐维度扫描循环策略。',
  moe_routing_policy: '固定专家容量与路由策略对照。',
  optimizer_comparison: '固定 Dense GQA 骨架，在等预算下对照核心矩阵与一阶优化器。',
  linear_families_isoflop: '在等 FLOPs 约束下横向比较主要线性注意力与状态空间家族。',
  sparse_and_kv_families: '在等算力约束下横向比较稀疏注意力、MLA、TPA 与跨层 KV 共享机制。',
  looped_moe_design_space: '探索循环深度与混合专家正交组合的设计空间及三重对齐边界。',
  loop_moe_2x2_factorial: '循环步数、MoE 路由共享与激活参数的 2x2 析因对照。',
  residual_highways_x_looped_moe: '在循环 MoE 骨架上交叉测试残差通道机制。',
  cross_axis_hybrid_and_memory_loop_moe: '跨轴测试混合层比例、外部记忆与循环 MoE 的协同与干扰效应。',
  moe_residual_240tpp: '在 240 TPP 高令牌比例与等 FLOPs 预算下对比 MoE 骨架上的残差通道设计。',
  canon_shortconv_ablation: '对照位置化 Canon ABCD 卷积与短卷积（包括输出投影卷积及动态门控）对线性/注意力的收益。',
  pe_longctx_ablation: '在固定骨架与等 FLOPs 约束下，对比 RoPE、iRoPE、SSMax、YaRN mscale 与 NoPE 的长上下文位置外推表现。',
  norm_ffn_ablation: '在等 FLOPs 约束下对比 RMSNorm、GatedNorm 与 SwiGLU、ReLU²、SiTU-GLU、PowLU 等归一化与前馈组合。',
  precision_kv_quant_ablation: '对照 FP32、FP8、MXFP8、MXFP4+RHT、NVFP4 与因果 KV 量化对输出失真、饱和率及困惑度的影响。',
  optimizer_pion_horizon_ablation: '在等步数与不同训练时程下对比 Pion 保谱正交优化器与 MuonH、Muon 及 AdamW 的收敛与权重范数轨迹。',
};

function extractDeltaCi(arm: AblationArm, shiftDelta: number): { low: number; high: number } | null {
  const dc = arm.delta_ci_95;
  if (dc && typeof dc.ci_low === 'number' && typeof dc.ci_high === 'number') {
    return { low: dc.ci_low + shiftDelta, high: dc.ci_high + shiftDelta };
  }
  const pb = arm.paired_bootstrap;
  if (pb && typeof pb.ci_low === 'number' && typeof pb.ci_high === 'number') {
    return { low: pb.ci_low + shiftDelta, high: pb.ci_high + shiftDelta };
  }
  const se = dc?.std_error ?? pb?.std_error ?? extractSeedStd(arm, 'val_bpb');
  if (se !== null && se > 0) {
    const half = 1.96 * se;
    return { low: arm.delta_val_bpb + shiftDelta - half, high: arm.delta_val_bpb + shiftDelta + half };
  }
  return null;
}

export const AblationsView: React.FC<AblationsViewProps> = ({
  suitesInput,
  labs = [],
  verticalTracks,
  labsLoading = false,
  initialSub,
  initialSuiteId,
  initialLabId,
  lang,
  theme,
  onRequestLabs,
  onSubChange,
}) => {
  const suites = useMemo(
    () => (Array.isArray(suitesInput) ? suitesInput : Object.values(suitesInput ?? {})),
    [suitesInput],
  );

  const [sub, setSub] = useState<AblationsSub>(() => {
    if (initialLabId || initialSub === 'labs') return 'labs';
    if (initialSub === 'tracks') return 'tracks';
    return 'suites';
  });
  const [suiteQuery, setSuiteQuery] = useState('');
  const [selectedSuiteId, setSelectedSuiteId] = useState<string>(() =>
    initialSuiteId && suites.some((s) => s.suite === initialSuiteId)
      ? initialSuiteId
      : suites[0]?.suite ?? '',
  );
  const [customAnchorArm, setCustomAnchorArm] = useState<string | null>(null);
  const [hoveredArm, setHoveredArm] = useState<string | null>(null);

  const [labCategory, setLabCategory] = useState<string>('all');
  const [labQuery, setLabQuery] = useState('');
  const [selectedLabId, setSelectedLabId] = useState<string>(initialLabId ?? '');

  useEffect(() => {
    if (initialSuiteId && suites.some((s) => s.suite === initialSuiteId)) {
      setSelectedSuiteId(initialSuiteId);
      setCustomAnchorArm(null);
      setSub('suites');
    }
  }, [initialSuiteId, suites]);

  useEffect(() => {
    if (initialLabId) {
      setSelectedLabId(initialLabId);
      setSub('labs');
      onRequestLabs?.();
    }
  }, [initialLabId, onRequestLabs]);

  useEffect(() => {
    if ((sub === 'labs' || sub === 'tracks') && !labs.length && !labsLoading) {
      onRequestLabs?.();
    }
  }, [sub, labs.length, labsLoading, onRequestLabs]);

  const filteredSuites = useMemo(() => {
    const q = suiteQuery.trim();
    if (!q) return suites;
    return suites.filter((s) => fuzzyMatch(q, `${s.suite} ${s.title} ${s.axis} ${s.anchor_arm}`));
  }, [suites, suiteQuery]);

  const activeSuite = useMemo(
    () => filteredSuites.find((s) => s.suite === selectedSuiteId) ?? filteredSuites[0] ?? null,
    [filteredSuites, selectedSuiteId],
  );

  const effectiveAnchorName = useMemo(() => {
    if (!activeSuite) return '';
    if (customAnchorArm && activeSuite.results.some((r) => r.arm === customAnchorArm)) {
      return customAnchorArm;
    }
    return activeSuite.anchor_arm;
  }, [activeSuite, customAnchorArm]);

  const activeAnchorArm = useMemo(() => {
    if (!activeSuite) return undefined;
    return activeSuite.results.find((r) => r.arm === effectiveAnchorName) ?? activeSuite.results[0];
  }, [activeSuite, effectiveAnchorName]);

  const isOriginalAnchor = Boolean(activeSuite && effectiveAnchorName === activeSuite.anchor_arm);

  const deltaRows = useMemo(() => {
    if (!activeSuite) return [];

    return activeSuite.results.map((arm) => {
      const deltaBpb = activeAnchorArm ? arm.val_bpb - activeAnchorArm.val_bpb : arm.delta_val_bpb;
      const ci = arm.arm === effectiveAnchorName
        ? { low: 0, high: 0 }
        : isOriginalAnchor
          ? extractDeltaCi(arm, 0)
          : null;
      const nf = extractNoiseFloor(arm);
      const suiteNf = extractNoiseFloor({ noise_floor: activeSuite.noise_floor });
      const deltaBand = nf.deltaBand ?? suiteNf.deltaBand ?? null;
      return {
        arm,
        deltaBpb,
        ci,
        deltaBand,
        isAnchor: arm.arm === effectiveAnchorName,
      };
    });
  }, [activeSuite, activeAnchorArm, effectiveAnchorName, isOriginalAnchor]);

  const hasExtrap = useMemo(
    () => Boolean(activeSuite?.results.some((r) => typeof r.extrap_val_bpb === 'number')),
    [activeSuite],
  );

  const forestGeometry = useMemo(() => {
    if (!deltaRows.length) return { minX: -0.05, maxX: 0.05, band: 0 };
    const xs: number[] = [0];
    let maxBand = 0;
    for (const row of deltaRows) {
      xs.push(row.deltaBpb);
      if (row.ci) {
        xs.push(row.ci.low, row.ci.high);
      }
      if (row.deltaBand && row.deltaBand > maxBand) {
        maxBand = row.deltaBand;
      }
    }
    if (maxBand > 0) xs.push(-maxBand, maxBand);
    const lo = Math.min(...xs);
    const hi = Math.max(...xs);
    const span = Math.max(0.02, hi - lo);
    return { minX: lo - span * 0.14, maxX: hi + span * 0.14, band: maxBand };
  }, [deltaRows]);

  const labCategories = useMemo(() => {
    const set = new Set<string>();
    for (const l of labs) set.add(l.category || 'numerics');
    return ['all', ...Array.from(set)];
  }, [labs]);

  const filteredLabs = useMemo(() => {
    return labs.filter((l) => {
      if (labCategory !== 'all' && l.category !== labCategory) return false;
      if (labQuery.trim()) {
        const title = lang === 'zh' && l.zh_title ? l.zh_title : l.title;
        return fuzzyMatch(labQuery, `${l.id} ${title} ${l.hypothesis} ${l.category}`);
      }
      return true;
    });
  }, [labs, labCategory, labQuery, lang]);

  const activeLab = useMemo(
    () => filteredLabs.find((l) => l.id === selectedLabId) ?? filteredLabs[0] ?? null,
    [filteredLabs, selectedLabId],
  );

  const fW = 680;
  const fRowH = 32;
  const fPad = { l: 192, r: 92, t: 24, b: 38 };
  const fH = Math.max(168, fPad.t + fPad.b + deltaRows.length * fRowH);
  const fMapX = (v: number) =>
    fPad.l + ((v - forestGeometry.minX) / Math.max(1e-6, forestGeometry.maxX - forestGeometry.minX)) * (fW - fPad.l - fPad.r);
  const forestTicks = useMemo(() => {
    const { minX, maxX } = forestGeometry;
    const raw = [minX, minX / 2, 0, maxX / 2, maxX];
    const filtered: number[] = [];
    for (const v of raw) {
      if (filtered.every((prev) => Math.abs(fMapX(v) - fMapX(prev)) > 48)) {
        filtered.push(v);
      }
    }
    return filtered;
  }, [forestGeometry]);

  return (
    <section className="section-block">
      <div className="section-head">
        <div>
          <div className="section-eyebrow">02 / {t(lang, 'ablEyebrow')}</div>
          <h1>{lang === 'zh' ? '单变量受控消融与确定性实验室' : 'Controlled Ablations & Deterministic Labs'}</h1>
          <p className="section-desc">
            {lang === 'zh'
              ? '每套消融严格锁定除单因子外的全部超参数与种子；支持点击任意实验臂重设 ΔBPB 对照锚点。'
              : 'Every ablation locks seeds, data order, and matched FLOPs except the manipulated factor. Click any arm to dynamically re-anchor ΔBPB.'}
          </p>
        </div>
        <EpistemicBadge kind="measured" lang={lang} detail={`${suites.length} ${lang === 'zh' ? '套消融' : 'suites'}`} />
      </div>

      <div className="sub-toolbar">
        <TabList
          ariaLabel="Ablations Workspace Views"
          value={sub}
          onChange={(next) => {
            setSub(next);
            onSubChange?.(next);
            if (next !== 'suites') onRequestLabs?.();
          }}
          options={[
            { id: 'suites', label: t(lang, 'suitesHeading'), count: suites.length },
            { id: 'labs', label: t(lang, 'labsHeading'), count: labs.length || 45 },
            { id: 'tracks', label: t(lang, 'tracksHeading') },
          ]}
        />
      </div>

      {sub === 'suites' && suites.length > 0 && (
        <div className="ablation-shell">
          <aside className="ablation-sidebar" aria-label={t(lang, 'suitesHeading')}>
            <input
              type="search"
              aria-label={lang === 'zh' ? '筛选消融套件' : 'Filter ablation suites'}
              placeholder={lang === 'zh' ? '筛选消融套件...' : `Filter ${suites.length} suites...`}
              value={suiteQuery}
              onChange={(e) => setSuiteQuery(e.target.value)}
            />
            {filteredSuites.map((s) => {
              const active = activeSuite?.suite === s.suite;
              return (
                <button
                  key={s.suite}
                  type="button"
                  className={`suite-nav-btn ${active ? 'active' : ''}`}
                  onClick={() => {
                    setSelectedSuiteId(s.suite);
                    setCustomAnchorArm(null);
                  }}
                >
                  <span className="suite-nav-title">{s.title || s.suite}</span>
                  <span className="suite-nav-meta mono">
                    <span>{s.results.length} {lang === 'zh' ? '臂' : 'arms'}</span>
                    <span>·</span>
                    <span>{s.anchor_arm}</span>
                  </span>
                </button>
              );
            })}
          </aside>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 16, minWidth: 0 }}>
            {filteredSuites.length > 0 && (
              <select
                className="ablation-mobile-select"
                aria-label={t(lang, 'suitesHeading')}
                value={activeSuite?.suite ?? ''}
                onChange={(e) => {
                  setSelectedSuiteId(e.target.value);
                  setCustomAnchorArm(null);
                }}
              >
                {filteredSuites.map((s) => (
                  <option key={s.suite} value={s.suite}>
                    {(s.title || s.suite)} ({s.results.length} {lang === 'zh' ? '臂' : 'arms'})
                  </option>
                ))}
              </select>
            )}

            {activeSuite ? (
              <div className="card">
                <div className="card-head">
                  <div>
                    <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap', marginBottom: 4 }}>
                      <span className="pill mono">{activeSuite.suite}</span>
                      <span className="pill">{activeSuite.axis}</span>
                      {!isOriginalAnchor && (
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() => setCustomAnchorArm(null)}
                        >
                          {lang === 'zh' ? `恢复默认锚点 (${activeSuite.anchor_arm})` : `Reset Anchor (${activeSuite.anchor_arm})`}
                        </button>
                      )}
                    </div>
                    <h2 className="card-title">{activeSuite.title}</h2>
                    <p className="card-sub">
                      {lang === 'zh'
                        ? activeSuite.zh_description ?? SUITE_ZH_DESCRIPTIONS[activeSuite.suite] ?? activeSuite.description
                        : activeSuite.description}
                    </p>
                    {!isOriginalAnchor && (
                      <p style={{ margin: '6px 0 0', fontSize: 12, color: 'var(--warn)' }}>
                        {lang === 'zh'
                          ? `当前已重设为自定义锚点；95% 配对置信区间仅针对默认锚点 (${activeSuite.anchor_arm}) 计算。`
                          : `Re-anchored to ${effectiveAnchorName}; paired 95% CIs are defined only against the default suite anchor (${activeSuite.anchor_arm}).`}
                      </p>
                    )}
                  </div>
                  <span className="pill mono">{t(lang, 'anchorWord')}: {effectiveAnchorName}</span>
                </div>

              {/* Cochrane Forest / Lollipop ΔBPB Plot */}
              <div className="surface-inset" style={{ marginBottom: 14 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 6 }}>
                  <strong style={{ fontSize: 13, color: 'var(--ink-strong)' }}>
                    <TermTooltip term="crn" lang={lang}>
                      {lang === 'zh' ? 'ΔBPB 森林误差图（相对当前锚点）' : 'ΔBPB Forest Plot vs Selected Anchor'}
                    </TermTooltip>
                  </strong>
                  <span style={{ fontSize: 12, color: 'var(--muted)' }}>{t(lang, 'forestReanchorHint')}</span>
                </div>

                <div className="plot-shell">
                  <svg
                    viewBox={`0 0 ${fW} ${fH}`}
                    style={{ width: '100%', minWidth: 460, height: 'auto', display: 'block' }}
                    role="img"
                    aria-label={activeSuite.title}
                  >
                    {/* Shaded random-chance delta noise band centered at 0 */}
                    {forestGeometry.band > 0 && (
                      <rect
                        x={fMapX(-forestGeometry.band)}
                        y={fPad.t}
                        width={Math.max(2, fMapX(forestGeometry.band) - fMapX(-forestGeometry.band))}
                        height={fH - fPad.t - fPad.b}
                        fill="var(--warn-tint)"
                      />
                    )}
                    {/* Zero reference vertical line */}
                    <line
                      x1={fMapX(0)}
                      y1={fPad.t - 4}
                      x2={fMapX(0)}
                      y2={fH - fPad.b}
                      stroke="var(--ink-soft)"
                      strokeDasharray="4 3"
                      strokeWidth={1.5}
                    />
                    <text x={fMapX(0)} y={14} textAnchor="middle" fontSize={11} fill="var(--muted)">
                      {t(lang, 'forestZeroDelta')}
                    </text>

                    {deltaRows.map((row, idx) => {
                      const cy = fPad.t + idx * fRowH + fRowH / 2;
                      const x = fMapX(row.deltaBpb);
                      const fair = resolveFairnessDisplay(row.arm, lang);
                      const col = row.isAnchor
                        ? 'var(--cta)'
                        : row.deltaBpb < 0 && (!row.ci || row.ci.high < 0)
                          ? 'var(--ok)'
                          : row.deltaBpb > 0 && (!row.ci || row.ci.low > 0)
                            ? 'var(--err)'
                            : 'var(--info)';
                      const isHov = hoveredArm === row.arm.arm;
                      return (
                        <g
                          key={row.arm.arm}
                          style={{ cursor: 'pointer' }}
                          tabIndex={0}
                          role="button"
                          aria-label={`${row.arm.arm}: ${row.isAnchor ? 'anchor 0.0000' : fmtSigned(row.deltaBpb, 4)}`}
                          onMouseEnter={() => setHoveredArm(row.arm.arm)}
                          onMouseLeave={() => setHoveredArm(null)}
                          onClick={() => setCustomAnchorArm(row.arm.arm)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.preventDefault();
                              setCustomAnchorArm(row.arm.arm);
                            }
                          }}
                        >
                          <rect
                            x={4}
                            y={cy - fRowH / 2 + 2}
                            width={fW - 8}
                            height={fRowH - 4}
                            rx={4}
                            fill={row.isAnchor ? 'var(--cta-tint)' : isHov ? 'var(--surface)' : 'transparent'}
                          />
                          <text
                            x={fPad.l - 10}
                            y={cy}
                            textAnchor="end"
                            dominantBaseline="middle"
                            fontSize={12}
                            fontWeight={row.isAnchor ? 700 : 500}
                            fill={fair.protocolValid ? 'var(--ink-strong)' : 'var(--muted)'}
                          >
                            {row.arm.arm.length > 26 ? `${row.arm.arm.slice(0, 24)}…` : row.arm.arm}
                          </text>
                          <line x1={fMapX(0)} y1={cy} x2={x} y2={cy} stroke={col} strokeWidth={1.6} opacity={0.45} />
                          {row.ci && !row.isAnchor && (
                            <>
                              <line
                                x1={fMapX(row.ci.low)}
                                y1={cy}
                                x2={fMapX(row.ci.high)}
                                y2={cy}
                                stroke={col}
                                strokeWidth={2.2}
                              />
                              <line x1={fMapX(row.ci.low)} y1={cy - 4} x2={fMapX(row.ci.low)} y2={cy + 4} stroke={col} strokeWidth={1.6} />
                              <line x1={fMapX(row.ci.high)} y1={cy - 4} x2={fMapX(row.ci.high)} y2={cy + 4} stroke={col} strokeWidth={1.6} />
                            </>
                          )}
                          <circle
                            cx={x}
                            cy={cy}
                            r={row.isAnchor ? 5.5 : 4.5}
                            fill={col}
                            stroke="var(--surface)"
                            strokeWidth={1.5}
                          />
                          <text
                            x={fW - fPad.r + 10}
                            y={cy}
                            dominantBaseline="middle"
                            fontSize={11.5}
                            fontFamily="var(--font-mono)"
                            fill={col}
                            fontWeight={650}
                          >
                            {row.isAnchor ? '0.0000' : fmtSigned(row.deltaBpb, 4)}
                          </text>
                        </g>
                      );
                    })}

                    {forestTicks.map((tv) => {
                      const tx = fMapX(tv);
                      return (
                        <g key={`tick-${tv.toFixed(5)}`}>
                          <line x1={tx} y1={fH - fPad.b} x2={tx} y2={fH - fPad.b + 4} stroke="var(--line-strong)" />
                          <text x={tx} y={fH - fPad.b + 14} textAnchor="middle" fontSize={10} fontFamily="var(--font-mono)" fill="var(--muted)">
                            {tv === 0 ? '0' : fmtSigned(tv, 3)}
                          </text>
                        </g>
                      );
                    })}
                    <text x={fPad.l} y={fH - 6} fontSize={11} fill="var(--ok)">{t(lang, 'betterBpb')}</text>
                    <text x={fW - fPad.r} y={fH - 6} textAnchor="end" fontSize={11} fill="var(--err)">{t(lang, 'worseBpb')}</text>
                  </svg>
                </div>
              </div>

              <div className="table-wrap">
                <table className="ed-table">
                  <thead>
                    <tr>
                      <th>{t(lang, 'armWord')}</th>
                      <th>{lang === 'zh' ? '公平性 / 相对锚点' : 'Protocol / vs Anchor'}</th>
                      <th className="num">{t(lang, 'valBpb')}</th>
                      <th className="num">ΔBPB</th>
                      <th className="num">{lang === 'zh' ? '95% 配对 CI' : '95% Paired CI'}</th>
                      {hasExtrap && <th className="num">{lang === 'zh' ? '2× 外推 BPB' : '2× Extrap BPB'}</th>}
                      <th className="num">{t(lang, 'mqarAcc')}</th>
                      <th className="num">{t(lang, 'paramsActive')}</th>
                      <th className="num">{t(lang, 'flopsPerTok')}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {deltaRows.map(({ arm, deltaBpb, ci, isAnchor }) => {
                      const fair = resolveFairnessDisplay(arm, lang);
                      return (
                        <tr
                          key={arm.arm}
                          className={isAnchor ? 'row-selected' : undefined}
                        >
                          <td className="mono" style={{ fontWeight: isAnchor ? 700 : 550 }}>
                            <button
                              type="button"
                              className="row-anchor-btn mono"
                              style={{ fontWeight: isAnchor ? 700 : 550 }}
                              onClick={() => setCustomAnchorArm(arm.arm)}
                            >
                              {arm.arm}
                            </button>
                          </td>
                          <td>
                            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                              <span className={`status-badge ${fair.tone}`} title={fair.tooltip}>{fair.label}</span>
                              <span className={`status-badge ${isAnchor ? 'anchor' : fair.vsAnchorTone}`}>
                                {isAnchor ? (lang === 'zh' ? '当前锚点' : 'ANCHOR') : fair.vsAnchorLabel}
                              </span>
                            </div>
                          </td>
                          <td className="num mono">{fmtNum(arm.val_bpb, 4)}</td>
                          <td
                            className="num mono"
                            style={{ fontWeight: 650, color: isAnchor ? 'var(--muted)' : deltaBpb <= 0 ? 'var(--ok)' : 'var(--err)' }}
                          >
                            {isAnchor ? '0.0000' : fmtSigned(deltaBpb, 4)}
                          </td>
                          <td className="num mono">
                            {isAnchor
                              ? '—'
                              : ci
                                ? `[${fmtNum(ci.low, 3)}, ${fmtNum(ci.high, 3)}]`
                                : '—'}
                          </td>
                          {hasExtrap && (
                            <td className="num mono">
                              {typeof arm.extrap_val_bpb === 'number' ? fmtNum(arm.extrap_val_bpb, 4) : '—'}
                            </td>
                          )}
                          <td className="num mono">{fmtPct(arm.mqar_acc, 1)}</td>
                          <td className="num mono">{fmtCount(arm.params_active)}</td>
                          <td className="num mono">{fmtFlops(arm.flops_per_token)}</td>
                        </tr>
                      );
                    })}
                </tbody>
                </table>
              </div>
            </div>
            ) : (
              <div className="empty-state">{t(lang, 'noResults')}</div>
            )}
          </div>
        </div>
      )}

      {sub === 'labs' && (
        <div className="ablation-shell">
          <aside className="ablation-sidebar" aria-label={t(lang, 'labsHeading')}>
            <input
              type="search"
              aria-label={lang === 'zh' ? '筛选实验室' : 'Filter hypothesis labs'}
              placeholder={lang === 'zh' ? `筛选 ${labs.length || 45} 项实验室...` : `Filter ${labs.length || 45} labs...`}
              value={labQuery}
              onChange={(e) => setLabQuery(e.target.value)}
            />
            <div className="chip-list">
              {labCategories.map((cat) => (
                <button
                  key={cat}
                  type="button"
                  className={`family-chip ${labCategory === cat ? 'active' : ''}`}
                  onClick={() => setLabCategory(cat)}
                >
                  {cat === 'all' ? t(lang, 'categoryAll') : configLabel(cat, lang)}
                </button>
              ))}
            </div>
            {labsLoading && !labs.length ? (
              <div className="empty-state">{lang === 'zh' ? '加载实验数据...' : 'Loading labs...'}</div>
            ) : (
              filteredLabs.map((l) => {
                const title = lang === 'zh' && l.zh_title ? l.zh_title : l.title;
                return (
                  <button
                    key={l.id}
                    type="button"
                    className={`suite-nav-btn ${activeLab?.id === l.id ? 'active' : ''}`}
                    onClick={() => setSelectedLabId(l.id)}
                  >
                    <span className="suite-nav-title">{title}</span>
                    <span className="suite-nav-meta mono">
                      <span>{configLabel(l.category, lang)}</span>
                      <span>·</span>
                      <span>{configLabel(l.verdict, lang)}</span>
                    </span>
                  </button>
                );
              })
            )}
          </aside>

          <div className="card">
            {filteredLabs.length > 0 && (
              <select
                className="ablation-mobile-select"
                aria-label={t(lang, 'labsHeading')}
                value={activeLab?.id ?? ''}
                onChange={(e) => setSelectedLabId(e.target.value)}
                style={{ marginBottom: 12 }}
              >
                {filteredLabs.map((l) => (
                  <option key={l.id} value={l.id}>
                    {lang === 'zh' && l.zh_title ? l.zh_title : l.title}
                  </option>
                ))}
              </select>
            )}
            {activeLab ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
                <div className="card-head" style={{ marginBottom: 0 }}>
                  <div>
                    <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 4 }}>
                      <span className="pill mono">{activeLab.id}</span>
                      <span className="pill">{configLabel(activeLab.category, lang)}</span>
                      <span className={`status-badge ${activeLab.verdict === 'verified' ? 'ok' : activeLab.verdict === 'falsified' ? 'err' : 'info'}`}>
                        {configLabel(activeLab.verdict, lang)}
                      </span>
                    </div>
                    <h2 className="card-title">
                      {lang === 'zh' && activeLab.zh_title ? activeLab.zh_title : activeLab.title}
                    </h2>
                  </div>
                </div>

                <div className="three-col">
                  <div className="surface-inset">
                    <strong style={{ fontSize: 12.5, color: 'var(--ink-strong)' }}>{t(lang, 'hypothesisWord')}</strong>
                    <p style={{ margin: '5px 0 0', fontSize: 13 }}>{activeLab.hypothesis}</p>
                  </div>
                  <div className="surface-inset">
                    <strong style={{ fontSize: 12.5, color: 'var(--ink-strong)' }}>{t(lang, 'controlsWord')}</strong>
                    <p style={{ margin: '5px 0 0', fontSize: 13 }}>{activeLab.controls}</p>
                  </div>
                  <div className="surface-inset">
                    <strong style={{ fontSize: 12.5, color: 'var(--ink-strong)' }}>{t(lang, 'caveatWord')}</strong>
                    <p style={{ margin: '5px 0 0', fontSize: 13 }}>{activeLab.caveat}</p>
                  </div>
                </div>

                <div>
                  <h3 style={{ margin: '0 0 8px', fontSize: 13.5, color: 'var(--ink-strong)' }}>
                    {lang === 'zh' ? '关键测量读数' : 'Measured Telemetry Readouts'}
                  </h3>
                  <div className="kv-grid">
                    {Object.entries(activeLab.metrics ?? {}).slice(0, 12).map(([k, v]) => (
                      <div key={k} className="kv-item">
                        <span className="mono">{k}</span>
                        <strong className="mono" style={{ fontSize: 12.5 }}>
                          {typeof v === 'number'
                            ? fmtNum(v, 4)
                            : typeof v === 'boolean'
                              ? (lang === 'zh' ? (v ? '是' : '否') : String(v))
                              : JSON.stringify(v).slice(0, 48)}
                        </strong>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            ) : (
              <div className="empty-state">{t(lang, 'noResults')}</div>
            )}
          </div>
        </div>
      )}

      {sub === 'tracks' && (
        verticalTracks ? (
          <div className="two-col">
            <div className="card">
              <div className="card-head">
                <div>
                  <h2 className="card-title">{t(lang, 'dlmTitle')}</h2>
                  <p className="card-sub">{verticalTracks.dlm_multiepoch.interpretation}</p>
                </div>
                <span className="pill mono">
                  {verticalTracks.dlm_multiepoch.epochs} {lang === 'zh' ? '轮' : 'epochs'} × {verticalTracks.dlm_multiepoch.steps_per_epoch} {lang === 'zh' ? '步' : 'steps'}
                </span>
              </div>
              {verticalTracks.multimodal_demo && (
                <div className="surface-inset">
                  <strong style={{ fontSize: 13 }}>{lang === 'zh' ? '原生多模态参考赛道' : 'Multimodal Reference Track'}</strong>
                  <div className="kv-grid" style={{ marginTop: 8 }}>
                    <div className="kv-item"><span>{lang === 'zh' ? '预设' : 'Preset'}</span><strong className="mono">{verticalTracks.multimodal_demo.preset}</strong></div>
                    <div className="kv-item"><span>{lang === 'zh' ? '损失' : 'Loss'}</span><strong className="mono">{fmtNum(verticalTracks.multimodal_demo.loss, 4)}</strong></div>
                    <div className="kv-item"><span>{lang === 'zh' ? '视觉 / 文本词元' : 'Vision / Text Tokens'}</span><strong className="mono">{verticalTracks.multimodal_demo.vision_tokens} / {verticalTracks.multimodal_demo.text_tokens}</strong></div>
                  </div>
                </div>
              )}
            </div>

            <div className="card">
              <div className="card-head">
                <div>
                  <h2 className="card-title">{lang === 'zh' ? 'RLVR 重要性修正与 Gym 验证' : 'RLVR Off-Policy Correction & Gym Track'}</h2>
                </div>
              </div>
              <div className="table-wrap" style={{ marginBottom: 12 }}>
                <table className="ed-table">
                  <thead>
                    <tr>
                      <th>{t(lang, 'algorithmWord')}</th>
                      <th>{t(lang, 'tisWord')}</th>
                      <th className="num">{t(lang, 'noiseWord')}</th>
                      <th className="num">{t(lang, 'rewardWord')}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {verticalTracks.rlvr_compare.map((row, idx) => (
                      <tr key={`${row.algorithm}-${idx}`}>
                        <td className="mono">{row.algorithm}</td>
                        <td>
                          <span className={`status-badge ${row.use_tis ? 'ok' : 'info'}`}>
                            {row.use_tis ? t(lang, 'tisOn') : t(lang, 'tisOff')}
                          </span>
                        </td>
                        <td className="num mono">{fmtNum(row.mismatch_noise, 3)}</td>
                        <td className="num mono">{fmtNum(row.final_metrics?.reward ?? row.final_metrics?.mean_reward ?? 0, 3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="surface-inset" style={{ fontSize: 12.5 }}>
                <strong>{t(lang, 'gymTitle')}:</strong>{' '}
                <span className="status-badge ok">{verticalTracks.gym_demo.status}</span>{' '}
                {lang === 'zh' ? 'HMAC 已验签：' : 'HMAC verified:'}{' '}
                <strong className="mono">
                  {lang === 'zh'
                    ? (verticalTracks.gym_demo.evidence_verified ? '是' : '否')
                    : String(verticalTracks.gym_demo.evidence_verified)}
                </strong>
              </div>
            </div>
          </div>
        ) : (
          <div className="empty-state">{lang === 'zh' ? '正在加载垂直赛道数据...' : 'Loading vertical tracks...'}</div>
        )
      )}
    </section>
  );
};
