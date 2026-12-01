import React, { useEffect, useMemo, useState } from 'react';
import { DialogShell } from './DialogShell';
import type { IsoFlopRow, Lang, PresetRecord, Theme } from '../lib/types';
import { t, familyLabel, configLabel } from '../lib/i18n';
import { toneForFamily } from '../lib/palette';
import { fmtBytes, fmtCount, fmtFlops, fmtNum, fmtPct } from '../lib/math';
import {
  comparisonConfig,
  configProvenance,
  differingConfigKeys,
  normalizeMds6Radar,
  normalizeRadar,
  mds6RadarAxes,
  radarAxes,
} from '../lib/compare';
import { TabList } from './TabList';
import { EpistemicBadge } from './EpistemicBadge';

interface CompareModalProps {
  open: boolean;
  names: string[];
  presets: Map<string, PresetRecord>;
  runs: IsoFlopRow[];
  lang: Lang;
  theme: Theme;
  onClose: () => void;
  onRemove: (name: string) => void;
}

type ScaleTab = 'measured_d32' | 'analytical_d128';

const COLORS_LIGHT = ['#1C5B9E', '#9A4523', '#157056'];
const COLORS_DARK = ['#69B1F8', '#F3946C', '#4CD4AA'];

export const CompareModal: React.FC<CompareModalProps> = ({
  open,
  names,
  presets,
  runs,
  lang,
  theme,
  onClose,
  onRemove,
}) => {
  const [scaleTab, setScaleTab] = useState<ScaleTab>('measured_d32');
  const [radarMode, setRadarMode] = useState<'perf' | 'mds6'>('perf');

  const colors = theme === 'dark' ? COLORS_DARK : COLORS_LIGHT;
  const rows = useMemo(
    () =>
      names.map((name, i) => ({
        name,
        color: colors[i % colors.length]!,
        run: runs.find((r) => r.preset === name),
        preset: presets.get(name),
        cfg: comparisonConfig(name, presets, runs),
        prov: configProvenance(name, runs),
      })),
    [names, runs, presets, colors],
  );

  const diffKeys = useMemo(() => differingConfigKeys(rows.map((r) => r.cfg)), [rows]);
  const measuredRows = rows.filter((r) => r.run);

  useEffect(() => {
    if (open && measuredRows.length === 0) {
      setScaleTab('analytical_d128');
    } else if (open && measuredRows.length > 0 && scaleTab !== 'measured_d32' && scaleTab !== 'analytical_d128') {
      setScaleTab('measured_d32');
    }
  }, [open, measuredRows.length]);

  const cx = 180;
  const cy = 145;
  const radius = 86;

  const provLabel = (p: string) =>
    p === 'calibrated'
      ? (lang === 'zh' ? '已校准' : 'calibrated')
      : p === 'catalog'
        ? (lang === 'zh' ? '目录' : 'catalog')
        : p;

  const axisMeta = radarMode === 'perf' ? radarAxes : mds6RadarAxes;
  const angleFor = (i: number) => -Math.PI / 2 + (i * 2 * Math.PI) / axisMeta.length;

  return (
    <DialogShell
      open={open}
      onClose={onClose}
      ariaLabel={lang === 'zh' ? '并排对比矩阵' : 'Architecture Comparison Matrix'}
    >
      <div className="card-head">
        <div>
          <h2 className="card-title">{lang === 'zh' ? '跨维度架构对比矩阵' : 'Cross-Architecture Comparison Matrix'}</h2>
          <p className="card-sub">
            {lang === 'zh'
              ? '严格区分 d=32 T0-v2 实测性能与 d=128 目录成本解析审计，禁止混尺度对比。'
              : 'Scale-locked view isolating d=32 T0-v2 measured metrics from d=128 analytical cost audits.'}
          </p>
        </div>
        <button type="button" className="btn btn-sm" onClick={onClose}>
          {t(lang, 'closeWord')}
        </button>
      </div>

      <div className="sub-toolbar" style={{ marginBottom: 14 }}>
        <div className="chip-list">
          {rows.map((r) => (
            <span key={r.name} className="pill mono" style={{ borderLeft: `3px solid ${r.color}` }}>
              <strong>{r.name}</strong>
              <span>({provLabel(r.prov)})</span>
              <button
                type="button"
                className="dock-slot-remove"
                aria-label={`Remove ${r.name}`}
                onClick={() => onRemove(r.name)}
              >
                ×
              </button>
            </span>
          ))}
        </div>
        <TabList
          ariaLabel="Scale Comparison Scope"
          value={scaleTab}
          onChange={setScaleTab}
          options={[
            { id: 'measured_d32', label: lang === 'zh' ? 'T0-v2 实测 (d=32)' : 'Measured (d=32)', count: measuredRows.length },
            { id: 'analytical_d128', label: lang === 'zh' ? '解析审计 (d=128)' : 'Analytical (d=128)', count: rows.length },
          ]}
        />
      </div>

      {scaleTab === 'measured_d32' ? (
        measuredRows.length < 1 ? (
          <div className="empty-state">
            {lang === 'zh'
              ? '当前选中预设暂无 T0-v2 d=32 实测数据；请切换至「解析审计 (d=128)」查看参数、FLOPs 与 KV 开销对比。'
              : 'Selected entries do not have T0-v2 d=32 runs; switch to Analytical (d=128) to inspect audited costs.'}
          </div>
        ) : (
          <div className="two-col" style={{ marginBottom: 16 }}>
            <div className="surface-inset">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                <EpistemicBadge kind="measured" lang={lang} detail="d=32" />
                <TabList
                  ariaLabel="Radar Axes"
                  value={radarMode}
                  onChange={setRadarMode}
                  options={[
                    { id: 'perf', label: lang === 'zh' ? '性能雷达' : 'Capability' },
                    { id: 'mds6', label: 'MDS-6' },
                  ]}
                />
              </div>
              <svg viewBox="0 0 360 290" style={{ width: '100%', maxWidth: 360, display: 'block', margin: '0 auto' }}>
                {[0.25, 0.5, 0.75, 1].map((ring) => {
                  const pts = axisMeta
                    .map((_, i) => {
                      const a = angleFor(i);
                      return `${cx + radius * ring * Math.cos(a)},${cy + radius * ring * Math.sin(a)}`;
                    })
                    .join(' ');
                  return (
                    <polygon
                      key={ring}
                      points={pts}
                      fill="none"
                      stroke="var(--line-strong)"
                      strokeDasharray={ring < 1 ? '3 3' : undefined}
                    />
                  );
                })}
                {axisMeta.map((ax, i) => {
                  const a = angleFor(i);
                  const lx = cx + (radius + 20) * Math.cos(a);
                  const ly = cy + (radius + 20) * Math.sin(a);
                  return (
                    <g key={ax.key}>
                      <line x1={cx} y1={cy} x2={cx + radius * Math.cos(a)} y2={cy + radius * Math.sin(a)} stroke="var(--line)" />
                      <text
                        x={lx}
                        y={ly}
                        fontSize={10}
                        fill="var(--ink)"
                        textAnchor={Math.cos(a) > 0.25 ? 'start' : Math.cos(a) < -0.25 ? 'end' : 'middle'}
                        dominantBaseline="middle"
                      >
                        {lang === 'zh' ? ax.zh : ax.en}
                      </text>
                    </g>
                  );
                })}
                {measuredRows.map((entry) => {
                  const vals =
                    radarMode === 'perf' ? normalizeRadar(entry.run!, runs) : normalizeMds6Radar(entry.run!);
                  if (vals.every((v) => v === null)) return null;
                  const pts = vals
                    .map((v, i) => {
                      const r = radius * (v ?? 0);
                      const a = angleFor(i);
                      return `${cx + r * Math.cos(a)},${cy + r * Math.sin(a)}`;
                    })
                    .join(' ');
                  return (
                    <polygon
                      key={entry.name}
                      points={pts}
                      fill={entry.color}
                      fillOpacity={0.14}
                      stroke={entry.color}
                      strokeWidth={2}
                    />
                  );
                })}
              </svg>
              {radarMode === 'mds6' && measuredRows.every((entry) => normalizeMds6Radar(entry.run!).every((v) => v === null)) && (
                <div className="empty-state" style={{ marginTop: 8 }}>
                  {lang === 'zh' ? '所选条目的 MDS-6 六维雷达数据暂不可用。' : 'MDS-6 axis diagnostics unavailable for these selected runs.'}
                </div>
              )}
              <div className="constellation-legend" style={{ marginTop: 8, justifyContent: 'center' }}>
                {measuredRows.map((entry) => (
                  <span key={entry.name} className="legend-dot mono">
                    <i style={{ background: entry.color }} />
                    <span>{entry.name}</span>
                  </span>
                ))}
              </div>
            </div>

            <div className="table-wrap">
              <table className="ed-table">
                <thead>
                  <tr>
                    <th>{lang === 'zh' ? 'T0-v2 指标' : 'Measured Metric'}</th>
                    {measuredRows.map((r) => (
                      <th key={r.name} className="mono">{r.name}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>{t(lang, 'valBpb')}</td>
                    {measuredRows.map((r) => <td key={r.name} className="num mono">{fmtNum(r.run!.val_bpb, 4)}</td>)}
                  </tr>
                  <tr>
                    <td>{t(lang, 'mqarAcc')}</td>
                    {measuredRows.map((r) => <td key={r.name} className="num mono">{fmtPct(r.run!.mqar_acc, 1)}</td>)}
                  </tr>
                  <tr>
                    <td>{t(lang, 'inductionAcc')}</td>
                    {measuredRows.map((r) => <td key={r.name} className="num mono">{fmtPct(r.run!.induction_acc, 1)}</td>)}
                  </tr>
                  <tr>
                    <td>{t(lang, 'tokPerSec')}</td>
                    {measuredRows.map((r) => <td key={r.name} className="num mono">{fmtCount(r.run!.tokens_per_sec)}</td>)}
                  </tr>
                  <tr>
                    <td>{t(lang, 'kvPerTok')}</td>
                    {measuredRows.map((r) => <td key={r.name} className="num mono">{fmtBytes(r.run!.kv_or_state_bytes_per_token)}</td>)}
                  </tr>
                  <tr>
                    <td>{t(lang, 'relErrWord')}</td>
                    {measuredRows.map((r) => <td key={r.name} className="num mono">{fmtPct(r.run!.rel_flops_err, 2)}</td>)}
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        )
      ) : (
        <div className="surface-inset" style={{ marginBottom: 16 }}>
          <div style={{ marginBottom: 10 }}>
            <EpistemicBadge kind="analytical" lang={lang} detail={lang === 'zh' ? 'd=128 成本审计' : 'd=128 Cost Audit'} />
          </div>
          <div className="table-wrap">
            <table className="ed-table">
              <thead>
                <tr>
                  <th>{lang === 'zh' ? '结构 / 成本指标' : 'Audited Field'}</th>
                  {rows.map((r) => (
                    <th key={r.name} className="mono">{r.name}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>{t(lang, 'familyWord')}</td>
                  {rows.map((r) => (
                    <td key={r.name}>
                      <span className="legend-dot" style={{ background: toneForFamily(r.preset?.family ?? 'others', theme), marginRight: 6 }} />
                      {familyLabel(r.preset?.family ?? 'others', lang)}
                    </td>
                  ))}
                </tr>
                <tr>
                  <td>{t(lang, 'paramsActive')}</td>
                  {rows.map((r) => (
                    <td key={r.name} className="num mono">{fmtCount(r.preset?.cost_audit?.params_active)}</td>
                  ))}
                </tr>
                <tr>
                  <td>{t(lang, 'paramsTotal')}</td>
                  {rows.map((r) => (
                    <td key={r.name} className="num mono">{fmtCount(r.preset?.cost_audit?.params_total)}</td>
                  ))}
                </tr>
                <tr>
                  <td>{t(lang, 'flopsPerTok')}</td>
                  {rows.map((r) => (
                    <td key={r.name} className="num mono">{fmtFlops(r.preset?.cost_audit?.flops_per_token)}</td>
                  ))}
                </tr>
                <tr>
                  <td>{t(lang, 'kvPerTok')}</td>
                  {rows.map((r) => (
                    <td key={r.name} className="num mono">{fmtBytes(r.preset?.cost_audit?.kv_or_state_bytes_per_token)}</td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div>
        <h3 style={{ margin: '0 0 8px', fontSize: 14, color: 'var(--ink-strong)' }}>
          {lang === 'zh' ? `配置差异字段 (${diffKeys.length})` : `Differing Configuration Fields (${diffKeys.length})`}
        </h3>
        {diffKeys.length === 0 ? (
          <div className="empty-state">{lang === 'zh' ? '所选条目配置字段相同。' : 'No differing config keys.'}</div>
        ) : (
          <div className="table-wrap" style={{ maxHeight: 240 }}>
            <table className="ed-table">
              <thead>
                <tr>
                  <th>{lang === 'zh' ? '字段' : 'Field'}</th>
                  {rows.map((r) => <th key={r.name} className="mono">{r.name}</th>)}
                </tr>
              </thead>
              <tbody>
                {diffKeys.slice(0, 32).map((key) => (
                  <tr key={String(key)}>
                    <td className="mono">{String(key)}</td>
                    {rows.map((r) => {
                      const val = (r.cfg as Record<string, unknown>)[String(key)];
                      const str = typeof val === 'string' ? configLabel(val, lang) : JSON.stringify(val);
                      return <td key={r.name} className="mono">{str ?? '—'}</td>;
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </DialogShell>
  );
};
