import { useMemo } from 'react';
import type { Lang, MuPData, MuPWidthRow, ScalingModel } from '../lib/types';
import { t } from '../lib/i18n';
import { fmtCount, fmtNum } from '../lib/math';
import { EpistemicBadge } from './EpistemicBadge';
import { TermTooltip } from './TermTooltip';

export function IsoWidthMupPanel({ scaling, scalingScope, mup, lang }: { scaling: ScalingModel[]; scalingScope?: string; mup: MuPData; lang: Lang }) {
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


return (
          <div className="two-col">
            <div className="card">
              <h2 style={{ margin: '0 0 8px', fontSize: 16, color: 'var(--ink-strong)' }}>
                {t(lang, 'scalingHeading')}
              </h2>
              <svg viewBox={`0 0 ${sw} ${sh}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
                <line x1={spad.l} y1={sh - spad.b} x2={sw - spad.r} y2={sh - spad.b} stroke="var(--line)" />
                <line x1={spad.l} y1={spad.t} x2={spad.l} y2={sh - spad.b} stroke="var(--line)" />
                {scaling.map((model, idx) => {
                  const stroke = ['var(--blue)', 'var(--purple)', 'var(--emerald)'][idx % 3] ?? 'var(--blue)';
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
                <text x={sw / 2} y={sh - 8} textAnchor="middle" fontSize={12} fill="var(--muted)">
                  {lang === 'zh' ? '参数量 N（对数）' : 'Parameters N (log)'}
                </text>
                <text x={sw - spad.r} y={sh - 8} textAnchor="end" fontSize={12} fill="var(--muted)">{fmtCount(maxN)}</text>
                <text x={spad.l - 8} y={spad.t + 10} textAnchor="end" fontSize={12} fill="var(--muted)">{fmtNum(maxL, 2)}</text>
                <text x={spad.l - 8} y={sh - spad.b - 4} textAnchor="end" fontSize={12} fill="var(--muted)">{fmtNum(minL, 2)}</text>
              </svg>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, marginTop: 8, fontSize: 12.5 }}>
                {scaling.map((m, idx) => (
                  <span key={m.preset} style={{ color: ['var(--blue)', 'var(--purple)', 'var(--emerald)'][idx % 3] ?? 'var(--blue)' }}>
                    ● <strong className="mono">{m.preset}</strong> R²={fmtNum(m.fit?.r2, 3)}
                  </span>
                ))}
              </div>
              {scalingScope && <div className="scope-banner">{scalingScope}</div>}
            </div>

            <div className="card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, flexWrap: 'wrap', marginBottom: 8 }}>
                <h2 style={{ margin: 0, fontSize: 16, color: 'var(--ink-strong)' }}>
                  <TermTooltip term="mup" lang={lang}>{t(lang, 'mupHeading')}</TermTooltip>
                </h2>
                <EpistemicBadge kind="measured" lang={lang} detail="d=32" />
              </div>
              <p style={{ margin: '0 0 10px', fontSize: 13, color: 'var(--ink-soft)' }}>
                {lang === 'zh'
                  ? '斜率越接近 0 表示跨宽度激活/更新尺度越稳定（对每行更平坦的一侧标绿）。'
                  : 'Slopes closer to 0 indicate scale-invariant width transfer (flatter parameterization highlighted in green).'}
              </p>
              <div className="table-wrap" style={{ marginBottom: 12 }}>
                <table className="ed-table">
                  <thead>
                    <tr>
                      <th>{lang === 'zh' ? '激活 / 梯度项' : 'Activation / Grad'}</th>
                      <th className="num">{lang === 'zh' ? 'SP 斜率' : 'SP Slope'}</th>
                      <th className="num">{lang === 'zh' ? 'μP 斜率' : 'μP Slope'}</th>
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
                  <table className="ed-table compact-first">
                    <thead>
                      <tr>
                        <th className="num">{lang === 'zh' ? '宽度' : 'Width'}</th>
                        <th className="num">SP act_rms</th>
                        <th className="num">μP act_rms</th>
                        <th className="num">{lang === 'zh' ? 'SP 损失' : 'SP loss'}</th>
                        <th className="num">{lang === 'zh' ? 'μP 损失' : 'μP loss'}</th>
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

);
}
