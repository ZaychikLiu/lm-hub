import React, { useMemo, useState } from 'react';
import type {
  AblationSuite,
  ConjectureLab,
  Lang,
  VerticalTracks,
} from '../lib/types';
import { t } from '../lib/i18n';
import { fmtBytes, fmtCount, fmtNum, fmtPct, fmtSigned } from '../lib/math';

interface AblationsViewProps {
  suitesInput: Record<string, AblationSuite> | AblationSuite[];
  labsInput: Record<string, ConjectureLab> | ConjectureLab[];
  verticalTracks: VerticalTracks;
  lang: Lang;
}

function summarizeMetricValue(v: unknown): string {
  if (typeof v === 'number') {
    if (!Number.isFinite(v)) return '—';
    if (Number.isInteger(v)) return String(v);
    return Math.abs(v) < 1e-3 && v !== 0 ? v.toExponential(2) : v.toFixed(4);
  }
  if (typeof v === 'boolean') return v ? 'true' : 'false';
  if (typeof v === 'string') return v;
  if (Array.isArray(v)) {
    const nums = v.filter((x) => typeof x === 'number') as number[];
    if (nums.length && nums.length === v.length) {
      return `[${nums.slice(0, 3).map((x) => x.toFixed(3)).join(', ')}${nums.length > 3 ? '…' : ''}]`;
    }
    return `${v.length} items`;
  }
  if (v && typeof v === 'object') {
    const entries = Object.entries(v as Record<string, unknown>);
    const pairs = entries
      .slice(0, 2)
      .map(([k, val]) => `${k}: ${typeof val === 'number' ? val.toFixed(3) : String(val)}`);
    return pairs.join(' · ') + (entries.length > 2 ? ' …' : '');
  }
  return '—';
}

export const AblationsView: React.FC<AblationsViewProps> = ({
  suitesInput,
  labsInput,
  verticalTracks,
  lang,
}) => {
  const suites = useMemo(
    () => (Array.isArray(suitesInput) ? suitesInput : Object.values(suitesInput)),
    [suitesInput],
  );
  const labs = useMemo(
    () => (Array.isArray(labsInput) ? labsInput : Object.values(labsInput)),
    [labsInput],
  );

  const [selectedSuiteId, setSelectedSuiteId] = useState<string>(suites[0]?.suite ?? '');
  const [labCategory, setLabCategory] = useState<string>('all');

  const activeSuite = suites.find((s) => s.suite === selectedSuiteId) ?? suites[0];

  const categories = useMemo(
    () => ['all', ...Array.from(new Set(labs.map((l) => l.category)))],
    [labs],
  );

  const filteredLabs = useMemo(
    () => (labCategory === 'all' ? labs : labs.filter((l) => l.category === labCategory)),
    [labs, labCategory],
  );

  const arms = activeSuite?.results ?? [];
  const minDelta = Math.min(0, ...arms.map((a) => a.delta_val_bpb ?? 0));
  const maxDelta = Math.max(0, ...arms.map((a) => a.delta_val_bpb ?? 0));
  const maxSpan = Math.max(0.005, maxDelta - minDelta);

  const svgW = 760;
  const rowH = 30;
  const svgH = Math.max(120, 42 + arms.length * rowH);
  const padL = 172;
  const padR = 76;
  const plotW = svgW - padL - padR;
  const zeroX = padL + (Math.abs(minDelta) / maxSpan) * plotW;

  const contrasts = useMemo<Array<Record<string, unknown>>>(() => {
    const raw = activeSuite?.single_factor_contrasts;
    if (!raw) return [];
    if (Array.isArray(raw)) return raw;
    return Object.entries(raw).map(([key, value]) => ({
      factor: key,
      ...(typeof value === 'object' && value !== null ? (value as Record<string, unknown>) : { value }),
    }));
  }, [activeSuite]);

  return (
    <section className="section-block">
      <div className="section-head">
        <div>
          <div className="section-eyebrow">{t(lang, 'ablEyebrow')}</div>
          <h1>
            {t(lang, 'ablTitlePrefix')}
            <em>{t(lang, 'ablTitleEm')}</em>
          </h1>
          <p className="section-desc">{t(lang, 'ablDesc')}</p>
        </div>
      </div>

      {/* 1. Ablation Suites */}
      <div style={{ marginBottom: 24 }}>
        <h2 style={{ margin: '0 0 10px', fontSize: 17, fontWeight: 600, color: 'var(--ink-strong)' }}>
          {t(lang, 'suitesHeading')}
        </h2>

        <div className="chip-list" role="tablist" aria-label="Ablation suites">
          {suites.map((s) => (
            <button
              key={s.suite}
              type="button"
              role="tab"
              aria-selected={activeSuite?.suite === s.suite}
              className={`suite-chip ${activeSuite?.suite === s.suite ? 'active' : ''}`}
              onClick={() => setSelectedSuiteId(s.suite)}
            >
              {s.title}
            </button>
          ))}
        </div>

        {activeSuite && (
          <div className="card">
            <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', gap: 12, marginBottom: 14 }}>
              <div>
                <h3 style={{ margin: '0 0 4px', fontSize: 17, color: 'var(--ink-strong)' }}>
                  {activeSuite.title}
                </h3>
                <div style={{ fontSize: 13.5, color: 'var(--ink-soft)' }}>{activeSuite.description}</div>
              </div>
              <div style={{ fontSize: 12.5, color: 'var(--muted)' }}>
                <div>
                  {t(lang, 'anchorWord')}: <strong className="mono">{activeSuite.anchor_arm}</strong>
                </div>
                <div>{activeSuite.source_provenance}</div>
              </div>
            </div>

            <svg viewBox={`0 0 ${svgW} ${svgH}`} style={{ width: '100%', height: 'auto', display: 'block', marginBottom: 14 }}>
              <line x1={zeroX} y1={18} x2={zeroX} y2={svgH - 12} stroke="var(--line-strong)" />
              {zeroX > padL + 70 && (
                <text x={zeroX - 6} y={13} textAnchor="end" fontSize={12} fill="var(--sage)">
                  {t(lang, 'betterBpb')}
                </text>
              )}
              {zeroX < svgW - padR - 70 && (
                <text x={zeroX + 6} y={13} textAnchor="start" fontSize={12} fill="var(--rose)">
                  {t(lang, 'worseBpb')}
                </text>
              )}

              {arms.map((arm, idx) => {
                const y = 26 + idx * rowH;
                const d = arm.delta_val_bpb ?? 0;
                const barW = Math.abs(d / maxSpan) * plotW;
                const bx = d < 0 ? zeroX - barW : zeroX;
                const isAnchor = arm.arm === activeSuite.anchor_arm;
                const barColor = isAnchor ? 'var(--muted)' : d <= 0 ? 'var(--sage)' : 'var(--rose)';
                return (
                  <g key={arm.arm}>
                    <text
                      x={padL - 10}
                      y={y + 14}
                      textAnchor="end"
                      fontSize={12}
                      fontWeight={isAnchor ? 700 : 500}
                      fill="var(--ink-strong)"
                    >
                      {arm.arm.length > 24 ? `${arm.arm.slice(0, 22)}…` : arm.arm}
                    </text>
                    <rect
                      x={bx}
                      y={y + 3}
                      width={Math.max(2, barW)}
                      height={14}
                      rx={4}
                      fill={barColor}
                      opacity={0.86}
                    />
                    <text
                      x={svgW - 8}
                      y={y + 14}
                      textAnchor="end"
                      fontSize={12}
                      className="mono"
                      fill="var(--ink-soft)"
                    >
                      {fmtSigned(d, 4)}
                    </text>
                  </g>
                );
              })}
            </svg>

            {/* Full Single-Factor Contrasts with arm vs reference_arm */}
            {contrasts.length > 0 && (
              <div
                className="card"
                style={{ padding: 14, marginBottom: 14, background: 'var(--surface-tint)' }}
              >
                <div style={{ fontSize: 13, fontWeight: 600, color: 'var(--ink-strong)', marginBottom: 8 }}>
                  {t(lang, 'contrastsHeading')} ({contrasts.length})
                </div>
                <div className="three-col">
                  {contrasts.map((c, idx) => (
                    <div key={idx} className="kv-item">
                      <span>{String(c.factor ?? `${lang === 'zh' ? '因子' : 'Factor'} ${idx + 1}`)}</span>
                      <div style={{ fontSize: 12, color: 'var(--muted)', marginBottom: 3 }}>
                        {String(c.arm ?? '')} vs {String(c.reference_arm ?? '')}
                      </div>
                      <strong className="mono" style={{ fontSize: 13 }}>
                        {typeof c.delta_val_bpb === 'number'
                          ? `ΔBPB ${fmtSigned(c.delta_val_bpb, 4)}`
                          : String(c.value ?? '')}
                      </strong>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="table-wrap">
              <table className="ed-table">
                <thead>
                  <tr>
                    <th>{t(lang, 'armWord')}</th>
                    <th className="num">{t(lang, 'valBpb')}</th>
                    <th className="num">{t(lang, 'deltaBpb')}</th>
                    <th className="num">{t(lang, 'mqarAcc')}</th>
                    <th className="num hide-mobile">{t(lang, 'paramsActive')}</th>
                    <th className="num hide-mobile">{t(lang, 'kvPerTok')}</th>
                    <th>{t(lang, 'statusWord')}</th>
                  </tr>
                </thead>
                <tbody>
                  {arms.map((arm) => (
                    <tr key={arm.arm}>
                      <td style={{ fontWeight: arm.arm === activeSuite.anchor_arm ? 700 : 500 }}>
                        {arm.arm}
                      </td>
                      <td className="num mono">{fmtNum(arm.val_bpb, 4)}</td>
                      <td className={`num mono ${arm.delta_val_bpb <= 0 ? 'delta-good' : 'delta-bad'}`}>
                        {fmtSigned(arm.delta_val_bpb, 4)}
                      </td>
                      <td className="num mono">{fmtPct(arm.mqar_acc, 1)}</td>
                      <td className="num hide-mobile">{fmtCount(arm.params_active)}</td>
                      <td className="num hide-mobile">{fmtBytes(arm.kv_or_state_bytes_per_token)}</td>
                      <td>
                        <span className={`status-badge ${arm.admitted ? 'ok' : 'warn'}`}>
                          {arm.comparison_status ?? (arm.admitted ? t(lang, 'admittedLabel') : t(lang, 'checkLabel'))}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      {/* 2. Verification Labs (24 Labs) */}
      <div style={{ marginBottom: 24 }}>
        <div className="section-head" style={{ marginBottom: 12 }}>
          <h2 style={{ margin: 0, fontSize: 17, fontWeight: 600, color: 'var(--ink-strong)' }}>
            {t(lang, 'labsHeading')}
          </h2>
          <div className="seg-group" role="tablist" aria-label="Verification lab categories">
            {categories.map((cat) => (
              <button
                key={cat}
                type="button"
                role="tab"
                aria-selected={labCategory === cat}
                className={`seg-btn ${labCategory === cat ? 'active' : ''}`}
                onClick={() => setLabCategory(cat)}
              >
                {cat === 'all' ? t(lang, 'categoryAll') : cat}
              </button>
            ))}
          </div>
        </div>

        <div className="two-col">
          {filteredLabs.map((lab) => {
            const verdictLower = String(lab.verdict).toLowerCase();
            const isOk =
              verdictLower.includes('confirm') ||
              verdictLower.includes('support') ||
              verdictLower.includes('pass') ||
              verdictLower.includes('verified');
            const metricEntries = Object.entries(lab.metrics ?? {}).slice(0, 4);
            return (
              <article key={lab.id} className="card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 10, marginBottom: 8 }}>
                  <div>
                    <span className="status-badge info" style={{ marginBottom: 6 }}>
                      {lab.category}
                    </span>
                    <h3 style={{ margin: 0, fontSize: 15, color: 'var(--ink-strong)' }}>
                      {lab.title}
                    </h3>
                  </div>
                  <span className={`status-badge ${isOk ? 'ok' : 'warn'}`}>
                    {String(lab.verdict).slice(0, 26)}
                  </span>
                </div>

                <div style={{ fontSize: 13, color: 'var(--ink)', marginBottom: 6 }}>
                  <strong>{t(lang, 'hypothesisWord')}:</strong> {lab.hypothesis}
                </div>
                <div style={{ fontSize: 12.5, color: 'var(--ink-soft)', marginBottom: 6 }}>
                  <strong>{t(lang, 'controlsWord')}:</strong> {lab.controls}
                </div>
                <div style={{ fontSize: 12.5, color: 'var(--muted)', marginBottom: 10 }}>
                  <strong>{t(lang, 'caveatWord')}:</strong> {lab.caveat}
                </div>

                {metricEntries.length > 0 && (
                  <div className="kv-grid">
                    {metricEntries.map(([k, v]) => (
                      <div key={k} className="kv-item">
                        <span>{k}</span>
                        <strong className="mono" style={{ fontSize: 12.5 }}>
                          {summarizeMetricValue(v)}
                        </strong>
                      </div>
                    ))}
                  </div>
                )}
              </article>
            );
          })}
        </div>
      </div>

      {/* 3. Vertical Tracks */}
      <details className="disclosure" open>
        <summary>
          <span>{t(lang, 'tracksHeading')}</span>
          <span style={{ fontSize: 12.5, fontWeight: 400, color: 'var(--muted)' }}>
            RLVR ({verticalTracks.rlvr_compare.length}) · DLM · Gym
          </span>
        </summary>
        <div className="disclosure-body">
          <div className="two-col" style={{ marginTop: 12, marginBottom: 14 }}>
            <div className="card" style={{ padding: 14 }}>
              <strong style={{ fontSize: 14, color: 'var(--ink-strong)' }}>
                {t(lang, 'dlmTitle')}
              </strong>
              <p style={{ fontSize: 13, color: 'var(--ink-soft)', margin: '6px 0' }}>
                {verticalTracks.dlm_multiepoch.interpretation}
              </p>
              <div className="mono" style={{ fontSize: 12.5, color: 'var(--muted)' }}>
                {t(lang, 'epochsLabel')}: {verticalTracks.dlm_multiepoch.epochs} · {t(lang, 'stepsPerEpochLabel')}:{' '}
                {verticalTracks.dlm_multiepoch.steps_per_epoch}
              </div>
            </div>

            <div className="card" style={{ padding: 14 }}>
              <strong style={{ fontSize: 14, color: 'var(--ink-strong)' }}>
                {t(lang, 'gymTitle')}
              </strong>
              <p style={{ fontSize: 13, color: 'var(--ink-soft)', margin: '6px 0' }}>
                {verticalTracks.gym_demo.note}
              </p>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                <span className={`status-badge ${verticalTracks.gym_demo.smoke_passed ? 'ok' : 'warn'}`}>
                  {t(lang, 'smokeLabel')}: {verticalTracks.gym_demo.status}
                </span>
                <span className={`status-badge ${verticalTracks.gym_demo.evidence_verified ? 'ok' : 'warn'}`}>
                  {t(lang, 'hmacLabel')}: {String(verticalTracks.gym_demo.evidence_verified)}
                </span>
              </div>
            </div>
          </div>

          <div className="table-wrap">
            <table className="ed-table">
              <thead>
                <tr>
                  <th>{t(lang, 'algorithmWord')}</th>
                  <th>{t(lang, 'taskWord')}</th>
                  <th className="num">{t(lang, 'noiseWord')}</th>
                  <th>{t(lang, 'tisWord')}</th>
                  <th className="num">{t(lang, 'rewardWord')}</th>
                  <th className="num hide-mobile">{t(lang, 'klWord')}</th>
                  <th className="hide-mobile">{t(lang, 'notesWord')}</th>
                </tr>
              </thead>
              <tbody>
                {verticalTracks.rlvr_compare.map((r, i) => (
                  <tr key={`${r.algorithm}-${r.mismatch_noise}-${i}`}>
                    <td className="mono" style={{ fontWeight: 600 }}>{r.algorithm}</td>
                    <td>{r.task}</td>
                    <td className="num mono">{fmtNum(r.mismatch_noise, 1)}</td>
                    <td>
                      <span className={`status-badge ${r.use_tis ? 'ok' : 'info'}`}>
                        {r.use_tis ? t(lang, 'tisOn') : t(lang, 'tisOff')}
                      </span>
                    </td>
                    <td className="num mono">
                      {fmtNum(r.final_metrics?.reward ?? r.final_metrics?.mean_reward, 3)}
                    </td>
                    <td className="num mono hide-mobile">
                      {fmtNum(r.final_metrics?.kl ?? r.final_metrics?.kl_div, 4)}
                    </td>
                    <td className="hide-mobile" style={{ fontSize: 12.5, color: 'var(--muted)' }}>
                      {r.note}
                    </td>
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
