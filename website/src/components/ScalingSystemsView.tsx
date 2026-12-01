import React, { useEffect, useState } from 'react';
import type { FixedTppLadderManifest, KernelCapabilities, Lang, MuPData, PresetRecord, ScalingModel, SystemsData, T2WeightsManifest, T3ScalingManifest, UniversalScalingReference } from '../lib/types';
import { t } from '../lib/i18n';
import { T3ScalingPanel } from './T3ScalingPanel';
import { UniversalScalingPanel } from './UniversalScalingPanel';
import { IsoWidthMupPanel } from './IsoWidthMupPanel';
import { SystemsRooflinePanel } from './SystemsRooflinePanel';
import { FiveAxisComposer } from './FiveAxisComposer';

interface ScalingSystemsViewProps {
  scaling: ScalingModel[];
  scalingScope?: string;
  mup: MuPData;
  systems: SystemsData;
  t2?: T2WeightsManifest;
  t3: T3ScalingManifest;
  universalRef?: UniversalScalingReference;
  fixedTpp?: FixedTppLadderManifest;
  kernelCapabilities?: KernelCapabilities;
  presets: PresetRecord[];
  atlasLoaded?: boolean;
  composerPreset: PresetRecord | null;
  initialHardwareId?: string | null;
  initialSubTab?: 't3' | 't2' | 'systems' | 'composer';
  lang: Lang;
  onOpenComposer?: () => void;
  onNavigateContribute: (cellId?: string) => void;
}

type SubTab = 't3' | 'systems' | 'composer';

const T2_OPEN_FALLBACK: T2WeightsManifest = {
  schema: 'lmhub-t2-50b-v1',
  tier: 'T2',
  protocol: 'nextt-reference-50b-v1',
  tokens: 49152000000,
  status: 'open',
  dataset: {
    name: 'karpathy/climbmix-400b-shuffle',
    revision: '915333b4f8b8684f39aeaafea600fea6f43fb703',
  },
  evaluation: 'CORE-22',
  cells: [
    'dense_gqa',
    'gdn',
    'kda',
    'precond_gdn',
    'hybrid_kda_mla_3_1',
    'dsa_moe',
    'attnres_canon_abcd',
    'loop_prc_moe',
    'k3',
    'nanogpt_speedrun',
  ].map((id) => ({ id, preset: id, status: 'open', core_score: null, val_bpb: null, hf_weights: null })),
};

export const ScalingSystemsView: React.FC<ScalingSystemsViewProps> = ({
  scaling,
  scalingScope,
  mup,
  systems,
  t2,
  t3,
  universalRef,
  fixedTpp,
  kernelCapabilities,
  presets,
  atlasLoaded = true,
  composerPreset,
  initialSubTab,
  initialHardwareId,
  lang,
  onOpenComposer,
  onNavigateContribute,
}) => {
  const resolveSub = (sub?: ScalingSystemsViewProps['initialSubTab']): SubTab =>
    sub === 'systems' ? 'systems' : sub === 'composer' ? 'composer' : 't3';

  const [subTab, setSubTab] = useState<SubTab>(resolveSub(initialSubTab) || (composerPreset ? 'composer' : 't3'));
  useEffect(() => {
    if (initialSubTab) setSubTab(resolveSub(initialSubTab));
  }, [initialSubTab]);
  useEffect(() => {
    if (composerPreset) setSubTab('composer');
  }, [composerPreset]);
  useEffect(() => {
    if (initialSubTab === 't2') {
      document.getElementById('t2-open-weights-panel')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }, [initialSubTab]);

  const t2Data = t2 ?? T2_OPEN_FALLBACK;
  const t2Cells = t2Data.cells ?? T2_OPEN_FALLBACK.cells!;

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
            onClick={() => {
              setSubTab('composer');
              onOpenComposer?.();
            }}
          >
            {t(lang, 'subComposer')}
          </button>
        </div>
      </div>

      {subTab === 't3' && (
        <div style={{ display: 'grid', gap: 18 }}>
          <div id="t2-open-weights-panel" className="card">
            <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginBottom: 12 }}>
              <div>
                <h2 style={{ margin: '0 0 4px', fontSize: 17, color: 'var(--ink-strong)' }}>
                  {lang === 'zh' ? 'T2-50B 开放权重注册表（零伪造分数）' : 'T2-50B Open Weights Ladder (0 Fabricated Scores)'}
                </h2>
                <div className="mono" style={{ fontSize: 12, color: 'var(--muted)' }}>
                  {t2Data.protocol ?? 'nextt-reference-50b-v1'} · {((t2Data.tokens ?? 49152000000) / 1e9).toFixed(2)}B tok · {t2Data.dataset?.name ?? 'karpathy/climbmix-400b-shuffle'} · {t2Data.evaluation ?? 'CORE-22'}
                </div>
              </div>
              <span className="status-badge open mono">
                STATUS: {(t2Data.status ?? 'open').toUpperCase()} · {t2Cells.filter((c) => c.status === 'open').length}/{t2Cells.length} OPEN
              </span>
            </div>

            <div className="table-wrap">
              <table className="ed-table">
                <thead>
                  <tr>
                    <th>{lang === 'zh' ? '格子 ID' : 'Cell ID'}</th>
                    <th>{lang === 'zh' ? '预设' : 'Preset'}</th>
                    <th>{lang === 'zh' ? '状态' : 'Status'}</th>
                    <th className="num">CORE-22</th>
                    <th className="num">Val BPB</th>
                    <th>{lang === 'zh' ? '权重包' : 'HF Weights'}</th>
                  </tr>
                </thead>
                <tbody>
                  {t2Cells.map((cell) => (
                    <tr key={cell.id}>
                      <td className="mono" style={{ fontWeight: 600 }}>{cell.id}</td>
                      <td className="mono">{cell.preset ?? cell.id}</td>
                      <td>
                        <span className={`status-badge ${cell.status === 'open' ? 'open' : 'ok'}`}>
                          {cell.status.toUpperCase()}
                        </span>
                      </td>
                      <td className="num mono">{cell.core_score ?? 'OPEN'}</td>
                      <td className="num mono">{cell.val_bpb ?? 'OPEN'}</td>
                      <td className="mono" style={{ fontSize: 12, color: 'var(--muted)' }}>
                        {cell.hf_weights ?? (lang === 'zh' ? '待认领（OPEN）' : 'unclaimed (OPEN)')}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <T3ScalingPanel t3={t3} lang={lang} onNavigateContribute={onNavigateContribute} />
          <UniversalScalingPanel
            universalRef={universalRef}
            fixedTpp={fixedTpp}
            lang={lang}
            onNavigateContribute={onNavigateContribute}
          />
          <IsoWidthMupPanel scaling={scaling} scalingScope={scalingScope} mup={mup} lang={lang} />
        </div>
      )}
      {subTab === 'systems' && (
        <SystemsRooflinePanel
          systems={systems}
          kernelCapabilities={kernelCapabilities ?? systems.kernel_capabilities}
          lang={lang}
          initialHardwareId={initialHardwareId}
        />
      )}
      {subTab === 'composer' && (!atlasLoaded && presets.length === 0 ? (
        <div className="card" role="status" style={{ padding: 32, textAlign: 'center', color: 'var(--muted)' }}>
          {lang === 'zh' ? '正在加载 5 轴架构组合器与全部预设…' : 'Loading 5-Axis Composer & preset catalog…'}
        </div>
      ) : (
        <FiveAxisComposer presets={presets} composerPreset={composerPreset} lang={lang} />
      ))}
    </section>
  );
};
