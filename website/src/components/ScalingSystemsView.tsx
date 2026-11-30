import React, { useEffect, useState } from 'react';
import type { Lang, MuPData, PresetRecord, ScalingModel, SystemsData, T3ScalingManifest } from '../lib/types';
import { t } from '../lib/i18n';
import { T3ScalingPanel } from './T3ScalingPanel';
import { IsoWidthMupPanel } from './IsoWidthMupPanel';
import { SystemsRooflinePanel } from './SystemsRooflinePanel';
import { FiveAxisComposer } from './FiveAxisComposer';
interface ScalingSystemsViewProps {
  scaling: ScalingModel[];
  scalingScope?: string;
  mup: MuPData;
  systems: SystemsData;
  t3: T3ScalingManifest;
  presets: PresetRecord[];
  composerPreset: PresetRecord | null;
  initialHardwareId?: string | null;
  initialSubTab?: 't3' | 'systems' | 'composer';
  lang: Lang;
  onNavigateContribute: (cellId?: string) => void;
}

type SubTab = 't3' | 'systems' | 'composer';

export const ScalingSystemsView: React.FC<ScalingSystemsViewProps> = ({ scaling, scalingScope, mup, systems, t3, presets, composerPreset, initialSubTab, initialHardwareId, lang, onNavigateContribute }) => {
const [subTab, setSubTab] = useState<SubTab>(initialSubTab ?? (composerPreset ? 'composer' : 't3'));
useEffect(() => { if (initialSubTab) setSubTab(initialSubTab); }, [initialSubTab]);
useEffect(() => { if (composerPreset) setSubTab('composer'); }, [composerPreset]);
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

{subTab === 't3' && <div style={{display: 'grid', gap: 18}}><T3ScalingPanel t3={t3} lang={lang} onNavigateContribute={onNavigateContribute} /><IsoWidthMupPanel scaling={scaling} scalingScope={scalingScope} mup={mup} lang={lang} /></div>}
{ subTab === 'systems' && <SystemsRooflinePanel systems={systems} lang={lang} initialHardwareId={initialHardwareId} /> }
{ subTab === 'composer' && <FiveAxisComposer presets={presets} composerPreset={composerPreset} lang={lang} /> }
</section>);
};
