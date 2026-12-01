import React from 'react';
import type { Lang } from '../lib/types';
import { t } from '../lib/i18n';

export type EpistemicKind = 'measured' | 'analytical' | 'synthetic' | 'open';

interface EpistemicBadgeProps {
  kind: EpistemicKind;
  lang: Lang;
  detail?: string;
}

export const EpistemicBadge: React.FC<EpistemicBadgeProps> = ({ kind, lang, detail }) => {
  const toneClass =
    kind === 'measured'
      ? 'ok'
      : kind === 'analytical'
        ? 'info'
        : kind === 'synthetic'
          ? 'warn'
          : 'open';

  const label =
    kind === 'measured'
      ? t(lang, 'epistemicMeasured')
      : kind === 'analytical'
        ? t(lang, 'epistemicAnalytical')
        : kind === 'synthetic'
          ? t(lang, 'epistemicSynthetic')
          : t(lang, 'epistemicOpen');

  return (
    <span className={`status-badge ${toneClass}`} title={detail ?? label}>
      {detail ? `${label} · ${detail}` : label}
    </span>
  );
};
