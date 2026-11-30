import React from 'react';
import type { ConfigSummary } from '../lib/types';

interface ArchDiagramProps {
  config: Partial<ConfigSummary>;
  accent?: string;
}

function trunc(text: string, maxLen = 14): string {
  return text.length > maxLen ? `${text.slice(0, maxLen - 1)}…` : text;
}

export const ArchDiagram: React.FC<ArchDiagramProps> = ({
  config,
  accent = 'var(--blue)',
}) => {
  const w = 480;
  const h = 112;
  const stages = [
    { label: 'Embed', sub: `${config.pe ?? 'rope'} · ${config.norm ?? 'rmsnorm'}` },
    { label: 'Mixer', sub: `${config.mixer ?? 'gqa'} (H=${config.n_heads ?? 12})` },
    { label: 'Residual', sub: config.residual ?? 'prenorm' },
    {
      label: config.ffn === 'moe' ? `MoE ${config.moe_top_k ?? 2}/${config.moe_num_experts ?? 8}` : 'FFN',
      sub:
        config.loop_mode && config.loop_mode !== 'none'
          ? `loop:${config.loop_mode}`
          : config.ffn ?? 'swiglu',
    },
  ];

  return (
    <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
      <defs>
        <marker
          id="lmhub-arrow"
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--muted)" />
        </marker>
      </defs>

      {stages.map((st, idx) => {
        const x = 12 + idx * 118;
        const boxW = 100;
        return (
          <g key={st.label}>
            <rect
              x={x}
              y={22}
              width={boxW}
              height={54}
              rx={12}
              fill="var(--surface-tint)"
              stroke={idx === 1 ? accent : 'var(--line-cool)'}
              strokeWidth={idx === 1 ? 1.8 : 1.2}
            />
            <text
              x={x + boxW / 2}
              y={45}
              textAnchor="middle"
              fontSize={12.5}
              fontWeight={600}
              fill="var(--ink-strong)"
            >
              {st.label}
            </text>
            <text
              x={x + boxW / 2}
              y={63}
              textAnchor="middle"
              fontSize={11}
              fill="var(--muted)"
            >
              {trunc(st.sub, 14)}
            </text>
            {idx < stages.length - 1 && (
              <line
                x1={x + boxW + 2}
                y1={49}
                x2={x + boxW + 15}
                y2={49}
                stroke="var(--muted)"
                strokeWidth={1.3}
                markerEnd="url(#lmhub-arrow)"
              />
            )}
          </g>
        );
      })}

      <path
        d="M 155 22 Q 250 4 360 22"
        fill="none"
        stroke="var(--purple)"
        strokeDasharray="4 3"
        strokeWidth={1.3}
      />
      <text x={256} y={96} textAnchor="middle" fontSize={11.5} fill="var(--muted)">
        L={config.n_layers ?? 12} · d={config.d_model ?? 768} · mem={config.memory_aug ?? 'none'}
      </text>
    </svg>
  );
};
