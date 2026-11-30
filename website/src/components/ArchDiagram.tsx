import React, { useId } from 'react';
import type { ConfigSummary } from '../lib/types';
import { LINEAR_MIXERS } from '../lib/math';

interface ArchDiagramProps {
  config: Partial<ConfigSummary>;
  family?: string;
  accent?: string;
  compact?: boolean;
}

function trunc(text: string, maxLen = 14): string {
  return text.length > maxLen ? `${text.slice(0, maxLen - 1)}…` : text;
}

export const ArchDiagram: React.FC<ArchDiagramProps> = ({
  config,
  family,
  accent = 'var(--blue)',
  compact = false,
}) => {
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, '');
  const arrowId = `${uid}-arrow`;
  const mixer = config.mixer ?? 'gqa';
  const loopMode = config.loop_mode ?? 'none';
  const ffn = config.ffn ?? 'swiglu';
  const residual = config.residual ?? 'prenorm';
  const memory = config.memory_aug ?? 'none';

  const hasHybridLayout = (config.hybrid_global_every ?? 0) > 0 || new Set(config.layer_mixers ?? []).size > 1;
  const isLinear = !hasHybridLayout && family !== 'hybrid' && (family === 'linear' || LINEAR_MIXERS.has(mixer));
  const isSparse =
    family === 'sparse' ||
    mixer === 'dsa' ||
    mixer === 'qsa' ||
    mixer === 'nsa' ||
    mixer === 'seer' ||
    mixer === 'moba' ||
    mixer === 'hysparse2';
  const isHybrid =
    hasHybridLayout || family === 'hybrid' || mixer.startsWith('hybrid') || mixer === 'yoco' || mixer === 'yoco_pp';
  const isLooped = family === 'looped' || loopMode !== 'none';
  const isMoe = family === 'moe' || ffn === 'moe' || ffn === 'latent_moe';
  const isLatent = mixer === 'mla';
  const isMultiStream =
    family === 'residual' ||
    ['mudd', 'hc', 'mhc', 'mhc_lite', 'go_mhc', 'simple_hc', 'attnres', 'block_attnres', 'lr_attnres', 'mhar', 'msar'].includes(residual);

  if (compact) {
    const vw = 280;
    const vh = 68;
    return (
      <svg viewBox={`0 0 ${vw} ${vh}`} style={{ width: '100%', height: 'auto', display: 'block' }} aria-hidden="true">
        <defs>
          <marker id={arrowId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--muted)" />
          </marker>
        </defs>

        {/* Left glyph: sequence token flow */}
        <g>
          {Array.from({ length: 4 }, (_, i) => (
            <rect
              key={i}
              x={10 + i * 15}
              y={22}
              width={11}
              height={24}
              rx={3}
              fill={!isSparse || i === 0 || i === 2 ? 'var(--blue-soft)' : 'var(--surface-subtle)'}
              stroke={!isSparse || i === 0 || i === 2 ? accent : 'var(--line)'}
              strokeWidth={1.1}
            />
          ))}
        </g>

        <line x1={74} y1={34} x2={96} y2={34} stroke="var(--muted)" strokeWidth={1.3} markerEnd={`url(#${arrowId})`} />

        {/* Center topology glyph */}
        {isLinear ? (
          <g>
            {Array.from({ length: 9 }, (_, idx) => (
              <rect
                key={idx}
                x={104 + (idx % 3) * 14}
                y={14 + Math.floor(idx / 3) * 14}
                width={11}
                height={11}
                rx={2.5}
                fill={accent}
                opacity={0.28 + ((idx * 3) % 7) * 0.1}
              />
            ))}
            <text x={125} y={64} textAnchor="middle" fontSize={9.5} fill="var(--muted)" className="mono">
              state S_t
            </text>
          </g>
        ) : isHybrid ? (
          <g>
            {[0, 1, 2, 3].map((i) => (
              <rect
                key={i}
                x={100 + i * 16}
                y={18}
                width={13}
                height={32}
                rx={3.5}
                fill={i === 3 ? 'var(--purple-soft)' : 'var(--blue-soft)'}
                stroke={i === 3 ? 'var(--purple)' : accent}
                strokeWidth={1.3}
              />
            ))}
            <text x={130} y={64} textAnchor="middle" fontSize={9.5} fill="var(--muted)" className="mono">
              3:1 mix
            </text>
          </g>
        ) : isLatent ? (
          <g>
            <polygon points="104,16 146,26 146,42 104,52" fill="var(--sage-soft)" stroke={accent} strokeWidth={1.3} />
            <text x={125} y={37} textAnchor="middle" fontSize={10} fontWeight={650} fill="var(--ink-strong)" className="mono">
              c_t
            </text>
          </g>
        ) : isLooped ? (
          <g>
            <rect x={102} y={18} width={48} height={32} rx={8} fill="var(--purple-soft)" stroke="var(--purple)" strokeWidth={1.4} />
            <path d="M 150 28 C 166 10, 92 10, 106 20" fill="none" stroke="var(--purple)" strokeWidth={1.3} strokeDasharray="3 2" className="arch-flow" />
            <text x={126} y={38} textAnchor="middle" fontSize={10} fontWeight={650} fill="var(--ink-strong)" className="mono">
              r×core
            </text>
          </g>
        ) : (
          <g>
            <rect x={102} y={16} width={50} height={36} rx={7} fill="var(--surface-tint)" stroke={accent} strokeWidth={1.3} />
            <text x={127} y={38} textAnchor="middle" fontSize={10} fontWeight={650} fill="var(--ink-strong)" className="mono">
              {trunc(mixer, 7)}
            </text>
          </g>
        )}

        <line x1={164} y1={34} x2={186} y2={34} stroke="var(--muted)" strokeWidth={1.3} markerEnd={`url(#${arrowId})`} />

        {/* Right block: FFN / MoE / Memory + Residual arc */}
        <g>
          {isMoe ? (
            [0, 1, 2].map((e) => (
              <rect
                key={e}
                x={194 + e * 24}
                y={20}
                width={20}
                height={28}
                rx={5}
                fill={e < 2 ? 'var(--blue-soft)' : 'var(--surface-subtle)'}
                stroke={e < 2 ? accent : 'var(--line)'}
                strokeWidth={e < 2 ? 1.3 : 1}
              />
            ))
          ) : (
            <rect x={194} y={18} width={72} height={32} rx={8} fill="var(--surface-tint)" stroke={isMultiStream ? 'var(--purple)' : 'var(--line-cool)'} strokeWidth={1.3} />
          )}
          {!isMoe && (
            <text x={230} y={37} textAnchor="middle" fontSize={10} fill="var(--ink-strong)" className="mono">
              {memory !== 'none' ? `+${trunc(memory, 7)}` : trunc(ffn, 9)}
            </text>
          )}
        </g>

        {isMultiStream && (
          <path d="M 35 16 Q 140 2 230 16" fill="none" stroke="var(--purple)" strokeDasharray="4 3" strokeWidth={1.2} />
        )}
      </svg>
    );
  }

  const w = 500;
  const h = 122;
  const stages = [
    { label: 'Embed + PE', sub: `${config.pe ?? 'rope'} · ${config.norm ?? 'rmsnorm'}` },
    { label: isLinear ? 'State Mixer' : isHybrid ? 'Hybrid Mixer' : 'Mixer', sub: `${mixer} (H=${config.n_heads ?? 12})` },
    { label: 'Residual', sub: residual },
    {
      label: isMoe ? `MoE ${config.moe_top_k ?? 2}/${config.moe_num_experts ?? 8}` : 'FFN / Depth',
      sub: isLooped ? `loop:${loopMode}` : ffn,
    },
  ];

  return (
    <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 'auto', display: 'block' }} role="img" aria-label={`Architecture diagram for ${mixer}`}>
      <defs>
        <marker id={arrowId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--muted)" />
        </marker>
      </defs>

      {stages.map((st, idx) => {
        const x = 12 + idx * 122;
        const boxW = 104;
        return (
          <g key={st.label}>
            <rect
              x={x}
              y={26}
              width={boxW}
              height={54}
              rx={12}
              fill={idx === 1 ? 'var(--blue-soft)' : 'var(--surface-tint)'}
              stroke={idx === 1 ? accent : 'var(--line-cool)'}
              strokeWidth={idx === 1 ? 1.8 : 1.2}
            />
            <text x={x + boxW / 2} y={48} textAnchor="middle" fontSize={12.5} fontWeight={650} fill="var(--ink-strong)">
              {st.label}
            </text>
            <text x={x + boxW / 2} y={66} textAnchor="middle" fontSize={11} fill="var(--muted)" className="mono">
              {trunc(st.sub, 14)}
            </text>
            {idx < stages.length - 1 && (
              <line
                x1={x + boxW + 2}
                y1={53}
                x2={x + boxW + 16}
                y2={53}
                stroke="var(--muted)"
                strokeWidth={1.3}
                markerEnd={`url(#${arrowId})`}
              />
            )}
          </g>
        );
      })}

      <path
        d={isLooped ? 'M 430 26 C 430 4, 185 4, 185 26' : 'M 185 26 Q 290 6 400 26'}
        fill="none"
        stroke="var(--purple)"
        strokeDasharray="4 3"
        strokeWidth={1.4}
        className={isLooped ? 'arch-flow' : undefined}
        markerEnd={isLooped ? `url(#${arrowId})` : undefined}
      />
      <text x={250} y={106} textAnchor="middle" fontSize={11.5} fill="var(--muted)" className="mono">
        L={config.n_layers ?? 12} · d={config.d_model ?? 768} · mem={memory} · active={mixer}
      </text>
    </svg>
  );
};
