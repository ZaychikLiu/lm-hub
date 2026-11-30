import { useStepReplay } from '../lib/useStepReplay';
import React, { useId, useState } from 'react';
import type { Lang } from '../lib/types';

export type StudioMode = 'linear_vs_attn' | 'deltanet' | 'mla' | 'looped';

interface MechanismStudioProps {
  lang: Lang;
}

export const MechanismStudio: React.FC<MechanismStudioProps> = ({ lang }) => {
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, '');
  const [sim, setSim] = useState<StudioMode>('linear_vs_attn');
  const { activeStepIdx: step, setStepIdx: setStep, playing, setPlaying } = useStepReplay(8, 680, true, true, 3);

  const T = step + 1;
  const haltMass = Array.from({ length: 8 }, (_, i) => Math.min(1, (i + 1) * 0.16));

  return (
    <div>
      <div className="sub-toolbar" style={{ marginTop: 12 }}>
        <div className="seg-group" role="tablist" aria-label={lang === 'zh' ? '机制模拟' : 'Mechanism simulation'}>
          {([
            ['linear_vs_attn', lang === 'zh' ? 'KV 缓存与固定状态' : 'KV Cache vs State'],
            ['deltanet', lang === 'zh' ? 'Householder 增量规则' : 'Householder Delta Rule'],
            ['mla', lang === 'zh' ? 'MLA 潜变量吸收' : 'MLA Latent Absorb'],
            ['looped', lang === 'zh' ? '循环停止质量' : 'Looped Halting Mass'],
          ] as Array<[StudioMode, string]>).map(([id, label]) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={sim === id}
              className={`seg-btn ${sim === id ? 'active' : ''}`}
              onClick={() => setSim(id)}
            >
              {label}
            </button>
          ))}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <button type="button" className="btn-secondary" onClick={() => setPlaying((v) => !v)}>
            {playing ? (lang === 'zh' ? '暂停' : 'Pause') : (lang === 'zh' ? '播放' : 'Play')}
          </button>
          <input
            type="range"
            min={0}
            max={7}
            value={step}
            onChange={(e) => {
              setPlaying(false);
              setStep(Number(e.target.value));
            }}
            style={{ width: 130, accentColor: 'var(--blue)' }}
            aria-label={lang === 'zh' ? '机制模拟步骤' : 'Mechanism simulation step'}
          />
          <span className="mono" style={{ fontSize: 12, color: 'var(--muted)' }}>t={T}</span>
        </div>
      </div>

      <div className="card" style={{ padding: 16 }}>
        <svg viewBox="0 0 680 198" style={{ width: '100%', height: 'auto', display: 'block' }} role="img" aria-label={`${lang === 'zh' ? '机制示意图' : 'Mechanism studio diagram'}: ${sim}`}>
          <defs>
            <marker id={`${uid}-arr`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--muted)" />
            </marker>
          </defs>

          {sim === 'linear_vs_attn' && (
            <g>
              {/* Token stream */}
              {Array.from({ length: 8 }, (_, i) => {
                const active = i <= step;
                return (
                  <g key={i} opacity={active ? 1 : 0.28}>
                    <rect x={24 + i * 38} y={24} width={30} height={26} rx={6} fill="var(--blue-soft)" stroke="var(--blue)" />
                    <text x={39 + i * 38} y={41} textAnchor="middle" fontSize={11} className="mono" fill="var(--ink-strong)">t{i + 1}</text>
                  </g>
                );
              })}

              {/* Top branch: Softmax KV grows linearly O(T) */}
              <text x={24} y={76} fontSize={12} fontWeight={650} fill="var(--rose)">{lang === 'zh' ? `完整注意力 KV 缓存（O(T)）：${T} 个槽` : `Full Attention KV Cache (O(T)): ${T} slots`}</text>
              {Array.from({ length: T }, (_, i) => (
                <rect key={i} x={24 + i * 32} y={86} width={26} height={22} rx={4} fill="var(--rose-soft)" stroke="var(--rose)" />
              ))}

              {/* Bottom branch: Fixed Matrix S_t */}
              <text x={390} y={76} fontSize={12} fontWeight={650} fill="var(--sage)">{lang === 'zh' ? '线性混合器固定状态 S_t（O(d²)）' : 'Linear Mixer Fixed State S_t (O(d²))'}</text>
              {Array.from({ length: 16 }, (_, idx) => (
                <rect
                  key={idx}
                  x={390 + (idx % 4) * 20}
                  y={86 + Math.floor(idx / 4) * 18}
                  width={16}
                  height={14}
                  rx={3}
                  fill="var(--sage)"
                  opacity={Math.min(1, 0.25 + ((idx + T) % 5) * 0.16)}
                />
              ))}
              <line x1={336} y1={122} x2={384} y2={122} stroke="var(--muted)" strokeWidth={1.5} markerEnd={`url(#${uid}-arr)`} />
            </g>
          )}

          {sim === 'deltanet' && (
            <g>
              <rect x={24} y={32} width={110} height={68} rx={12} fill="var(--blue-soft)" stroke="var(--blue)" />
              <text x={79} y={60} textAnchor="middle" fontSize={13} fontWeight={650} fill="var(--ink-strong)" className="mono">S_{step}</text>
              <text x={79} y={78} textAnchor="middle" fontSize={11} fill="var(--muted)">{lang === 'zh' ? '先前记忆' : 'Prior memory'}</text>

              <line x1={138} y1={66} x2={178} y2={66} stroke="var(--muted)" strokeWidth={1.5} markerEnd={`url(#${uid}-arr)`} />

              <rect x={182} y={32} width={164} height={68} rx={12} fill="var(--rose-soft)" stroke="var(--rose)" />
              <text x={264} y={60} textAnchor="middle" fontSize={12.5} fontWeight={650} fill="var(--rose)" className="mono">I − β k_t k_t^T</text>
              <text x={264} y={78} textAnchor="middle" fontSize={11} fill="var(--muted)">{lang === 'zh' ? '擦除' : 'Erase'} (β={Math.min(1.95, 1.1 + step * 0.11).toFixed(2)} &lt; 2)</text>

              <line x1={350} y1={66} x2={390} y2={66} stroke="var(--muted)" strokeWidth={1.5} markerEnd={`url(#${uid}-arr)`} />

              <rect x={394} y={32} width={128} height={68} rx={12} fill="var(--sage-soft)" stroke="var(--sage)" />
              <text x={458} y={60} textAnchor="middle" fontSize={12.5} fontWeight={650} fill="var(--sage)" className="mono">+ β k_t v_t^T</text>
              <text x={458} y={78} textAnchor="middle" fontSize={11} fill="var(--muted)">{lang === 'zh' ? '写入归一化值' : 'Write normalized val'}</text>

              <line x1={526} y1={66} x2={560} y2={66} stroke="var(--muted)" strokeWidth={1.5} markerEnd={`url(#${uid}-arr)`} />

              <rect x={564} y={32} width={92} height={68} rx={12} fill="var(--purple-soft)" stroke="var(--purple)" />
              <text x={610} y={60} textAnchor="middle" fontSize={13} fontWeight={650} fill="var(--ink-strong)" className="mono">S_{T}</text>
              <text x={610} y={78} textAnchor="middle" fontSize={11} fill="var(--muted)">{lang === 'zh' ? '更新后' : 'Updated'}</text>
            </g>
          )}

          {sim === 'mla' && (
            <g>
              <rect x={28} y={30} width={116} height={74} rx={12} fill="var(--blue-soft)" stroke="var(--blue)" />
              <text x={86} y={60} textAnchor="middle" fontSize={13} fontWeight={650} fill="var(--ink-strong)" className="mono">h_{T} ∈ R^d</text>
              <text x={86} y={78} textAnchor="middle" fontSize={11} fill="var(--muted)">{lang === 'zh' ? '词元隐藏状态' : 'Token hidden'}</text>

              <line x1={148} y1={67} x2={194} y2={67} stroke="var(--muted)" strokeWidth={1.5} markerEnd={`url(#${uid}-arr)`} />

              <polygon points="198,28 310,44 310,90 198,106" fill="var(--sage-soft)" stroke="var(--sage)" strokeWidth={1.6} />
              <text x={254} y={66} textAnchor="middle" fontSize={13} fontWeight={650} fill="var(--sage)" className="mono">c_{T} ∈ R^r</text>
              <text x={254} y={84} textAnchor="middle" fontSize={11} fill="var(--muted)">{lang === 'zh' ? '缓存 KV 潜变量' : 'Cached KV latent'}</text>

              <line x1={314} y1={67} x2={364} y2={67} stroke="var(--muted)" strokeWidth={1.5} markerEnd={`url(#${uid}-arr)`} />

              <rect x={368} y={30} width={144} height={74} rx={12} fill="var(--purple-soft)" stroke="var(--purple)" />
              <text x={440} y={60} textAnchor="middle" fontSize={12.5} fontWeight={650} fill="var(--purple)" className="mono">Q · (W_UK)^T</text>
              <text x={440} y={78} textAnchor="middle" fontSize={11} fill="var(--muted)">{lang === 'zh' ? '将 W_UK 吸收到 Q' : 'Absorb W_UK into Q'}</text>

              <line x1={516} y1={67} x2={556} y2={67} stroke="var(--muted)" strokeWidth={1.5} markerEnd={`url(#${uid}-arr)`} />

              <rect x={560} y={30} width={96} height={74} rx={12} fill="var(--surface-tint)" stroke="var(--line-cool)" />
              <text x={608} y={62} textAnchor="middle" fontSize={12.5} fontWeight={650} fill="var(--ink-strong)">{lang === 'zh' ? '无需上投影' : 'Zero Up-Proj'}</text>
              <text x={608} y={80} textAnchor="middle" fontSize={11} fill="var(--muted)">{lang === 'zh' ? '无需完整 K/V 缓存' : 'No full K/V cache'}</text>
            </g>
          )}

          {sim === 'looped' && (
            <g>
              {haltMass.map((hm, i) => {
                const x = 34 + i * 78;
                const active = i <= step;
                const barH = Math.round(hm * 78);
                return (
                  <g key={i} opacity={active ? 1 : 0.3}>
                    <rect x={x} y={24} width={54} height={28} rx={8} fill={i === step ? 'var(--purple-soft)' : 'var(--surface-tint)'} stroke={i === step ? 'var(--purple)' : 'var(--line)'} />
                    <text x={x + 27} y={42} textAnchor="middle" fontSize={11.5} className="mono" fontWeight={650} fill="var(--ink-strong)">L({i + 1})</text>
                    <rect x={x + 12} y={138 - barH} width={30} height={barH} rx={4} fill="var(--purple)" opacity={i === step ? 0.95 : 0.55} />
                    <text x={x + 27} y={154} textAnchor="middle" fontSize={10.5} className="mono" fill="var(--muted)">{(hm * 100).toFixed(0)}%</text>
                  </g>
                );
              })}
            </g>
          )}

          <text x={340} y={182} textAnchor="middle" fontSize={12.5} fill="var(--ink-soft)">
            {sim === 'linear_vs_attn' &&
              (lang === 'zh' ? `词元 t=${T}：因果 softmax 存储 ${T} 个 KV 槽；线性状态将历史压入固定 O(d²) 矩阵。` : `Token t=${T}: Causal softmax stores ${T} KV slots; linear state folds all history into one fixed O(d²) matrix.`)}
            {sim === 'deltanet' &&
              (lang === 'zh' ? `步骤 t=${T}：归一化键下，Householder 擦除（I − βkkᵀ，β < 2）限制更新前的谱范数。` : `Step t=${T}: Symmetric Householder erase (I − βkkᵀ, β < 2) prevents spectral norm blow-up before value update.`)}
            {sim === 'mla' &&
              (lang === 'zh' ? `步骤 t=${T}：将 KV 压缩到秩 r 的 c_t，并将 W_UK 吸收到 W_Q，解码无需展开 KV 缓存。` : `Step t=${T}: Compressing KV into rank-r c_t and absorbing W_UK into W_Q eliminates KV cache expansion during decode.`)}
            {sim === 'looped' &&
              (lang === 'zh' ? `迭代 L(${T})：共享权重细化状态，累计停止质量 ${Math.round((haltMass[step] ?? 0) * 100)}%，残差按 1/√r 缩放。` : `Iteration L(${T}): Tied weights refine the latent state with cumulative halting mass ${Math.round((haltMass[step] ?? 0) * 100)}% and 1/√r residual scaling.`)}
          </text>
        </svg>
      </div>
    </div>
  );
};
