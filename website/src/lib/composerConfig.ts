import type { ConfigSummary, PresetRecord } from './types';
type ComposerConfig = Partial<ConfigSummary> & { seq_len: number; loop_repeats: number };
/** Rebuild from defaults, never merge with the previously selected architecture. */
export function createPresetConfig(preset: PresetRecord, defaults: ComposerConfig): ComposerConfig {
  const cs = preset.config_summary;
  const mixer = ['hybrid_kda_mla', 'hybrid_kda_mla_3_1', 'loop_hybrid_kda_mla_moe'].includes(preset.name)
    ? 'hybrid_kda_mla' : ['hybrid_3_1', 'hybrid_gdn_full_3_1'].includes(preset.name) ? 'hybrid_3_1' : cs.mixer;
  const repeats = typeof cs.loop_repeats === 'number' && cs.loop_repeats > 0 ? cs.loop_repeats
    : preset.name === 'loop_urm' || preset.name === 'loop_urm_moe' ? 4 : 2;
  return { ...defaults, ...cs, mixer, loop_repeats: repeats,
    loop_share_global_kv: Boolean(cs.loop_share_global_kv),
    moe_loop_router_mode: cs.moe_loop_router_mode ?? 'shared' };
}
