import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { estimateArchitectureCost, LINEAR_MIXERS } from '../src/lib/math.ts';

const ROOT = path.resolve(import.meta.dirname, '..');
const atlas = JSON.parse(fs.readFileSync(path.join(ROOT, 'src/data/research_atlas.json'), 'utf8'));

test('LINEAR_MIXERS covers all specialized linear mixer slugs and estimateArchitectureCost works for all exported presets', () => {
  for (const slug of ['mom', 'ham', 'cyfa', 'kla', 'eda', 'lightning', 'mlstm', 'gdn', 'kda']) {
    assert.ok(LINEAR_MIXERS.has(slug), `missing ${slug}`);
  }
  assert.equal(atlas.presets.length, atlas.preset_count);
  for (const preset of atlas.presets) {
    const est = estimateArchitectureCost({ ...preset.config_summary, seq_len: 2048 });
    assert.ok(Number.isFinite(est.paramsTotal) && est.paramsTotal > 0, preset.name);
    assert.ok(Number.isFinite(est.paramsActive) && est.paramsActive > 0, preset.name);
    assert.ok(Number.isFinite(est.flopsPerToken) && est.flopsPerToken > 0, preset.name);
    assert.ok(Number.isFinite(est.kvOrStateBytesPerToken), preset.name);
    assert.ok(Number.isFinite(est.fixedStateBytes), preset.name);
    assert.ok(Number.isFinite(est.paramsDenseEquiv) && est.paramsDenseEquiv >= est.paramsActive, preset.name);
    assert.ok(Number.isFinite(est.effectiveDepth) && est.effectiveDepth >= 1, preset.name);
  }
  const unshared = estimateArchitectureCost({ d_model: 512, n_layers: 8, mixer: 'gqa', ffn: 'moe', loop_mode: 'prc', loop_repeats: 3, loop_share_global_kv: false });
  const shared = estimateArchitectureCost({ d_model: 512, n_layers: 8, mixer: 'gqa', ffn: 'moe', loop_mode: 'prc', loop_repeats: 3, loop_share_global_kv: true });
  assert.ok(unshared.effectiveDepth === 20 && unshared.kvOrStateBytesPerToken > shared.kvOrStateBytesPerToken);

  const gqaBase = estimateArchitectureCost({ d_model: 512, n_layers: 8, n_heads: 8, n_kv_heads: 2, head_dim: 64, mixer: 'gqa', residual: 'prenorm', norm: 'rmsnorm' });
  const tpaEst = estimateArchitectureCost({ d_model: 512, n_layers: 8, n_heads: 8, n_kv_heads: 2, head_dim: 64, mixer: 'tpa', residual: 'prenorm', norm: 'rmsnorm' });
  const hymbaEst = estimateArchitectureCost({ d_model: 512, n_layers: 8, n_heads: 8, n_kv_heads: 2, head_dim: 64, mixer: 'hymba', residual: 'prenorm', norm: 'rmsnorm' });
  const laurelEst = estimateArchitectureCost({ d_model: 512, n_layers: 8, n_heads: 8, n_kv_heads: 2, head_dim: 64, mixer: 'gqa', residual: 'laurel', norm: 'rmsnorm' });
  const derfEst = estimateArchitectureCost({ d_model: 512, n_layers: 8, n_heads: 8, n_kv_heads: 2, head_dim: 64, mixer: 'gqa', residual: 'prenorm', norm: 'derf' });
  const moeBase = estimateArchitectureCost({ d_model: 512, n_layers: 8, mixer: 'gqa', ffn: 'moe', moe_balance: 'aux_loss' });
  const remoeEst = estimateArchitectureCost({ d_model: 512, n_layers: 8, mixer: 'gqa', ffn: 'moe', moe_balance: 'relu_routing' });
  assert.notEqual(tpaEst.kvOrStateBytesPerToken, gqaBase.kvOrStateBytesPerToken);
  assert.ok(hymbaEst.fixedStateBytes > 0 && hymbaEst.kvOrStateBytesPerToken < gqaBase.kvOrStateBytesPerToken);
  assert.ok(laurelEst.paramsTotal > gqaBase.paramsTotal);
  assert.ok(derfEst.paramsTotal > gqaBase.paramsTotal);
  assert.ok(remoeEst.paramsActive > moeBase.paramsActive);
});
