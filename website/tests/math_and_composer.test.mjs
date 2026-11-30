import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { estimateArchitectureCost, LINEAR_MIXERS } from '../src/lib/math.ts';

const ROOT = path.resolve(import.meta.dirname, '..');
const atlas = JSON.parse(fs.readFileSync(path.join(ROOT, 'src/data/research_atlas.json'), 'utf8'));

test('LINEAR_MIXERS covers all specialized linear mixer slugs and estimateArchitectureCost works for all 129 presets', () => {
  for (const slug of ['mom', 'ham', 'cyfa', 'kla', 'eda', 'lightning', 'mlstm', 'gdn', 'kda']) {
    assert.ok(LINEAR_MIXERS.has(slug), `missing ${slug}`);
  }
  assert.equal(atlas.presets.length, 129);
  for (const preset of atlas.presets) {
    const est = estimateArchitectureCost({ ...preset.config_summary, seq_len: 2048 });
    assert.ok(Number.isFinite(est.paramsTotal) && est.paramsTotal > 0, preset.name);
    assert.ok(Number.isFinite(est.paramsActive) && est.paramsActive > 0, preset.name);
    assert.ok(Number.isFinite(est.flopsPerToken) && est.flopsPerToken > 0, preset.name);
    assert.ok(Number.isFinite(est.kvOrStateBytesPerToken), preset.name);
    assert.ok(Number.isFinite(est.fixedStateBytes), preset.name);
  }
});
