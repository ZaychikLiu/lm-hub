import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';

const ROOT = path.resolve(import.meta.dirname, '..');
const benchmark = JSON.parse(fs.readFileSync(path.join(ROOT, 'src/data/benchmark_data.json'), 'utf8'));

test('Roofline unlocks all 10 hardware targets and KV Wall exposes all 12 architecture curves', () => {
  const gpus = new Set(benchmark.systems.roofline.map((r) => r.hw_id));
  assert.equal(gpus.size, 10);
  const kvCurves = Object.keys(benchmark.systems.kv_wall.curves);
  assert.equal(kvCurves.length, 12);
  assert.ok(benchmark.systems.kv_wall_7b_h100);
  assert.equal(benchmark.systems.speculative_decoding.length, 96);
});
