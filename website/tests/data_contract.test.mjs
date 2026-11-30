import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import {
  parseArenaCards,
  parseBenchmarkData,
  parseResearchAtlas,
  parseT3Scaling,
} from '../src/lib/schemas.ts';

const ROOT = path.resolve(import.meta.dirname, '..');
const readJson = (rel) => JSON.parse(fs.readFileSync(path.join(ROOT, 'src/data', rel), 'utf8'));

test('benchmark_data, research_atlas, t3_scaling, and arena_cards satisfy strict Zod contracts', () => {
  const benchmark = parseBenchmarkData(readJson('benchmark_data.json'));
  const atlas = parseResearchAtlas(readJson('research_atlas.json'));
  const t3 = parseT3Scaling(readJson('t3_scaling.json'));
  const arena = parseArenaCards(readJson('arena_cards.json'));

  assert.equal(benchmark.isoflop.tier, 'T0');
  assert.equal(benchmark.isoflop.results.length, 14);
  assert.ok(benchmark.isoflop.results.every((r) => r.admitted));

  assert.equal(atlas.preset_count, 129);
  assert.equal(atlas.presets.length, 129);
  assert.equal(atlas.plugin_count, 8);
  assert.equal(atlas.landscape.optimizer_count, 19);
  assert.equal(benchmark.conjectures.lab_count, 24);
  assert.equal(atlas.landscape.rule_count, 31);

  assert.equal(t3.tier, 'T3');
  assert.equal(t3.cells.length, 16);
  assert.ok(t3.cells.every((c) => c.status === 'open'));

  assert.ok(arena.length >= 2);
});

test('exported observatory data contains zero local paths or forbidden internal strings', () => {
  for (const name of ['benchmark_data.json', 'research_atlas.json', 't3_scaling.json', 'arena_cards.json']) {
    const raw = fs.readFileSync(path.join(ROOT, 'src/data', name), 'utf8');
    assert.equal(/\/Users\/|\bFLA\b|flash-linear-attention|WeChat|微信|群聊|日报|修内科|SuSun/.test(raw), false, name);
  }
});
