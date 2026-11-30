import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { spawnSync } from 'node:child_process';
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
  assert.equal(benchmark.isoflop.results.length, 22);
  assert.ok(benchmark.isoflop.results.every((r) => r.admitted));

  assert.equal(atlas.preset_count, 143);
  assert.equal(atlas.presets.length, 143);
  assert.equal(atlas.plugin_count, 8);
  assert.equal(atlas.landscape.optimizer_count, 19);
  assert.equal(benchmark.conjectures.lab_count, 30);
  assert.equal(atlas.landscape.rule_count, 31);
  assert.equal(Object.keys(benchmark.ablations.suites).length, 14);
  assert.equal(benchmark.vertical_tracks.gym_demo.smoke_passed, true);

  assert.equal(t3.tier, 'T3');
  assert.equal(t3.cells.length, 16);
  assert.ok(t3.cells.every((c) => c.status === 'open'));

  assert.ok(arena.length >= 2);
});

test('exported observatory data passes the shared public hygiene policy', () => {
  const result = spawnSync('python3', ['-c',
    'import json, runpy, sys; report = runpy.run_path("lmhub/checks/public.py")["check_public_repo"](); print(json.dumps(report)); sys.exit(not report["passed"])',
  ], {
    cwd: path.resolve(ROOT, '..'), encoding: 'utf8',
    env: { ...process.env, OMP_NUM_THREADS: '1' },
  });
  assert.equal(result.status, 0, result.stdout + result.stderr);
});
