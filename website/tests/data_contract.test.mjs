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
  assert.ok(benchmark.isoflop.results.length > 0);
  assert.ok(benchmark.isoflop.results.every((r) => r.admitted));

  assert.equal(atlas.preset_count, atlas.presets.length);
  assert.ok(atlas.presets.length > 0);
  assert.equal(atlas.plugin_count, Object.keys(atlas.plugins).length);
  assert.ok(atlas.landscape.optimizer_count >= benchmark.optimizers.results.length);
  assert.equal(benchmark.conjectures.lab_count, Object.keys(benchmark.conjectures.labs).length);
  assert.equal(atlas.landscape.rule_count, atlas.engineering_rules.length);
  assert.equal(Object.keys(benchmark.ablations.suites).length, atlas.landscape.ablation_suite_count);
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

test('optional catalog and telemetry fields preserve compatibility without fixed counts', () => {
  const raw = readJson('benchmark_data.json');
  const old = structuredClone(raw);
  delete old.systems.hardware;
  delete old.parity.precision;
  delete old.ablations.suite_count;
  assert.equal(parseBenchmarkData(old).isoflop.results.length, raw.isoflop.results.length);
  raw.systems.hardware = [{ id: 'test_device', memory_gb: 80, hbm_bw_tb_s: 3, bf16_tflops: 900 }];
  raw.parity.precision = { custom_regime: { max_abs_diff: 0.001 } };
  raw.ablations.suite_count = Object.keys(raw.ablations.suites).length;
  const parsed = parseBenchmarkData(raw);
  assert.equal(parsed.systems.hardware[0].id, 'test_device');
  assert.deepEqual(parsed.parity.precision, raw.parity.precision);
  assert.equal(parsed.ablations.suite_count, raw.ablations.suite_count);
});

test('nested measured fields reject non-finite values', () => {
  const raw = readJson('benchmark_data.json');
  raw.systems.roofline[0].prefill_ai = Infinity;
  assert.throws(() => parseBenchmarkData(raw));
});
