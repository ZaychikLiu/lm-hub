import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildSyntheticSmokeSample,
  CORE_22_CATALOG,
  centerCoreScore,
  parseCoreEvalPayload,
} from '../src/lib/coreTasks.ts';

test('CORE_22_CATALOG defines 22 unique tasks across all 4 categories', () => {
  assert.equal(CORE_22_CATALOG.length, 22);
  const ids = new Set(CORE_22_CATALOG.map((t) => t.id));
  assert.equal(ids.size, 22);
  const cats = new Set(CORE_22_CATALOG.map((t) => t.category));
  assert.deepEqual([...cats].sort(), ['commonsense', 'knowledge', 'language', 'symbolic']);
});

test('centerCoreScore normalizes raw accuracy relative to random baseline', () => {
  assert.equal(centerCoreScore(0.5, 0.5), 0);
  assert.equal(centerCoreScore(1.0, 0.25), 1);
  assert.ok(Math.abs(centerCoreScore(0.75, 0.5) - 0.5) < 1e-9);
  assert.throws(() => centerCoreScore(0.5, 1.0));
});

test('parseCoreEvalPayload handles valid and invalid payloads cleanly', () => {
  const parsed = parseCoreEvalPayload({
    preset: 'kda',
    source: 'jsonl',
    tasks: {
      piqa: { raw_acc: 0.7, centered_score: 0.4 },
      gsm8k: { raw_acc: 0.3, centered_score: 0.3 },
    },
  });
  assert.equal(parsed.preset, 'kda');
  assert.equal(parsed.isSyntheticSmoke, false);
  assert.equal(Object.keys(parsed.tasks).length, 2);

  const smokeParsed = parseCoreEvalPayload({
    preset: 'dense_gqa',
    smoke: true,
    tasks: { piqa: { raw_acc: 0.5, centered_score: 0.0, source: 'synthetic_smoke' } },
  });
  assert.equal(smokeParsed.isSyntheticSmoke, true);

  assert.throws(() => parseCoreEvalPayload({ tasks: {} }));
});

test('buildSyntheticSmokeSample flags non-benchmark smoke origin explicitly', () => {
  const sample = buildSyntheticSmokeSample('dense_gqa', 'kda');
  assert.equal(sample.isSyntheticSmoke, true);
  assert.equal(Object.keys(sample.reference).length, 22);
  assert.equal(Object.keys(sample.candidate).length, 22);
});
