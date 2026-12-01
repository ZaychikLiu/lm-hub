import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildSyntheticSmokeSample,
  CORE_22_CATALOG,
  centerCoreScore,
  isMds6Payload,
  parseCoreEvalPayload,
  parseMds6Payload,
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

test('isMds6Payload and parseMds6Payload validate lmhub-diag-v1 diagnostic JSON', () => {
  const payload = {
    schema: 'lmhub-diag-v1',
    preset: 'kda',
    composite_score: 0.71,
    all_finite: true,
    axes_above_noise_floor: ['recall_needle', 'copy_induction', 'spike_forensics'],
    axes: {
      recall_needle: { score: 0.82, above_noise_floor: true, random_chance_floor: 0.25 },
      state_tracking: { score: 0.55, above_noise_floor: false },
      copy_induction: { score: 0.88, above_noise_floor: true },
      long_context_slope: { score: 0.65 },
      tokenizer_audit_bpb: { score: 0.60 },
      spike_forensics: { score: 0.76, above_noise_floor: true },
    },
  };
  assert.equal(isMds6Payload(payload), true);
  assert.equal(isMds6Payload({ tasks: { piqa: { raw_acc: 0.5, centered_score: 0 } } }), false);
  const report = parseMds6Payload(payload);
  assert.equal(report.preset, 'kda');
  assert.equal(report.compositeScore, 0.71);
  assert.equal(report.axesAboveNoiseFloor.length, 3);
  assert.equal(report.axes.recall_needle.randomChanceFloor, 0.25);
  assert.throws(() => parseMds6Payload({ schema: 'lmhub-diag-v1', axes: { recall_needle: { score: 0.5 } } }));
});
