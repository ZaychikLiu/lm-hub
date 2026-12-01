import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { spawnSync } from 'node:child_process';
import {
  ConfigSummarySchema,
  parseAblationsPayload,
  parseArenaCards,
  parseBenchmarkData,
  parseCoreResults,
  parseFixedTppLadder,
  parseLabsTracksPayload,
  parseResearchAtlas,
  parseScalingSystemsPayload,
  parseSearchIndex,
  parseT2Scaling,
  parseT3Scaling,
  parseUniversalScalingReference,
} from '../src/lib/schemas.ts';

const ROOT = path.resolve(import.meta.dirname, '..');
const readJson = (rel) => JSON.parse(fs.readFileSync(path.join(ROOT, 'src/data', rel), 'utf8'));

test('benchmark_data, research_atlas, t3_scaling, and arena_cards satisfy strict Zod contracts', () => {
  const benchmark = parseBenchmarkData(readJson('benchmark_data.json'));
  const atlas = parseResearchAtlas(readJson('research_atlas.json'));
  const t3 = parseT3Scaling(readJson('t3_scaling.json'));
  const arena = parseArenaCards(readJson('arena_cards.json'));

  assert.equal(benchmark.isoflop.tier, 'T0-v2');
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

  const t2Path = path.join(ROOT, 'src/data/t2_50b.json');
  if (fs.existsSync(t2Path)) {
    const t2 = parseT2Scaling(readJson('t2_50b.json'));
    assert.equal(t2.tier, 'T2');
    assert.ok(t2.cells.length > 0);
    assert.ok(t2.cells.every((c) => c.status === 'open'));
  }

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


test('catalog matches v0.5/v0.6/v0.7 exported architectures, optimizers, and labs', () => {
  const atlas = parseResearchAtlas(readJson('research_atlas.json'));
  const benchmark = parseBenchmarkData(readJson('benchmark_data.json'));
  const isV07Export = atlas.landscape.optimizer_count >= 30;
  const isV06Export = atlas.preset_count >= 258;
  assert.ok(atlas.preset_count === 244 || atlas.preset_count === 258, `unexpected preset_count ${atlas.preset_count}`);
  assert.equal(atlas.landscape.optimizer_count, isV07Export ? 30 : isV06Export ? 29 : 28);
  assert.equal(atlas.landscape.conjecture_lab_count, benchmark.conjectures.lab_count);
  assert.ok(benchmark.conjectures.lab_count >= (isV07Export ? 45 : 42));
  for (const name of ['k3', 'nanogpt_speedrun', 'situ_glu_gqa', 'mudd_gqa', 'half_trunc_rope_gqa', 'isru_softcap_gqa', 'tsallis_fy_gqa', 'paired_head_gqa', 'stable_gdn2_dclamp', 'stable_gdn2_jproj', 'moe_no_renorm']) {
    const preset = atlas.presets.find((p) => p.name === name);
    assert.ok(preset, name);
    assert.equal(preset.cost_audit_complete, true, name);
    assert.ok(preset.cost_audit.params_total > 0, name);
  }
});

test('new config fields and optional v0.5 payloads are validated rather than silently passed through', () => {
  const schema = ConfigSummarySchema.partial();
  assert.equal(
    schema.parse({
      softcap_mode: 'isru',
      lm_loss_mode: 'tsallis_fy',
      lm_loss_alpha: 1.5,
      stable_gdn2_mode: 'j_proj',
      value_embed_pattern: 'ends',
      moe_expert_ffn: 'situ_glu',
      kv_share_mode: 'cla',
      kv_share_tail_layers: 2,
      kv_equal_global_only: true,
      talking_heads: true,
      bitnet_ternary: true,
      gka_ridge_ratio: 0.02,
      gka_cheb_iters: 8,
      twilight_top_p: 0.9,
      powlu_degree: 3,
      attn_temp_mode: 'irope',
      attn_temp_scale: 0.1,
      attn_temp_floor: 8192,
      hybrid_global_rope_base: 100000,
      attn_logit_softcap: null,
      use_layer_scalar: true,
      lm_z_loss_coef: 1e-4,
      mtp_mode: 'sequential_block',
    }).kv_share_mode,
    'cla',
  );
  for (const bad of [
    { softcap_mode: 'unknown' },
    { lm_loss_mode: 'unknown' },
    { stable_gdn2_mode: 'unknown' },
    { value_embed_pattern: 'unknown' },
    { kv_share_mode: 'unknown' },
    { attn_temp_mode: 'unknown' },
    { mtp_mode: 'unknown' },
    { talking_heads: 'yes' },
    { bitnet_ternary: 1 },
    { paired_heads: 'true' },
    { moe_renorm: 0 },
    { lm_loss_alpha: Infinity },
    { situ_beta1: NaN },
    { gka_ridge_ratio: Infinity },
    { lm_z_loss_coef: NaN },
  ]) {
    assert.equal(schema.safeParse(bad).success, false);
  }

  const raw = readJson('benchmark_data.json');
  raw.t2_50b = { schema: 'lmhub-t2-50b-v1', tier: 'T2', status: 'open', cells: [{ id: 'dense_gqa', status: 'open', core_score: null }] };
  raw.kernel_capabilities = { schema: 'lmhub-kernel-capabilities-v1', torch: true, cuda: false };
  raw.vertical_tracks.kernel_capabilities = { schema: 'lmhub-kernel-capabilities-v1', torch: true, cuda: false, linear_triton: false };
  raw.vertical_tracks.multimodal_demo = {
    schema: 'lmhub-multimodal-demo-v1',
    tier: 'T0',
    status: 'scaffold_verified',
    preset: 'dense_gqa',
    vision_tokens: 4,
    text_tokens: 8,
    loss: 5.5,
    grads_finite: true,
    note: 'smoke check',
  };
  raw.isoflop.results[0] = {
    ...raw.isoflop.results[0],
    track: 'moe_240_tpp',
    eval_mode: 'unweighted_bpb_probe',
    above_noise_floor: true,
    noise_floor: 0.004,
    seed_std: { val_bpb: 0.0021, mqar_acc: 0.015 },
    ci_95: { val_bpb: [2.41, 2.42] },
    copy_induction: 0.62,
    state_tracking: 0.58,
    fairness: {
      schema: 'lmhub-fairness-ledger-v1',
      admitted: true,
      badge: 'ADMITTED',
      eval_mode: 'unweighted_bpb_probe',
      triple_aligned: true,
      health_passed: true,
      statistically_significant: true,
      above_noise_floor: true,
      hpo_budget_matched: true,
      rel_flops_err: 0.004,
      cumulative_flops_err: 0.008,
      disqualification_reasons: [],
    },
    mds6: {
      schema: 'lmhub-diag-v1',
      composite_score: 0.72,
      all_finite: true,
      axes_above_noise_floor: ['recall_needle', 'state_tracking', 'copy_induction', 'long_context_slope'],
      axis_scores: {
        recall_needle: 0.81,
        state_tracking: 0.64,
        copy_induction: 0.75,
        long_context_slope: 0.70,
        tokenizer_audit_bpb: 0.66,
        spike_forensics: 0.76,
      },
    },
  };
  const parsed = parseBenchmarkData(raw);
  assert.equal(parsed.t2_50b.status, 'open');
  assert.equal(parsed.kernel_capabilities.torch, true);
  assert.equal(parsed.vertical_tracks.kernel_capabilities.linear_triton, false);
  assert.equal(parsed.vertical_tracks.multimodal_demo.grads_finite, true);
  assert.equal(parsed.isoflop.results[0].fairness?.badge, 'ADMITTED');
  assert.equal(parsed.isoflop.results[0].mds6?.composite_score, 0.72);

  const badT0v2 = structuredClone(raw);
  badT0v2.isoflop.results[0].mds6 = { composite_score: NaN };
  assert.throws(() => parseBenchmarkData(badT0v2));
});

test('v0.7 fixed_tpp_ladder and universal_scaling_reference schemas enforce open status and finite values', () => {
  const ladderPath = path.resolve(ROOT, '../configs/scaling/fixed_tpp_ladder.json');
  const rawLadder = JSON.parse(fs.readFileSync(ladderPath, 'utf8'));
  const ladder = parseFixedTppLadder(rawLadder);
  assert.equal(ladder.schema, 'lmhub-fixed-tpp-ladder-v1');
  assert.equal(ladder.status, 'open');
  assert.equal(ladder.cells.length, 80);
  assert.ok(ladder.cells.every((c) => c.status === 'open' && c.val_loss === null && c.core_score === null));

  const badStatus = structuredClone(rawLadder);
  badStatus.cells[0].status = 'fabricated';
  assert.throws(() => parseFixedTppLadder(badStatus));

  const badMetric = structuredClone(rawLadder);
  badMetric.cells[0].val_loss = Infinity;
  assert.throws(() => parseFixedTppLadder(badMetric));

  const rawUniversal = {
    schema: 'lmhub-universal-scaling-reference-v1',
    synthetic_reference: true,
    t0_micro_extrapolation_prohibited: true,
    schedules: {
      cosine: {
        synthetic_reference: true,
        schedule: 'cosine',
        L_star: 1.7596,
        alpha: 15.4643,
        beta: 0.08117,
        T_offset: 30.672,
        L_offset: 1.7598,
        collapse_r2: 0.999982,
        collapse_rmse: 0.001538,
        parametric_phi: { A: 1.0, Q: 0.5, R: 0.2, S0: 0.05, fitted_phi: [2.345, 1.2137, 1.0] },
        early_stop_20pct: { prefix_fraction: 0.2, true_terminal_loss: 2.16, predicted_terminal_loss: 2.1605, anchored_terminal_loss: 2.1578, anomaly_detected: false },
        scale_regime_guard: { extrapolation_valid: true, warnings: [] },
      },
      constant_contrast: {
        synthetic_reference: true,
        schedule: 'constant',
        collapse_r2: 0.999983,
        collapse_rmse: 0.001714,
        scale_regime_guard: { extrapolation_valid: false, warnings: ['Constant LR lacks decay phase'] },
      },
    },
    horizon_scaling_rules: {
      sqrt_t: { lr: 5e-4, weight_decay: 0.05, cumulative_decay_exposure_ratio: 1.0 },
    },
  };
  const parsedUniversal = parseUniversalScalingReference(rawUniversal);
  assert.equal(parsedUniversal.schedules?.cosine.collapse_r2, 0.999982);
  assert.equal(parsedUniversal.schedules?.constant_contrast.scale_regime_guard?.extrapolation_valid, false);

  const badUniversal = structuredClone(rawUniversal);
  badUniversal.schedules.cosine.T_offset = NaN;
  assert.throws(() => parseUniversalScalingReference(badUniversal));

  const rawBench = readJson('benchmark_data.json');
  rawBench.fixed_tpp_ladder = rawLadder;
  rawBench.universal_scaling_reference = rawUniversal;
  const parsedBench = parseBenchmarkData(rawBench);
  assert.equal(parsedBench.fixed_tpp_ladder?.cells.length, 80);
  assert.equal(parsedBench.universal_scaling_reference?.schedules?.cosine.schedule, 'cosine');
});

test('frontend 30 optimizer choices and exported catalog agree with backend registrations', async () => {
  const { COMPOSER_OPTIMIZERS } = await import('../src/lib/composerConfig.ts');
  assert.equal(COMPOSER_OPTIMIZERS.length, 30);
  const result = spawnSync('python3', ['-B', '-c', `
import ast, json
from lmhub.models.registry import PRESETS

def assignment(filename, name):
    tree = ast.parse(open(filename).read())
    return next(node.value for node in tree.body if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets))
optimizers = ast.literal_eval(assignment('lmhub/optim/optimizers.py', 'SUPPORTED_OPTIMIZERS'))
presets = ast.literal_eval(assignment('lmhub/experiments/runner.py', 'DEFAULT_PRESETS'))
labs = assignment('lmhub/experiments/conjectures.py', '_SPECS')
print(json.dumps({'optimizers': optimizers, 'default_presets': presets, 'labs': len(labs.elts), 'presets': list(PRESETS)}))
`], { cwd: path.resolve(ROOT, '..'), encoding: 'utf8', env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' } });
  assert.equal(result.status, 0, result.stderr);
  const backend = JSON.parse(result.stdout);
  assert.deepEqual([...COMPOSER_OPTIMIZERS], backend.optimizers);
  assert.ok(backend.presets.length >= 258, `expected >= 258 backend presets, got ${backend.presets.length}`);
  assert.ok(backend.default_presets.length >= 65, `expected >= 65 default presets, got ${backend.default_presets.length}`);
  assert.ok(backend.labs >= 45, `expected >= 45 conjecture labs, got ${backend.labs}`);
  const atlasJson = readJson('research_atlas.json');
  if (atlasJson.preset_count === backend.presets.length) {
    assert.deepEqual(atlasJson.presets.map((p) => p.name).sort(), backend.presets.sort());
  }
});

test('v0.8 split static JSON payloads satisfy strict Zod contracts when exported', () => {
  const files = [
    ['core_results.json', parseCoreResults],
    ['ablations_data.json', parseAblationsPayload],
    ['labs_tracks_data.json', parseLabsTracksPayload],
    ['scaling_systems_data.json', parseScalingSystemsPayload],
    ['search_index.json', parseSearchIndex],
  ];
  for (const [fname] of files) {
    assert.ok(fs.existsSync(path.join(ROOT, 'src/data', fname)), `missing split payload ${fname}`);
  }
  const core = parseCoreResults(readJson('core_results.json'));
  const abl = parseAblationsPayload(readJson('ablations_data.json'));
  const labs = parseLabsTracksPayload(readJson('labs_tracks_data.json'));
  const scalingSys = parseScalingSystemsPayload(readJson('scaling_systems_data.json'));
  const idx = parseSearchIndex(readJson('search_index.json'));
  assert.ok(core.isoflop.results.length > 0);
  assert.ok(Object.keys(abl.ablations.suites).length >= 20);
  assert.equal(labs.conjectures.lab_count, 45);
  assert.ok(scalingSys.scaling.results.length > 0);
  assert.ok(idx.presets.length >= 258);
});
