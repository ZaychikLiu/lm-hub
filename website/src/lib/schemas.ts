import { z } from 'zod';
import type { LearningPoint, HealthSnapshot, CalibrationInfo, ParityCheckSummary, TripleAlignmentSummary, CoreTaskScore, IsoFlopRow, OptimizerRow, ParityRow, ScalingRung, ScalingModel, MuPWidthRow, MuPSlope, MuPData, RooflineRow, PrefillCrossoverRow, SpecDecodeRow, PdTurnRow, PdDisaggRow, ParallelismPlan, KvWallPoint, KvWallBlock, KernelCapabilities, T2WeightsCell, T2WeightsManifest, MultimodalDemo, SystemsData, AblationArm, AblationSuite, ConjectureLab, DlmCurveSeries, VerticalTracks, BenchmarkData, PresetRecord, PluginRecord, DomainInfo, DesignMilestone, EngineeringRule, ResearchAtlas, T3BudgetSpec, T3Cell, T3ScalingManifest, ArenaCard } from './types';

export const LearningPointSchema: z.ZodType<LearningPoint> = z.object({
  step: z.number().finite(),
  train_loss: z.number().finite(),
  val_loss: z.number().finite(),
  val_bpb: z.number().finite(),
  mqar_acc: z.number().finite(),
  induction_acc: z.number().finite(),
}).passthrough();

export const HealthSnapshotSchema: z.ZodType<HealthSnapshot> = z.object({
  step: z.number().finite().optional(),
  grad_norm: z.union([z.number().finite(), z.null()]),
  lm_head_grad_norm: z.union([z.number().finite(), z.null()]),
  update_to_weight_rms: z.union([z.number().finite(), z.null()]),
  max_attn_logit: z.union([z.number().finite(), z.null()]),
  attn_entropy: z.union([z.number().finite(), z.null()]),
  hidden_rms_max: z.union([z.number().finite(), z.null()]),
  absmax_to_rms: z.union([z.number().finite(), z.null()]),
  moe_max_vio: z.union([z.number().finite(), z.null()]),
  moe_load_cv: z.union([z.number().finite(), z.null()]),
  moe_dead_frac: z.union([z.number().finite(), z.null()]),
  moe_tie_ratio: z.union([z.number().finite(), z.null()]),
  effective_rank: z.union([z.number().finite(), z.null()]),
  nll_p99: z.union([z.number().finite(), z.null()]),
  alerts: z.array(z.string()),
  missing_metrics: z.array(z.string()).optional(),
}).passthrough();

export const CalibrationInfoSchema: z.ZodType<CalibrationInfo> = z.object({
  matched: z.boolean(),
  rel_error: z.number().finite(),
  adjusted_field: z.string().optional(),
  calibrated_width: z.number().finite().optional(),
  evaluations: z.number().finite().optional(),
}).passthrough();

export const ConfigSummarySchema = z.object({
  softcap_mode: z.enum(['tanh', 'isru']).optional(),
  lm_loss_mode: z.enum(['cross_entropy', 'spherical', 'renyi', 'tsallis_fy']).optional(),
  stable_gdn2_mode: z.enum(['symmetric', 'd_clamp', 'j_proj']).optional(),
  value_embed_pattern: z.enum(['all', 'ends']).optional(),
  moe_expert_ffn: z.enum(['swiglu', 'relu2', 'conv_swiglu', 'situ_glu']).optional(),
  layer_mixers: z.array(z.string()).optional(),
  hybrid_global_mixer: z.string().optional(),
  hybrid_global_pe: z.string().optional(),
  lm_loss_alpha: z.number().finite().optional(),
  situ_beta1: z.number().finite().optional(),
  situ_beta2: z.number().finite().optional(),
  logit_softcap: z.number().finite().optional(),
  rope_base: z.number().finite().optional(),
  hybrid_global_every: z.number().finite().optional(),
  vocab_size: z.number().finite().optional(),
  kv_lora_rank: z.number().finite().optional(),
  q_lora_rank: z.number().finite().optional(),
  rope_head_dim: z.number().finite().optional(),
  moe_num_shared: z.number().finite().optional(),
  window_size: z.number().finite().optional(),
  engram_table_size: z.number().finite().optional(),
  engram_dim: z.number().finite().optional(),
  engram_ngram: z.number().finite().optional(),
  dsa_indexer_dim: z.number().finite().optional(),
  key_offset: z.boolean().optional(),
  paired_heads: z.boolean().optional(),
  moe_bottleneck_norm: z.boolean().optional(),
  moe_renorm: z.boolean().optional(),
  qk_norm: z.boolean().optional(),
  v_norm: z.boolean().optional(),
  use_value_embed: z.boolean().optional(),
  use_smear: z.boolean().optional(),
  use_backout: z.boolean().optional(),
  tie_embeddings: z.boolean().optional(),
  attnres_separate_sublayers: z.boolean().optional(),
  kv_share_mode: z.enum(['none', 'cla', 'ced']).optional(),
  kv_share_tail_layers: z.number().finite().optional(),
  kv_equal_global_only: z.boolean().optional(),
  talking_heads: z.boolean().optional(),
  bitnet_ternary: z.boolean().optional(),
  gka_ridge_ratio: z.number().finite().optional(),
  gka_cheb_iters: z.number().finite().optional(),
  twilight_top_p: z.number().finite().optional(),
  powlu_degree: z.number().finite().optional(),
  attn_temp_mode: z.enum(['none', 'irope', 'ssmax', 'yarn_mscale']).optional(),
  attn_temp_scale: z.number().finite().optional(),
  attn_temp_floor: z.number().finite().optional(),
  hybrid_global_rope_base: z.number().finite().optional(),
  attn_logit_softcap: z.union([z.number().finite(), z.null()]).optional(),
  use_layer_scalar: z.boolean().optional(),
  lm_z_loss_coef: z.number().finite().optional(),
  mtp_mode: z.enum(['parallel_linear', 'sequential_block']).optional(),
  precond_squash_x: z.number().finite().optional(),
  kv_equal: z.boolean().optional(),
  swiglu_clamp: z.number().finite().optional(),
  use_mtp_heads: z.union([z.number().finite(), z.boolean()]).optional(),
  d_model: z.number().finite(),
  n_layers: z.number().finite(),
  n_heads: z.number().finite(),
  n_kv_heads: z.number().finite(),
  head_dim: z.number().finite(),
  d_ff: z.number().finite(),
  mixer: z.string(),
  pe: z.string(),
  residual: z.string(),
  norm: z.string(),
  ffn: z.string(),
  loop_mode: z.string(),
  loop_repeats: z.number().finite().optional(),
  loop_share_global_kv: z.boolean().optional(),
  memory_aug: z.string(),
  moe_num_experts: z.number().finite(),
  moe_top_k: z.number().finite(),
  moe_expert_dim: z.number().finite().optional(),
  moe_latent_dim: z.number().finite().optional(),
  moe_loop_router_mode: z.string().optional(),
  moe_balance: z.string().optional(),
  chunk_size: z.number().finite(),
  beta_max: z.number().finite(),
  learnable_sink: z.boolean(),
  output_gate: z.string(),
  use_xsa: z.boolean(),
}).passthrough();

export const ParityCheckSummarySchema: z.ZodType<ParityCheckSummary> = z.object({
  passed: z.boolean().optional(),
  skipped: z.boolean().optional(),
  reason: z.string().optional(),
  finite: z.boolean().optional(),
  nontrivial: z.boolean().optional(),
  max_abs_diff: z.number().finite().optional(),
  max_rel_diff: z.number().finite().optional(),
  mae: z.number().finite().optional(),
  cosine_sim: z.number().finite().optional(),
  top20_kl: z.number().finite().optional(),
  top1_flip_rate: z.number().finite().optional(),
  relative_final_state_drift: z.number().finite().optional(),
  state_drift_available: z.boolean().optional(),
  batch_size: z.number().finite().optional(),
  note: z.string().optional(),
}).passthrough();

export const TripleAlignmentSummarySchema: z.ZodType<TripleAlignmentSummary> = z.object({
  flops_rel_err: z.number().finite().optional(),
  active_param_ratio: z.number().finite().optional(),
  cache_bytes_ratio: z.number().finite().optional(),
  triple_aligned: z.boolean().optional(),
}).passthrough();

export const CoreTaskScoreSchema: z.ZodType<CoreTaskScore> = z.object({
  raw_acc: z.number().finite(),
  centered_score: z.number().finite(),
  metric: z.string().optional(),
  examples: z.number().finite().optional(),
}).passthrough();

export const IsoFlopRowSchema: z.ZodType<IsoFlopRow> = z.object({
  preset: z.string(),
  config_fingerprint: z.string(),
  protocol_fingerprint: z.string().optional(),
  config_summary: ConfigSummarySchema.partial().optional(),
  optimizer: z.string(),
  steps: z.number().finite(),
  batch_size: z.number().finite(),
  seed: z.number().finite(),
  val_loss: z.number().finite(),
  val_bpb: z.number().finite(),
  mqar_acc: z.number().finite(),
  induction_acc: z.number().finite(),
  flops_per_token: z.number().finite(),
  actual_flops_per_token: z.number().finite(),
  rel_flops_err: z.number().finite(),
  cumulative_flops_err: z.number().finite(),
  admitted: z.boolean(),
  params_total: z.number().finite(),
  params_active: z.number().finite(),
  params_effective: z.number().finite(),
  params_dense_equiv: z.number().finite().optional(),
  effective_depth: z.number().finite().optional(),
  algorithmic_flops_per_token: z.number().finite().optional(),
  executed_reference_flops_per_token: z.number().finite().optional(),
  cost_basis: z.string().optional(),
  comparison_basis: z.string().optional(),
  loop_repeats: z.number().finite().optional(),
  loop_share_global_kv: z.boolean().optional(),
  moe_expert_dim: z.number().finite().optional(),
  moe_latent_dim: z.number().finite().optional(),
  moe_loop_router_mode: z.string().optional(),
  moe_balance: z.string().optional(),
  fixed_state_bytes: z.number().finite(),
  kv_or_state_bytes_per_token: z.number().finite(),
  tokens_per_sec: z.number().finite(),
  training_seconds: z.number().finite(),
  tokens_seen: z.number().finite(),
  throughput_scope: z.string().optional(),
  parity_preflight: z.union([z.lazy(() => ParityCheckSummarySchema), z.null()]).optional(),
  learning_curve: z.array(z.lazy(() => LearningPointSchema)),
  health: z.lazy(() => HealthSnapshotSchema),
  calibration: z.union([z.lazy(() => CalibrationInfoSchema), z.null()]).optional(),
  triple_alignment: z.union([z.lazy(() => TripleAlignmentSummarySchema), z.null()]).optional(),
  core_tasks: z.record(z.string(), z.lazy(() => CoreTaskScoreSchema)).optional(),
}).passthrough();

export const OptimizerRowSchema: z.ZodType<OptimizerRow> = z.object({
  optimizer: z.string(),
  config_fingerprint: z.string(),
  val_loss: z.number().finite(),
  val_bpb: z.number().finite(),
  mqar_acc: z.number().finite(),
  induction_acc: z.number().finite(),
  tokens_per_sec: z.number().finite(),
  max_attn_logit: z.number().finite(),
  update_to_weight_rms: z.number().finite(),
  effective_rank: z.number().finite(),
  throughput_scope: z.string().optional(),
  learning_curve: z.array(z.lazy(() => LearningPointSchema)),
  health: z.lazy(() => HealthSnapshotSchema).optional(),
}).passthrough();

export const ParityRowSchema: z.ZodType<ParityRow> = z.object({
  preset: z.string(),
  config_fingerprint: z.string(),
  chunk_vs_recurrent: z.lazy(() => ParityCheckSummarySchema),
  batch_invariance: z.lazy(() => ParityCheckSummarySchema),
  precision: z.record(z.string(), z.record(z.string(), z.number().finite())),
}).passthrough();

export const ScalingRungSchema: z.ZodType<ScalingRung> = z.object({
  width: z.number().finite(),
  N: z.number().finite(),
  D: z.number().finite(),
  loss: z.number().finite(),
  val_bpb: z.number().finite(),
  mqar_acc: z.number().finite(),
  induction_acc: z.number().finite(),
  flops_per_token: z.number().finite(),
  admitted: z.boolean(),
  params_total: z.number().finite(),
  params_active: z.number().finite(),
  kv_or_state_bytes_per_token: z.number().finite(),
  tokens_per_sec: z.number().finite(),
  learning_curve: z.array(z.lazy(() => LearningPointSchema)).optional(),
}).passthrough();

export const ScalingModelSchema: z.ZodType<ScalingModel> = z.object({
  preset: z.string(),
  rungs: z.array(z.lazy(() => ScalingRungSchema)),
  fit: z.object({
  E: z.number().finite(),
  A: z.number().finite(),
  B: z.number().finite(),
  alpha: z.number().finite(),
  beta: z.number().finite(),
  r2: z.number().finite(),
  mape: z.number().finite(),
  rank: z.number().finite().optional(),
  warnings: z.array(z.string()).optional(),
  law: z.string().optional(),
  passed: z.boolean().optional(),
}).passthrough(),
}).passthrough();

export const MuPWidthRowSchema: z.ZodType<MuPWidthRow> = z.object({
  width: z.number().finite(),
  config_fingerprint: z.string().optional(),
  act_rms: z.number().finite(),
  delta_h_rms: z.number().finite(),
  logit_rms: z.number().finite(),
  final_loss: z.number().finite(),
  parity_preflight: z.union([z.lazy(() => ParityCheckSummarySchema), z.null()]).optional(),
}).passthrough();

export const MuPSlopeSchema: z.ZodType<MuPSlope> = z.object({
  metric: z.string().optional(),
  slope: z.number().finite().optional(),
  target: z.number().finite().optional(),
  passed: z.boolean().optional(),
}).passthrough();

export const MuPDataSchema: z.ZodType<MuPData> = z.object({
  preset: z.string(),
  steps: z.number().finite(),
  base_width: z.number().finite(),
  tier: z.string().optional(),
  parameterizations: z.object({
  SP: z.object({
  widths: z.array(z.union([z.number().finite(), z.lazy(() => MuPWidthRowSchema)])),
  slopes: z.union([z.record(z.string(), z.unknown()), z.array(z.lazy(() => MuPSlopeSchema))]),
}).passthrough(),
  muP: z.object({
  widths: z.array(z.union([z.number().finite(), z.lazy(() => MuPWidthRowSchema)])),
  slopes: z.union([z.record(z.string(), z.unknown()), z.array(z.lazy(() => MuPSlopeSchema))]),
}).passthrough(),
}).passthrough(),
  comparison: z.record(z.string(), z.unknown()).optional(),
  measurement: z.string().optional(),
  scope: z.string().optional(),
}).passthrough();

export const RooflineRowSchema: z.ZodType<RooflineRow> = z.object({
  hw_id: z.string(),
  arch: z.string(),
  precision: z.string(),
  prefill_ai: z.number().finite(),
  prefill_tflops: z.number().finite(),
  ttft_ms: z.number().finite(),
  prefill_bottleneck: z.string(),
  decode_ai: z.number().finite(),
  decode_tflops: z.number().finite(),
  tpot_ms: z.number().finite(),
  tps_per_user: z.number().finite(),
  agg_tps: z.number().finite(),
  decode_bottleneck: z.string(),
  gqa_group_ratio: z.number().finite(),
  gqa_tensor_core_eligible: z.boolean(),
  fits_in_hbm: z.boolean(),
  warnings: z.array(z.string()),
}).passthrough();

export const PrefillCrossoverRowSchema: z.ZodType<PrefillCrossoverRow> = z.object({
  seq_len: z.number().finite(),
  full_ttft_ms: z.number().finite(),
  linear_ttft_ms: z.number().finite(),
  full_tpot_ms: z.number().finite(),
  linear_tpot_ms: z.number().finite(),
  prefill_speedup: z.number().finite(),
  decode_speedup: z.number().finite(),
  linear_prefill_faster: z.boolean(),
  calibration: z.string().optional(),
}).passthrough();

export const SpecDecodeRowSchema: z.ZodType<SpecDecodeRow> = z.object({
  alpha: z.number().finite(),
  gamma: z.number().finite(),
  batch_size: z.number().finite(),
  is_moe: z.boolean(),
  tau: z.number().finite(),
  expected_tokens: z.number().finite(),
  acceptance_rate: z.number().finite(),
  expert_union_inflation: z.number().finite(),
  relative_step_cost: z.number().finite(),
  speedup: z.number().finite(),
}).passthrough();

export const PdTurnRowSchema: z.ZodType<PdTurnRow> = z.object({
  turn: z.number().finite(),
  context_tokens: z.number().finite(),
  prefill_tokens: z.number().finite(),
  kv_transfer_bytes: z.number().finite(),
  kv_transfer_ms: z.number().finite(),
  prefill_ms: z.number().finite(),
  decode_tpot_ms: z.number().finite(),
  dcp_tpot_ms: z.number().finite(),
  colocated_chunked_prefill_ms: z.number().finite(),
  pd_disaggregation_ms: z.number().finite(),
  dcp_ms: z.number().finite(),
}).passthrough();

export const PdDisaggRowSchema: z.ZodType<PdDisaggRow> = z.object({
  input_len: z.number().finite(),
  prefix_hit_rate: z.number().finite(),
  turns: z.array(z.lazy(() => PdTurnRowSchema)),
  io_ratio: z.number().finite(),
  total_kv_transfer_bytes: z.number().finite(),
  total_kv_transfer_gb: z.number().finite(),
  total_kv_transfer_ms: z.number().finite(),
  best_latency_strategy: z.string(),
  assumptions: z.union([z.array(z.string()), z.string()]),
  strategies: z.record(z.string(), z.record(z.string(), z.number().finite())),
}).passthrough();

export const ParallelismPlanSchema: z.ZodType<ParallelismPlan> = z.object({
  name: z.string(),
  inputs: z.object({
  params_total_b: z.number().finite(),
  params_active_b: z.number().finite(),
  n_layers: z.number().finite(),
  d_model: z.number().finite(),
  seq_len: z.number().finite(),
  n_gpus: z.number().finite(),
  tp: z.number().finite(),
  pp: z.number().finite(),
  ep: z.number().finite(),
  cp: z.number().finite(),
}).passthrough(),
  weights_gb: z.number().finite(),
  grads_gb: z.number().finite(),
  optim_gb: z.number().finite(),
  activations_gb: z.number().finite(),
  fsdp_transient_gb: z.number().finite(),
  total_gb: z.number().finite(),
  fits_in_hbm: z.boolean(),
  tp_sp_comm_ms: z.number().finite(),
  pp_bubble_frac: z.number().finite(),
  ep_alltoall_ms: z.number().finite(),
  cp_comm_ms: z.number().finite(),
  fsdp_comm_ms: z.number().finite(),
  mfu: z.number().finite(),
  step_time_ms: z.number().finite(),
  dp: z.number().finite(),
  microbatches: z.number().finite(),
  warnings: z.array(z.string()),
}).passthrough();

export const KvWallPointSchema: z.ZodType<KvWallPoint> = z.object({
  seq_len: z.number().finite(),
  kv_gb: z.number().finite(),
  state_gb: z.number().finite(),
  total_gb: z.number().finite(),
  max_concurrency: z.number().finite().optional(),
}).passthrough();

export const KvWallBlockSchema: z.ZodType<KvWallBlock> = z.object({
  seq_lens: z.array(z.number().finite()),
  curves: z.record(z.string(), z.array(z.union([z.number().finite(), z.lazy(() => KvWallPointSchema)]))),
  crossovers: z.record(z.string(), z.union([z.object({
  equal_seq_len: z.number().finite().optional(),
  first_smaller_seq_len: z.number().finite().optional(),
}).passthrough(), z.unknown()])),
  hw_id: z.string(),
  model_scale: z.string(),
  model_weight_gb: z.number().finite(),
  weights_fit: z.boolean(),
  assumptions: z.string(),
}).passthrough();

export const KernelCapabilitiesSchema: z.ZodType<KernelCapabilities> = z.object({
  schema: z.string().optional(),
  torch: z.boolean().optional(),
  cuda: z.boolean().optional(),
  mps: z.boolean().optional(),
  flash_attn: z.boolean().optional(),
  linear_triton: z.boolean().optional(),
  torch_xla: z.boolean().optional(),
  jax: z.boolean().optional(),
  linear_triton_mixers: z.number().finite().optional(),
  sparse_flex_mixers: z.number().finite().optional(),
}).passthrough();

export const T2WeightsCellSchema: z.ZodType<T2WeightsCell> = z.object({
  id: z.string(),
  preset: z.string().optional(),
  status: z.string(),
  core_score: z.union([z.number().finite(), z.null()]).optional(),
  val_bpb: z.union([z.number().finite(), z.null()]).optional(),
  hf_weights: z.union([z.string(), z.null()]).optional(),
}).passthrough();

export const T2WeightsManifestSchema: z.ZodType<T2WeightsManifest> = z.object({
  schema: z.string().optional(),
  tier: z.string().optional(),
  protocol: z.string().optional(),
  tokens: z.number().finite().optional(),
  status: z.string().optional(),
  dataset: z.object({ name: z.string().optional(), revision: z.string().optional() }).passthrough().optional(),
  evaluation: z.string().optional(),
  weights_registry: z.object({ status: z.string().optional(), entries: z.array(z.unknown()).optional() }).passthrough().optional(),
  cells: z.array(z.lazy(() => T2WeightsCellSchema)).optional(),
}).passthrough();

export const MultimodalDemoSchema: z.ZodType<MultimodalDemo> = z.object({
  schema: z.string().optional(),
  tier: z.string().optional(),
  status: z.string(),
  preset: z.string(),
  pe: z.string().optional(),
  vision_tokens: z.number().finite(),
  text_tokens: z.number().finite(),
  loss: z.number().finite(),
  grads_finite: z.boolean(),
  note: z.string(),
}).passthrough();

export const SystemsDataSchema: z.ZodType<SystemsData> = z.object({
  hardware: z.array(z.record(z.string(), z.unknown())).optional(),
  kernel_capabilities: z.lazy(() => KernelCapabilitiesSchema).optional(),
  kv_wall: z.lazy(() => KvWallBlockSchema),
  kv_wall_7b_h100: z.lazy(() => KvWallBlockSchema).optional(),
  prefill_crossover: z.record(z.string(), z.array(z.lazy(() => PrefillCrossoverRowSchema))),
  roofline: z.array(z.lazy(() => RooflineRowSchema)),
  pd_disaggregation: z.array(z.lazy(() => PdDisaggRowSchema)),
  speculative_decoding: z.array(z.lazy(() => SpecDecodeRowSchema)),
  parallelism: z.array(z.lazy(() => ParallelismPlanSchema)),
  scope: z.string().optional(),
}).passthrough();

export const AblationArmSchema: z.ZodType<AblationArm> = z.object({
  arm: z.string(),
  factor_settings: z.record(z.string(), z.unknown()),
  val_bpb: z.number().finite(),
  val_loss: z.number().finite(),
  mqar_acc: z.number().finite(),
  induction_acc: z.number().finite(),
  state_track_acc: z.number().finite().optional(),
  delta_val_bpb: z.number().finite(),
  delta_mqar_acc: z.number().finite(),
  flops_per_token: z.number().finite(),
  params_total: z.number().finite(),
  params_active: z.number().finite(),
  params_effective: z.number().finite().optional(),
  fixed_state_bytes: z.number().finite(),
  kv_or_state_bytes_per_token: z.number().finite(),
  admitted: z.boolean(),
  comparison_status: z.string(),
  calibration: z.union([z.lazy(() => CalibrationInfoSchema), z.null()]).optional(),
  triple_alignment: z.union([z.lazy(() => TripleAlignmentSummarySchema), z.null()]).optional(),
  core_tasks: z.record(z.string(), z.lazy(() => CoreTaskScoreSchema)).optional(),
}).passthrough();

export const AblationSuiteSchema: z.ZodType<AblationSuite> = z.object({
 comparison_basis: z.string().optional(),
  suite: z.string(),
  title: z.string(),
  axis: z.string(),
  description: z.string(),
  anchor_arm: z.string(),
  source_provenance: z.string(),
  results: z.array(z.lazy(() => AblationArmSchema)),
  single_factor_contrasts: z.union([z.array(z.record(z.string(), z.unknown())), z.record(z.string(), z.unknown())]).optional(),
  preflight_tolerance: z.number().finite().optional(),
  cumulative_tolerance: z.number().finite().optional(),
}).passthrough();

export const ConjectureLabSchema: z.ZodType<ConjectureLab> = z.object({
  id: z.string(),
  title: z.string(),
  category: z.string(),
  source_provenance: z.string(),
  hypothesis: z.string(),
  controls: z.string(),
  caveat: z.string(),
  metrics: z.record(z.string(), z.unknown()),
  verdict: z.string(),
  elapsed_seconds: z.number().finite().optional(),
}).passthrough();

export const DlmCurveSeriesSchema: z.ZodType<DlmCurveSeries> = z.object({
  train_loss: z.array(z.number().finite()).optional(),
  val_loss: z.array(z.number().finite()).optional(),
  val_bpb: z.array(z.number().finite()).optional(),
}).catchall(z.array(z.number().finite()).optional());

export const VerticalTracksSchema: z.ZodType<VerticalTracks> = z.object({
  dlm_multiepoch: z.object({
  epochs: z.number().finite(),
  steps_per_epoch: z.number().finite(),
  curves: z.union([z.record(z.string(), z.lazy(() => DlmCurveSeriesSchema)), z.array(z.record(z.string(), z.number().finite()))]),
  interpretation: z.string(),
}).passthrough(),
  rlvr_compare: z.array(z.object({
  algorithm: z.string(),
  task: z.string(),
  group_size: z.number().finite(),
  use_tis: z.boolean(),
  mismatch_noise: z.number().finite(),
  note: z.string(),
  final_metrics: z.record(z.string(), z.number().finite()),
}).passthrough()),
  gym_demo: z.object({
  status: z.string(),
  smoke_passed: z.boolean(),
  check_status: z.string(),
  evidence_verified: z.boolean(),
  note: z.string(),
    budget_before: z.record(z.string(), z.unknown()),
    budget_after: z.record(z.string(), z.unknown()),
  }).passthrough(),
  multimodal_demo: z.lazy(() => MultimodalDemoSchema).optional(),
  kernel_capabilities: z.lazy(() => KernelCapabilitiesSchema).optional(),
}).passthrough();

export const BenchmarkDataSchema: z.ZodType<BenchmarkData> = z.object({
  schema: z.string().optional(),
  fast: z.boolean().optional(),
  protocol: z.record(z.string(), z.unknown()).optional(),
  protocol_fingerprint: z.string().optional(),
  protocol_scope: z.string().optional(),
  hardware: z.array(z.record(z.string(), z.unknown())).optional(),
  hardware_count: z.number().finite().optional(),
  t2_50b: z.lazy(() => T2WeightsManifestSchema).optional(),
  kernel_capabilities: z.lazy(() => KernelCapabilitiesSchema).optional(),
  axes: z.record(z.string(), z.unknown()).optional(),
  tiers: z.union([z.record(z.string(), z.unknown()), z.array(z.record(z.string(), z.unknown()))]).optional(),
  isoflop: z.object({
  tier: z.string().optional(),
  anchor: z.string().optional(),
  anchor_flops_per_token: z.number().finite().optional(),
  batch_size: z.number().finite().optional(),
  dataset: z.record(z.string(), z.unknown()).optional(),
  preflight_tolerance: z.number().finite().optional(),
  cumulative_tolerance: z.number().finite().optional(),
  cost_scope: z.string().optional(),
  results: z.array(z.lazy(() => IsoFlopRowSchema)),
  baseline: z.string().optional(),
  scope: z.string().optional(),
}).passthrough(),
  optimizers: z.object({
  results: z.array(z.lazy(() => OptimizerRowSchema)),
}).passthrough(),
  parity: z.object({
 precision: z.record(z.string(), z.unknown()).optional(),
 precision_scope: z.string().optional(),
  results: z.array(z.lazy(() => ParityRowSchema)),
}).passthrough(),
  scaling: z.object({
  tier: z.string().optional(),
  seed: z.number().finite().optional(),
  results: z.array(z.lazy(() => ScalingModelSchema)),
  scope: z.string().optional(),
  budget_scope: z.string().optional(),
}).passthrough(),
  mup: z.lazy(() => MuPDataSchema),
  systems: z.lazy(() => SystemsDataSchema),
  ablations: z.object({
 suite_count: z.number().finite().optional(),
  suites: z.union([z.record(z.string(), z.lazy(() => AblationSuiteSchema)), z.array(z.lazy(() => AblationSuiteSchema))]),
}).passthrough(),
  conjectures: z.object({
  schema: z.string(),
  lab_count: z.number().finite(),
  labs: z.union([z.record(z.string(), z.lazy(() => ConjectureLabSchema)), z.array(z.lazy(() => ConjectureLabSchema))]),
}).passthrough(),
  vertical_tracks: z.lazy(() => VerticalTracksSchema),
}).passthrough();

export const PresetRecordSchema: z.ZodType<PresetRecord> = z.object({
  public_url: z.string().optional(),
  tier: z.string().optional(),
  name: z.string(),
  family: z.string(),
  title: z.string(),
  tagline: z.string(),
  domain_code: z.string(),
  arxiv_id: z.string(),
  key_mechanism: z.string(),
  design_caveat: z.string(),
  config_fingerprint: z.string(),
  config_summary: z.lazy(() => ConfigSummarySchema),
  cost_audit: z.object({
  params_total: z.number().finite(),
  params_active: z.number().finite(),
  flops_per_token: z.number().finite(),
  kv_or_state_bytes_per_token: z.number().finite(),
  fixed_state_bytes: z.number().finite(),
  unknown_ops: z.record(z.string(), z.unknown()),
}).passthrough(),
  cost_audit_complete: z.boolean(),
}).passthrough();

export const PluginRecordSchema: z.ZodType<PluginRecord> = z.object({
  name: z.string(),
  family: z.string().optional(),
  title: z.string().optional(),
  description: z.string().optional(),
  options: z.record(z.string(), z.unknown()).optional(),
  layer_multiple: z.number().finite().optional(),
  config_fields: z.record(z.string(), z.string()).optional(),
}).passthrough();

export const DomainInfoSchema: z.ZodType<DomainInfo> = z.object({
  id: z.string(),
  name: z.string(),
  zh_name: z.string(),
  focus: z.string(),
  zh_focus: z.string(),
  preset_count: z.number().finite(),
}).passthrough();

export const DesignMilestoneSchema: z.ZodType<DesignMilestone> = z.object({
  id: z.string(),
  stage: z.number().finite(),
  tag: z.string(),
  title: z.string(),
  zh_title: z.string(),
  rule: z.string(),
  zh_rule: z.string(),
}).passthrough();

export const EngineeringRuleSchema: z.ZodType<EngineeringRule> = z.object({
  rank: z.number().finite(),
  domain: z.string(),
  chapter: z.string(),
  pitfall: z.string(),
  rule: z.string(),
  zh_domain: z.string().optional(),
  zh_pitfall: z.string().optional(),
  zh_rule: z.string().optional(),
}).passthrough();

export const ResearchAtlasSchema: z.ZodType<ResearchAtlas> = z.object({
  schema: z.string(),
  preset_count: z.number().finite(),
  presets: z.array(z.lazy(() => PresetRecordSchema)),
  plugins: z.union([z.record(z.string(), z.lazy(() => PluginRecordSchema)), z.array(z.lazy(() => PluginRecordSchema))]),
  plugin_count: z.number().finite(),
  landscape: z.object({
  title: z.string(),
  preset_count: z.number().finite(),
  plugin_count: z.number().finite(),
  mixer_count: z.number().finite(),
  optimizer_count: z.number().finite(),
  ablation_suite_count: z.number().finite(),
  conjecture_lab_count: z.number().finite(),
  rule_count: z.number().finite(),
  domain_count: z.number().finite(),
  hardware_count: z.number().finite().optional(),
  axes: z.record(z.string(), z.unknown()).optional(),
  tiers: z.union([z.record(z.string(), z.unknown()), z.array(z.record(z.string(), z.unknown()))]).optional(),
  domains: z.array(z.lazy(() => DomainInfoSchema)),
}).passthrough(),
  hardware: z.array(z.record(z.string(), z.unknown())).optional(),
  hardware_count: z.number().finite().optional(),
  t2_50b: z.lazy(() => T2WeightsManifestSchema).optional(),
  kernel_capabilities: z.lazy(() => KernelCapabilitiesSchema).optional(),
  axes: z.record(z.string(), z.unknown()).optional(),
  optimizers: z.array(z.union([z.string(), z.record(z.string(), z.unknown())])).optional(),
  tiers: z.union([z.record(z.string(), z.unknown()), z.array(z.record(z.string(), z.unknown()))]).optional(),
  design_timeline: z.array(z.lazy(() => DesignMilestoneSchema)),
  engineering_rules: z.array(z.lazy(() => EngineeringRuleSchema)),
}).passthrough();

export const T3BudgetSpecSchema: z.ZodType<T3BudgetSpec> = z.object({
  effective_tflops_per_gpu: z.number().finite(),
  gpu_hours: z.number().finite(),
  eight_gpu_days: z.number().finite(),
}).passthrough();

export const T3CellSchema: z.ZodType<T3Cell> = z.object({
 arch_binding: z.object({preset: z.string().optional()}).passthrough().optional(),
  id: z.string(),
  family: z.string(),
  depth: z.number().finite(),
  depth_label: z.string(),
  width: z.number().finite(),
  head_dim: z.number().finite(),
  seq_len: z.number().finite(),
  training_flops: z.number().finite(),
  status: z.union([z.literal('open'), z.literal('claimed'), z.literal('published')]),
  planned_budgets: z.record(z.string(), z.record(z.union([z.literal('lower'), z.literal('central'), z.literal('higher')]), z.lazy(() => T3BudgetSpecSchema))),
}).passthrough();

export const T3ScalingManifestSchema: z.ZodType<T3ScalingManifest> = z.object({
  schema: z.string(),
  tier: z.string(),
  training_flops: z.number().finite(),
  protocol: z.string(),
  protocol_fingerprint: z.string(),
  record_fingerprint: z.string().optional(),
  seq_len: z.number().finite(),
  head_dim: z.number().finite(),
  budget_scope: z.string(),
  throughput_assumptions: z.record(z.string(), z.record(z.union([z.literal('lower'), z.literal('central'), z.literal('higher')]), z.lazy(() => T3BudgetSpecSchema))),
  cells: z.array(z.lazy(() => T3CellSchema)),
}).passthrough();

export const ArenaCardSchema: z.ZodType<ArenaCard> = z.object({
  schema: z.string(),
  id: z.string(),
  title: z.string(),
  tier: z.string(),
  status: z.string(),
  verification: z.string(),
  methodId: z.string(),
  runIds: z.array(z.string()),
  modelHash: z.string(),
  protocolHash: z.string(),
  record_fingerprint: z.string().optional(),
  humanInvolvement: z.union([z.literal('L0'), z.literal('L1'), z.literal('L2'), z.literal('L3'), z.string()]),
  humanInvolvementLevels: z.record(z.string(), z.string()),
  researchers: z.array(z.union([z.string(), z.object({
  name: z.string(),
  role: z.string().optional(),
}).passthrough()])),
  llms: z.array(z.union([z.string(), z.object({
  name: z.string(),
  version: z.string().optional(),
  role: z.string().optional(),
}).passthrough()])),
  frameworks: z.array(z.string()),
  candidatesTrained: z.number().finite(),
  formalAttempts: z.number().finite(),
  gpuHours: z.union([z.number().finite(), z.null()]),
  cpuHours: z.union([z.number().finite(), z.null()]),
  selectionSignal: z.string(),
  internetUsed: z.boolean(),
  noveltySummary: z.string(),
  designCaveat: z.string(),
  artifacts: z.record(z.string(), z.union([z.string(), z.null()])),
  verificationMetrics: z.object({
  flops_per_token: z.number().finite(),
  params_total: z.number().finite(),
  dev_bpb: z.union([z.number().finite(), z.null()]),
}).passthrough(),
}).passthrough();

export function parseBenchmarkData(raw: unknown): z.infer<typeof BenchmarkDataSchema> { return BenchmarkDataSchema.parse(raw); }
export function parseResearchAtlas(raw: unknown): z.infer<typeof ResearchAtlasSchema> { return ResearchAtlasSchema.parse(raw); }
export function parseT2Scaling(raw: unknown): z.infer<typeof T2WeightsManifestSchema> { return T2WeightsManifestSchema.parse(raw); }
export function parseT3Scaling(raw: unknown): z.infer<typeof T3ScalingManifestSchema> { return T3ScalingManifestSchema.parse(raw); }
export function parseArenaCards(raw: unknown): z.infer<typeof ArenaCardSchema>[] { return z.array(ArenaCardSchema).parse(raw); }
