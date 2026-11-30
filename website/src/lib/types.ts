export type Lang = 'en' | 'zh';
export type Theme = 'light' | 'dark';
export type TabId =
  | 'results'
  | 'leaderboard'
  | 'ablations'
  | 'scaling'
  | 'atlas'
  | 'docs';

export interface LearningPoint {
  step: number;
  train_loss: number;
  val_loss: number;
  val_bpb: number;
  mqar_acc: number;
  induction_acc: number;
}

export interface HealthSnapshot {
  step?: number;
  grad_norm: number | null;
  lm_head_grad_norm: number | null;
  update_to_weight_rms: number | null;
  max_attn_logit: number | null;
  attn_entropy: number | null;
  hidden_rms_max: number | null;
  absmax_to_rms: number | null;
  moe_max_vio: number | null;
  moe_load_cv: number | null;
  moe_dead_frac: number | null;
  moe_tie_ratio: number | null;
  effective_rank: number | null;
  nll_p99: number | null;
  alerts: string[];
  missing_metrics?: string[];
}

export interface CalibrationInfo {
  matched: boolean;
  rel_error: number;
  adjusted_field: string;
  calibrated_width: number;
  evaluations?: number;
}

export interface ConfigSummary {
  d_model: number;
  n_layers: number;
  n_heads: number;
  n_kv_heads: number;
  head_dim: number;
  d_ff: number;
  mixer: string;
  pe: string;
  residual: string;
  norm: string;
  ffn: string;
  loop_mode: string;
  memory_aug: string;
  moe_num_experts: number;
  moe_top_k: number;
  chunk_size: number;
  beta_max: number;
  learnable_sink: boolean;
  output_gate: string;
  use_xsa: boolean;
}

export interface IsoFlopRow {
  preset: string;
  config_fingerprint: string;
  config_summary?: Partial<ConfigSummary>;
  optimizer: string;
  steps: number;
  batch_size: number;
  seed: number;
  val_loss: number;
  val_bpb: number;
  mqar_acc: number;
  induction_acc: number;
  flops_per_token: number;
  actual_flops_per_token: number;
  rel_flops_err: number;
  cumulative_flops_err: number;
  admitted: boolean;
  params_total: number;
  params_active: number;
  params_effective: number;
  fixed_state_bytes: number;
  kv_or_state_bytes_per_token: number;
  tokens_per_sec: number;
  training_seconds: number;
  tokens_seen: number;
  parity_preflight?: {
    passed?: boolean;
    max_diff?: number;
  };
  learning_curve: LearningPoint[];
  health: HealthSnapshot;
  calibration?: CalibrationInfo;
  triple_alignment?: Record<string, unknown>;
}

export interface OptimizerRow {
  optimizer: string;
  config_fingerprint: string;
  val_loss: number;
  val_bpb: number;
  mqar_acc: number;
  induction_acc: number;
  tokens_per_sec: number;
  max_attn_logit: number;
  update_to_weight_rms: number;
  effective_rank: number;
  learning_curve: LearningPoint[];
  health?: HealthSnapshot;
}

export interface ParityRow {
  preset: string;
  config_fingerprint: string;
  chunk_vs_recurrent: {
    passed?: boolean;
    skipped?: boolean;
    reason?: string;
    max_abs_diff?: number;
    max_rel_diff?: number;
    note?: string;
  };
  batch_invariance: {
    passed?: boolean;
    finite?: boolean;
    nontrivial?: boolean;
    max_abs_diff?: number;
  };
  precision: Record<string, unknown>;
}

export interface ScalingRung {
  width: number;
  N: number;
  D: number;
  loss: number;
  val_bpb: number;
  mqar_acc: number;
  induction_acc: number;
  flops_per_token: number;
  admitted: boolean;
  params_total: number;
  params_active: number;
  kv_or_state_bytes_per_token: number;
  tokens_per_sec: number;
  learning_curve?: LearningPoint[];
}

export interface ScalingModel {
  preset: string;
  rungs: ScalingRung[];
  fit: {
    E: number;
    A: number;
    B: number;
    alpha: number;
    beta: number;
    r2: number;
    mape: number;
    rank?: number;
    warnings?: string[];
    law?: string;
  };
}

export interface MuPSlope {
  metric?: string;
  slope?: number;
  target?: number;
  passed?: boolean;
  [k: string]: unknown;
}

export interface MuPData {
  preset: string;
  steps: number;
  base_width: number;
  parameterizations: {
    SP: { widths: number[]; slopes: Record<string, unknown> | MuPSlope[] };
    muP: { widths: number[]; slopes: Record<string, unknown> | MuPSlope[] };
  };
  comparison?: Record<string, unknown>;
  scope?: string;
}

export interface RooflineRow {
  hw_id: string;
  arch: string;
  precision: string;
  prefill_ai: number;
  prefill_tflops: number;
  ttft_ms: number;
  prefill_bottleneck: string;
  decode_ai: number;
  decode_tflops: number;
  tpot_ms: number;
  tps_per_user: number;
  agg_tps: number;
  decode_bottleneck: string;
  gqa_group_ratio: number;
  gqa_tensor_core_eligible: boolean;
  fits_in_hbm: boolean;
  warnings: string[];
}

export interface PrefillCrossoverRow {
  seq_len: number;
  full_ttft_ms: number;
  linear_ttft_ms: number;
  full_tpot_ms: number;
  linear_tpot_ms: number;
  prefill_speedup: number;
  decode_speedup: number;
  linear_prefill_faster: boolean;
  calibration?: string;
}

export interface SpecDecodeRow {
  alpha: number;
  gamma: number;
  batch_size: number;
  is_moe: boolean;
  tau: number;
  expected_tokens: number;
  acceptance_rate: number;
  expert_union_inflation: number;
  relative_step_cost: number;
  speedup: number;
}

export interface PdDisaggRow {
  input_len: number;
  prefix_hit_rate: number;
  turns: number;
  io_ratio: number;
  total_kv_transfer_bytes: number;
  total_kv_transfer_gb: number;
  total_kv_transfer_ms: number;
  best_latency_strategy: string;
  strategies: Record<string, Record<string, number>>;
}

export interface ParallelismPlan {
  name: string;
  inputs: {
    params_total_b: number;
    params_active_b: number;
    n_layers: number;
    d_model: number;
    seq_len: number;
    n_gpus: number;
    tp: number;
    pp: number;
    ep: number;
    cp: number;
  };
  weights_gb: number;
  grads_gb: number;
  optim_gb: number;
  activations_gb: number;
  fsdp_transient_gb: number;
  total_gb: number;
  fits_in_hbm: boolean;
  tp_sp_comm_ms: number;
  pp_bubble_frac: number;
  ep_alltoall_ms: number;
  cp_comm_ms: number;
  fsdp_comm_ms: number;
  mfu: number;
  step_time_ms: number;
  dp: number;
  microbatches: number;
  warnings: string[];
}

export interface KvWallPoint {
  seq_len: number;
  kv_gb: number;
  state_gb: number;
  total_gb: number;
  max_concurrency?: number;
}

export interface SystemsData {
  kv_wall: {
    seq_lens: number[];
    curves: Record<string, Array<number | KvWallPoint>>;
    crossovers: Record<string, unknown>;
    hw_id: string;
    model_scale: string;
    model_weight_gb: number;
    weights_fit: boolean;
    assumptions: Record<string, unknown>;
  };
  prefill_crossover: Record<string, PrefillCrossoverRow[]>;
  roofline: RooflineRow[];
  pd_disaggregation: PdDisaggRow[];
  speculative_decoding: SpecDecodeRow[];
  parallelism: ParallelismPlan[];
  scope?: string;
}

export interface AblationArm {
  arm: string;
  factor_settings: Record<string, unknown>;
  val_bpb: number;
  val_loss: number;
  mqar_acc: number;
  induction_acc: number;
  state_track_acc?: number;
  delta_val_bpb: number;
  delta_mqar_acc: number;
  flops_per_token: number;
  params_total: number;
  params_active: number;
  params_effective?: number;
  fixed_state_bytes: number;
  kv_or_state_bytes_per_token: number;
  admitted: boolean;
  comparison_status: string;
  calibration?: CalibrationInfo;
  triple_alignment?: Record<string, unknown>;
}

export interface AblationSuite {
  suite: string;
  title: string;
  axis: string;
  description: string;
  anchor_arm: string;
  source_provenance: string;
  results: AblationArm[];
  single_factor_contrasts?: Array<Record<string, unknown>> | Record<string, unknown>;
  preflight_tolerance?: number;
  cumulative_tolerance?: number;
}

export interface ConjectureLab {
  id: string;
  title: string;
  category: string;
  source_provenance: string;
  hypothesis: string;
  controls: string;
  caveat: string;
  metrics: Record<string, unknown>;
  verdict: string;
  elapsed_seconds?: number;
}

export interface VerticalTracks {
  dlm_multiepoch: {
    epochs: number;
    steps_per_epoch: number;
    curves: Array<Record<string, number>>;
    interpretation: string;
  };
  rlvr_compare: Array<{
    algorithm: string;
    task: string;
    group_size: number;
    use_tis: boolean;
    mismatch_noise: number;
    note: string;
    final_metrics: Record<string, number>;
  }>;
  gym_demo: {
    status: string;
    smoke_passed: boolean;
    check_status: string;
    evidence_verified: boolean;
    note: string;
    budget_before: Record<string, unknown>;
    budget_after: Record<string, unknown>;
  };
}

export interface BenchmarkData {
  schema: string;
  fast: boolean;
  protocol: Record<string, unknown>;
  protocol_fingerprint: string;
  protocol_scope: string;
  isoflop: {
    results: IsoFlopRow[];
    baseline?: string;
    scope?: string;
  };
  optimizers: {
    results: OptimizerRow[];
  };
  parity: {
    results: ParityRow[];
  };
  scaling: {
    results: ScalingModel[];
    scope?: string;
  };
  mup: MuPData;
  systems: SystemsData;
  ablations: {
    suites: Record<string, AblationSuite> | AblationSuite[];
  };
  conjectures: {
    schema: string;
    lab_count: number;
    labs: Record<string, ConjectureLab> | ConjectureLab[];
  };
  vertical_tracks: VerticalTracks;
}

export interface PresetRecord {
  name: string;
  family: string;
  title: string;
  tagline: string;
  domain_code: string;
  arxiv_id: string;
  key_mechanism: string;
  design_caveat: string;
  config_fingerprint: string;
  config_summary: ConfigSummary;
  cost_audit: {
    params_total: number;
    params_active: number;
    flops_per_token: number;
    kv_or_state_bytes_per_token: number;
    fixed_state_bytes: number;
    unknown_ops: Record<string, unknown>;
  };
  cost_audit_complete: boolean;
}

export interface PluginRecord {
  name: string;
  family?: string;
  title?: string;
  description?: string;
  path?: string;
  [k: string]: unknown;
}

export interface DomainInfo {
  id: string;
  name: string;
  zh_name: string;
  focus: string;
  zh_focus: string;
  preset_count: number;
}

export interface DesignMilestone {
  id: string;
  stage: number;
  tag: string;
  title: string;
  zh_title: string;
  rule: string;
  zh_rule: string;
}

export interface EngineeringRule {
  rank: number;
  domain: string;
  chapter: string;
  pitfall: string;
  rule: string;
  zh_domain?: string;
  zh_pitfall?: string;
  zh_rule?: string;
}

export interface ResearchAtlas {
  schema: string;
  preset_count: number;
  presets: PresetRecord[];
  plugins: Record<string, PluginRecord> | PluginRecord[];
  plugin_count: number;
  landscape: {
    title: string;
    preset_count: number;
    plugin_count: number;
    mixer_count: number;
    optimizer_count: number;
    ablation_suite_count: number;
    conjecture_lab_count: number;
    rule_count: number;
    domain_count: number;
    domains: DomainInfo[];
  };
  design_timeline: DesignMilestone[];
  engineering_rules: EngineeringRule[];
}
