import { z } from 'zod';
import type {
  ArenaCard,
  BenchmarkData,
  ResearchAtlas,
  T3ScalingManifest,
} from './types';

const finiteNum = z.number().finite();

const LearningPointSchema = z.object({
  step: finiteNum,
  train_loss: finiteNum,
  val_loss: finiteNum,
  val_bpb: finiteNum,
  mqar_acc: finiteNum,
  induction_acc: finiteNum,
});

const HealthSnapshotSchema = z
  .object({
    step: finiteNum.optional(),
    grad_norm: finiteNum.nullable(),
    lm_head_grad_norm: finiteNum.nullable(),
    update_to_weight_rms: finiteNum.nullable(),
    max_attn_logit: finiteNum.nullable(),
    attn_entropy: finiteNum.nullable(),
    hidden_rms_max: finiteNum.nullable(),
    absmax_to_rms: finiteNum.nullable(),
    moe_max_vio: finiteNum.nullable(),
    moe_load_cv: finiteNum.nullable(),
    moe_dead_frac: finiteNum.nullable(),
    moe_tie_ratio: finiteNum.nullable(),
    effective_rank: finiteNum.nullable(),
    nll_p99: finiteNum.nullable(),
    alerts: z.array(z.string()),
    missing_metrics: z.array(z.string()).optional(),
  })
  .passthrough();

const CalibrationSchema = z.object({
  matched: z.boolean(),
  rel_error: finiteNum,
  adjusted_field: z.string(),
  calibrated_width: finiteNum,
  evaluations: finiteNum.optional(),
});

const ConfigSummarySchema = z
  .object({
    d_model: finiteNum,
    n_layers: finiteNum,
    n_heads: finiteNum,
    n_kv_heads: finiteNum,
    head_dim: finiteNum,
    d_ff: finiteNum,
    mixer: z.string(),
    pe: z.string(),
    residual: z.string(),
    norm: z.string(),
    ffn: z.string(),
    loop_mode: z.string(),
    memory_aug: z.string(),
    moe_num_experts: finiteNum,
    moe_top_k: finiteNum,
    chunk_size: finiteNum,
    beta_max: finiteNum,
    learnable_sink: z.boolean(),
    output_gate: z.string(),
    use_xsa: z.boolean(),
  })
  .passthrough();

const IsoFlopRowSchema = z
  .object({
    preset: z.string(),
    config_fingerprint: z.string(),
    protocol_fingerprint: z.string().optional(),
    config_summary: ConfigSummarySchema.partial().optional(),
    optimizer: z.string(),
    steps: finiteNum,
    batch_size: finiteNum,
    seed: finiteNum,
    val_loss: finiteNum,
    val_bpb: finiteNum,
    mqar_acc: finiteNum,
    induction_acc: finiteNum,
    flops_per_token: finiteNum,
    actual_flops_per_token: finiteNum,
    rel_flops_err: finiteNum,
    cumulative_flops_err: finiteNum,
    admitted: z.boolean(),
    params_total: finiteNum,
    params_active: finiteNum,
    params_effective: finiteNum,
    fixed_state_bytes: finiteNum,
    kv_or_state_bytes_per_token: finiteNum,
    tokens_per_sec: finiteNum,
    training_seconds: finiteNum,
    tokens_seen: finiteNum,
    throughput_scope: z.string().optional(),
    parity_preflight: z.record(z.string(), z.unknown()).nullable().optional(),
    learning_curve: z.array(LearningPointSchema),
    health: HealthSnapshotSchema,
    calibration: CalibrationSchema.nullable().optional(),
    triple_alignment: z.record(z.string(), z.unknown()).nullable().optional(),
  })
  .passthrough();

const KvWallBlockSchema = z
  .object({
    seq_lens: z.array(finiteNum),
    curves: z.record(
      z.string(),
      z.array(
        z.union([
          finiteNum,
          z
            .object({
              seq_len: finiteNum,
              kv_gb: finiteNum,
              state_gb: finiteNum,
              total_gb: finiteNum,
              max_concurrency: finiteNum.optional(),
            })
            .passthrough(),
        ]),
      ),
    ),
    crossovers: z.record(z.string(), z.unknown()),
    hw_id: z.string(),
    model_scale: z.string(),
    model_weight_gb: finiteNum,
    weights_fit: z.boolean(),
    assumptions: z.string(),
  })
  .passthrough();

export const BenchmarkDataSchema = z
  .object({
    schema: z.string().optional(),
    fast: z.boolean().optional(),
    protocol: z.record(z.string(), z.unknown()).optional(),
    protocol_fingerprint: z.string().optional(),
    protocol_scope: z.string().optional(),
    isoflop: z
      .object({
        tier: z.string().optional(),
        anchor: z.string().optional(),
        anchor_flops_per_token: finiteNum.optional(),
        batch_size: finiteNum.optional(),
        dataset: z.record(z.string(), z.unknown()).optional(),
        preflight_tolerance: finiteNum.optional(),
        cumulative_tolerance: finiteNum.optional(),
        cost_scope: z.string().optional(),
        results: z.array(IsoFlopRowSchema).min(1),
        baseline: z.string().optional(),
        scope: z.string().optional(),
      })
      .passthrough(),
    optimizers: z
      .object({
        results: z.array(z.record(z.string(), z.unknown())),
      })
      .passthrough(),
    parity: z
      .object({
        results: z.array(z.record(z.string(), z.unknown())),
      })
      .passthrough(),
    scaling: z
      .object({
        tier: z.string().optional(),
        seed: finiteNum.optional(),
        results: z.array(z.record(z.string(), z.unknown())),
        scope: z.string().optional(),
        budget_scope: z.string().optional(),
      })
      .passthrough(),
    mup: z
      .object({
        preset: z.string(),
        steps: finiteNum,
        base_width: finiteNum,
        parameterizations: z.object({
          SP: z.object({
            widths: z.array(z.unknown()),
            slopes: z.union([z.record(z.string(), z.unknown()), z.array(z.record(z.string(), z.unknown()))]),
          }),
          muP: z.object({
            widths: z.array(z.unknown()),
            slopes: z.union([z.record(z.string(), z.unknown()), z.array(z.record(z.string(), z.unknown()))]),
          }),
        }),
        scope: z.string().optional(),
      })
      .passthrough(),
    systems: z
      .object({
        kv_wall: KvWallBlockSchema,
        kv_wall_7b_h100: KvWallBlockSchema.optional(),
        prefill_crossover: z.record(z.string(), z.array(z.record(z.string(), z.unknown()))),
        roofline: z.array(z.record(z.string(), z.unknown())),
        pd_disaggregation: z.array(z.record(z.string(), z.unknown())),
        speculative_decoding: z.array(z.record(z.string(), z.unknown())),
        parallelism: z.array(z.record(z.string(), z.unknown())),
        scope: z.string().optional(),
      })
      .passthrough(),
    ablations: z
      .object({
        suites: z.union([
          z.record(z.string(), z.record(z.string(), z.unknown())),
          z.array(z.record(z.string(), z.unknown())),
        ]),
      })
      .passthrough(),
    conjectures: z
      .object({
        schema: z.string(),
        lab_count: finiteNum,
        labs: z.union([
          z.record(z.string(), z.record(z.string(), z.unknown())),
          z.array(z.record(z.string(), z.unknown())),
        ]),
      })
      .passthrough(),
    vertical_tracks: z
      .object({
        dlm_multiepoch: z.record(z.string(), z.unknown()),
        rlvr_compare: z.array(z.record(z.string(), z.unknown())),
        gym_demo: z.record(z.string(), z.unknown()),
      })
      .passthrough(),
  })
  .passthrough();

export const ResearchAtlasSchema = z
  .object({
    schema: z.string(),
    preset_count: finiteNum,
    presets: z
      .array(
        z
          .object({
            name: z.string(),
            family: z.string(),
            title: z.string(),
            tagline: z.string(),
            domain_code: z.string(),
            arxiv_id: z.string(),
            key_mechanism: z.string(),
            design_caveat: z.string(),
            config_fingerprint: z.string(),
            config_summary: ConfigSummarySchema,
            cost_audit: z
              .object({
                params_total: finiteNum,
                params_active: finiteNum,
                flops_per_token: finiteNum,
                kv_or_state_bytes_per_token: finiteNum,
                fixed_state_bytes: finiteNum,
                unknown_ops: z.record(z.string(), z.unknown()),
              })
              .passthrough(),
            cost_audit_complete: z.boolean(),
          })
          .passthrough(),
      )
      .min(1),
    plugins: z.union([
      z.record(z.string(), z.record(z.string(), z.unknown())),
      z.array(z.record(z.string(), z.unknown())),
    ]),
    plugin_count: finiteNum,
    landscape: z
      .object({
        title: z.string(),
        preset_count: finiteNum,
        plugin_count: finiteNum,
        mixer_count: finiteNum,
        optimizer_count: finiteNum,
        ablation_suite_count: finiteNum,
        conjecture_lab_count: finiteNum,
        rule_count: finiteNum,
        domain_count: finiteNum,
        domains: z.array(z.record(z.string(), z.unknown())),
      })
      .passthrough(),
    design_timeline: z.array(z.record(z.string(), z.unknown())),
    engineering_rules: z.array(z.record(z.string(), z.unknown())),
  })
  .passthrough();

const BudgetSpecSchema = z.object({
  effective_tflops_per_gpu: finiteNum,
  gpu_hours: finiteNum,
  eight_gpu_days: finiteNum,
});

export const T3ScalingManifestSchema = z
  .object({
    schema: z.string(),
    tier: z.string(),
    training_flops: finiteNum,
    protocol: z.string(),
    protocol_fingerprint: z.string(),
    record_fingerprint: z.string().optional(),
    seq_len: finiteNum,
    head_dim: finiteNum,
    budget_scope: z.string(),
    throughput_assumptions: z.record(
      z.string(),
      z.object({
        lower: BudgetSpecSchema,
        central: BudgetSpecSchema,
        higher: BudgetSpecSchema,
      }),
    ),
    cells: z
      .array(
        z.object({
          id: z.string(),
          family: z.string(),
          depth: finiteNum,
          depth_label: z.string(),
          width: finiteNum,
          head_dim: finiteNum,
          seq_len: finiteNum,
          training_flops: finiteNum,
          status: z.enum(['open', 'claimed', 'published']),
          planned_budgets: z.record(
            z.string(),
            z.object({
              lower: BudgetSpecSchema,
              central: BudgetSpecSchema,
              higher: BudgetSpecSchema,
            }),
          ),
        }),
      )
      .min(1),
  })
  .passthrough();

export const ArenaCardSchema = z
  .object({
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
    humanInvolvement: z.string(),
    humanInvolvementLevels: z.record(z.string(), z.string()),
    researchers: z.array(z.unknown()),
    llms: z.array(z.unknown()),
    frameworks: z.array(z.string()),
    candidatesTrained: finiteNum,
    formalAttempts: finiteNum,
    gpuHours: finiteNum.nullable(),
    cpuHours: finiteNum.nullable(),
    selectionSignal: z.string(),
    internetUsed: z.boolean(),
    noveltySummary: z.string(),
    designCaveat: z.string(),
    artifacts: z.record(z.string(), z.string().nullable()),
    verificationMetrics: z.object({
      flops_per_token: finiteNum,
      params_total: finiteNum,
      dev_bpb: finiteNum.nullable(),
    }),
  })
  .passthrough();

export function parseBenchmarkData(raw: unknown): BenchmarkData {
  return BenchmarkDataSchema.parse(raw) as unknown as BenchmarkData;
}

export function parseResearchAtlas(raw: unknown): ResearchAtlas {
  return ResearchAtlasSchema.parse(raw) as unknown as ResearchAtlas;
}

export function parseT3Scaling(raw: unknown): T3ScalingManifest {
  return T3ScalingManifestSchema.parse(raw) as unknown as T3ScalingManifest;
}

export function parseArenaCards(raw: unknown): ArenaCard[] {
  return z.array(ArenaCardSchema).parse(raw) as unknown as ArenaCard[];
}
