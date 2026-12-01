import type { CoreTaskScore, Mds6AxisKey, Mds6Diagnostics } from './types';
import { extractMds6Scores, MDS6_AXES } from './tracks.ts';

export type CoreCategory = 'commonsense' | 'knowledge' | 'language' | 'symbolic';
export type CoreMetricKind = 'acc' | 'acc_norm' | 'em';

export interface CoreTaskSpec {
  id: string;
  label: string;
  category: CoreCategory;
  metric: CoreMetricKind;
  random_baseline: number;
}

export const CORE_22_CATALOG: readonly CoreTaskSpec[] = [
  // Commonsense reasoning (9)
  { id: 'piqa', label: 'PIQA', category: 'commonsense', metric: 'acc', random_baseline: 0.5 },
  { id: 'winogrande', label: 'WinoGrande', category: 'commonsense', metric: 'acc', random_baseline: 0.5 },
  { id: 'hellaswag', label: 'HellaSwag', category: 'commonsense', metric: 'acc_norm', random_baseline: 0.25 },
  { id: 'arc_easy', label: 'ARC-Easy', category: 'commonsense', metric: 'acc', random_baseline: 0.25 },
  { id: 'arc_challenge', label: 'ARC-Challenge', category: 'commonsense', metric: 'acc_norm', random_baseline: 0.25 },
  { id: 'boolq', label: 'BoolQ', category: 'commonsense', metric: 'acc', random_baseline: 0.5 },
  { id: 'openbook_qa', label: 'OpenBookQA', category: 'commonsense', metric: 'acc_norm', random_baseline: 0.25 },
  { id: 'social_iqa', label: 'SocialIQA', category: 'commonsense', metric: 'acc', random_baseline: 1 / 3 },
  { id: 'commonsense_qa', label: 'CommonsenseQA', category: 'commonsense', metric: 'acc', random_baseline: 0.2 },
  // World & factual knowledge (4)
  { id: 'mmlu', label: 'MMLU', category: 'knowledge', metric: 'acc', random_baseline: 0.25 },
  { id: 'triviaqa', label: 'TriviaQA', category: 'knowledge', metric: 'em', random_baseline: 0.0 },
  { id: 'nq', label: 'NaturalQuestions', category: 'knowledge', metric: 'em', random_baseline: 0.0 },
  { id: 'jeopardy', label: 'Jeopardy', category: 'knowledge', metric: 'em', random_baseline: 0.0 },
  // Language understanding & reading (5)
  { id: 'lambada', label: 'LAMBADA', category: 'language', metric: 'acc', random_baseline: 0.0 },
  { id: 'squad', label: 'SQuAD', category: 'language', metric: 'em', random_baseline: 0.0 },
  { id: 'coqa', label: 'CoQA', category: 'language', metric: 'em', random_baseline: 0.0 },
  { id: 'copa', label: 'COPA', category: 'language', metric: 'acc', random_baseline: 0.5 },
  { id: 'winograd', label: 'Winograd', category: 'language', metric: 'acc', random_baseline: 0.5 },
  // Symbolic, math & structured comprehension (4)
  { id: 'gsm8k', label: 'GSM8K', category: 'symbolic', metric: 'em', random_baseline: 0.0 },
  { id: 'bbh', label: 'BIG-Bench Hard', category: 'symbolic', metric: 'acc', random_baseline: 0.25 },
  { id: 'agi_eval', label: 'AGIEval', category: 'symbolic', metric: 'acc', random_baseline: 0.25 },
  { id: 'race', label: 'RACE', category: 'symbolic', metric: 'acc', random_baseline: 0.25 },
];

export function centerCoreScore(rawAcc: number, randomBaseline: number): number {
  if (!Number.isFinite(rawAcc) || !Number.isFinite(randomBaseline)) {
    throw new Error('rawAcc and randomBaseline must be finite numbers');
  }
  if (randomBaseline < 0 || randomBaseline >= 1) {
    throw new Error('randomBaseline must lie in [0, 1)');
  }
  return (rawAcc - randomBaseline) / (1 - randomBaseline);
}

export interface ParsedCoreEval {
  preset: string;
  source: string;
  isSyntheticSmoke: boolean;
  coreIndex: number;
  tasks: Record<string, CoreTaskScore>;
}

export function parseCoreEvalPayload(rawJson: unknown, fallbackPreset = 'imported'): ParsedCoreEval {
  if (!rawJson || typeof rawJson !== 'object' || Array.isArray(rawJson)) {
    throw new Error('CORE-22 payload must be a JSON object');
  }
  const obj = rawJson as Record<string, unknown>;
  const rawTasks = (obj.tasks ?? obj.core_tasks) as Record<string, unknown> | undefined;
  if (!rawTasks || typeof rawTasks !== 'object' || Array.isArray(rawTasks)) {
    throw new Error('Missing tasks or core_tasks mapping in CORE-22 JSON');
  }
  const byId = new Map(CORE_22_CATALOG.map((t) => [t.id, t]));
  const tasks: Record<string, CoreTaskScore> = {};
  const centeredVals: number[] = [];

  for (const [tid, entry] of Object.entries(rawTasks)) {
    const spec = byId.get(tid);
    if (!spec || !entry || typeof entry !== 'object' || Array.isArray(entry)) continue;
    const item = entry as Record<string, unknown>;
    const rawAcc = Number(item.raw_acc);
    if (!Number.isFinite(rawAcc)) continue;
    const centered = Number.isFinite(Number(item.centered_score))
      ? Number(item.centered_score)
      : centerCoreScore(rawAcc, spec.random_baseline);
    tasks[tid] = {
      raw_acc: rawAcc,
      centered_score: centered,
      metric: typeof item.metric === 'string' ? item.metric : spec.metric,
      examples: Number.isFinite(Number(item.examples)) ? Number(item.examples) : undefined,
    };
    centeredVals.push(centered);
  }

  if (centeredVals.length === 0) {
    throw new Error('No recognized CORE-22 task entries found in JSON');
  }

  const smokeDetected =
    obj.smoke === true ||
    obj.source === 'synthetic_smoke' ||
    obj.synthetic === true ||
    Object.values(rawTasks).some(
      (v) => v && typeof v === 'object' && (v as Record<string, unknown>).source === 'synthetic_smoke',
    );

  const coreIndex = Number.isFinite(Number(obj.core_score))
    ? Number(obj.core_score)
    : centeredVals.reduce((a, b) => a + b, 0) / centeredVals.length;

  return {
    preset: typeof obj.preset === 'string' && obj.preset ? obj.preset : fallbackPreset,
    source: smokeDetected ? 'synthetic_smoke' : typeof obj.source === 'string' ? obj.source : 'jsonl',
    isSyntheticSmoke: smokeDetected,
    coreIndex,
    tasks,
  };
}

function deterministicUnit(seedStr: string): number {
  let h = 2166136261;
  for (let i = 0; i < seedStr.length; i += 1) {
    h ^= seedStr.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return ((h >>> 0) % 10000) / 10000;
}

export function buildSyntheticSmokeSample(
  referencePreset: string,
  candidatePreset: string,
): {
  isSyntheticSmoke: true;
  reference: Record<string, CoreTaskScore>;
  candidate: Record<string, CoreTaskScore>;
} {
  const reference: Record<string, CoreTaskScore> = {};
  const candidate: Record<string, CoreTaskScore> = {};

  for (const spec of CORE_22_CATALOG) {
    const refOffset = (deterministicUnit(`${referencePreset}:${spec.id}`) - 0.48) * 0.14;
    const candOffset = (deterministicUnit(`${candidatePreset}:${spec.id}`) - 0.45) * 0.16;
    const refRaw = Math.max(0.02, Math.min(0.95, spec.random_baseline + 0.12 + refOffset));
    const candRaw = Math.max(0.02, Math.min(0.95, spec.random_baseline + 0.13 + candOffset));
    reference[spec.id] = {
      raw_acc: Number(refRaw.toFixed(4)),
      centered_score: Number(centerCoreScore(refRaw, spec.random_baseline).toFixed(4)),
      metric: spec.metric,
      examples: 2,
    };
    candidate[spec.id] = {
      raw_acc: Number(candRaw.toFixed(4)),
      centered_score: Number(centerCoreScore(candRaw, spec.random_baseline).toFixed(4)),
      metric: spec.metric,
      examples: 2,
    };
  }

  return { isSyntheticSmoke: true, reference, candidate };
}

export interface ParsedMds6Report {
  kind: 'mds6';
  preset: string;
  schema: string;
  seed?: number;
  vocabSize?: number;
  seqLen?: number;
  elapsedMs?: number;
  allFinite: boolean;
  compositeScore: number;
  axesAboveNoiseFloor: string[];
  axes: Record<
    Mds6AxisKey,
    {
      score: number;
      aboveNoiseFloor: boolean | null;
      randomChanceFloor: number | null;
      ciLow: number | null;
      ciHigh: number | null;
      raw: Record<string, unknown>;
    }
  >;
  rawPayload: Mds6Diagnostics;
}

export function isMds6Payload(rawJson: unknown): boolean {
  if (!rawJson || typeof rawJson !== 'object' || Array.isArray(rawJson)) return false;
  const obj = rawJson as Record<string, unknown>;
  return obj.schema === 'lmhub-diag-v1' || (Boolean(obj.axes) && typeof obj.axes === 'object' && !obj.tasks && !obj.core_tasks);
}

export function parseMds6Payload(rawJson: unknown, fallbackPreset = 'imported'): ParsedMds6Report {
  if (!rawJson || typeof rawJson !== 'object' || Array.isArray(rawJson)) {
    throw new Error('MDS-6 payload must be a JSON object');
  }
  const obj = rawJson as Record<string, unknown>;
  const diag = obj as Mds6Diagnostics;
  const extracted = extractMds6Scores(diag);
  if (!extracted || extracted.composite === null) {
    throw new Error('No recognized MDS-6 axis scores found in lmhub-diag-v1 JSON');
  }

  const axes = {} as ParsedMds6Report['axes'];
  for (const { key } of MDS6_AXES) {
    const score = extracted.axes[key];
    if (score === null || !Number.isFinite(score)) {
      throw new Error(`Missing or non-finite MDS-6 axis score: ${key}`);
    }
    const axisObj = diag.axes?.[key];
    const ciLow = axisObj?.paired_stats?.ci_low;
    const ciHigh = axisObj?.paired_stats?.ci_high;
    const floor = axisObj?.random_chance_floor;
    axes[key] = {
      score,
      aboveNoiseFloor: typeof axisObj?.above_noise_floor === 'boolean'
        ? axisObj.above_noise_floor
        : extracted.aboveList.includes(key)
          ? true
          : null,
      randomChanceFloor: typeof floor === 'number' && Number.isFinite(floor) ? floor : null,
      ciLow: typeof ciLow === 'number' && Number.isFinite(ciLow) ? ciLow : null,
      ciHigh: typeof ciHigh === 'number' && Number.isFinite(ciHigh) ? ciHigh : null,
      raw: (axisObj?.raw && typeof axisObj.raw === 'object' ? axisObj.raw : {}) as Record<string, unknown>,
    };
  }

  return {
    kind: 'mds6',
    preset: typeof obj.preset === 'string' && obj.preset ? obj.preset : fallbackPreset,
    schema: typeof obj.schema === 'string' && obj.schema ? obj.schema : 'lmhub-diag-v1',
    seed: typeof diag.seed === 'number' && Number.isFinite(diag.seed) ? diag.seed : undefined,
    vocabSize: typeof diag.vocab_size === 'number' && Number.isFinite(diag.vocab_size) ? diag.vocab_size : undefined,
    seqLen: typeof diag.seq_len === 'number' && Number.isFinite(diag.seq_len) ? diag.seq_len : undefined,
    elapsedMs: typeof diag.elapsed_ms === 'number' && Number.isFinite(diag.elapsed_ms) ? diag.elapsed_ms : undefined,
    allFinite: extracted.allFinite,
    compositeScore: extracted.composite,
    axesAboveNoiseFloor: extracted.aboveList,
    axes,
    rawPayload: diag,
  };
}

