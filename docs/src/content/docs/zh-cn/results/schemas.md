---
title: 数据与导出契约（Schemas）
description: benchmark_data.json、research_atlas.json、results/runs/*.json 与 lmhub-run-audit-v1 / lmhub-diag-v1 / lmhub-fairness-ledger-v1 字段说明。
---

观测台所消费的 JSON 载荷通过 `python3 -m lmhub export-site` 生成，并在前端由 Zod（`website/src/lib/schemas.ts`）执行严格运行时校验：

- **`benchmark_data.json`**：严格有限浮点数（`allow_nan=False`），涵盖 `isoflop`（`tier: "T0"` / `"T0-v2"`、110 个默认候选、训练轨迹点、一致性预检、14 项健康信号 + 分角色 Frobenius 范数遥测、双口径 FLOPs、三指标对齐、`MDS-6` 六维诊断与 `FairnessLedger` 状态）、`optimizers`（30 种优化器，含 `Pion`、`MuonH`）、`parity`、`scaling`、`mup`、`systems`（16 套硬件配置）、`ablations`（20 组）、`conjectures`（45 项实验室）、`vertical_tracks` 与可选的 `universal_scaling_reference` / `fixed_tpp_ladder`（`lmhub-fixed-tpp-ladder-v1`）。
- **`research_atlas.json`**：包含全部 258 个经过算力审计的预设（含 `tier` 分层）、16 个插件、12 个研究域、7 项原则、工程验证规则、T2-50B/T3 清单摘要及 Arena 披露卡片。
- **`results/runs/*.json` 及审计/诊断契约**：可通过 `python3 -m lmhub export-run --check` 校验的不可变运行档案，并配套 `lmhub-run-audit-v1`（`lmhub audit-run` 事后审计）、`lmhub-audit-v1`（预检账本）、`lmhub-diag-v1`（`MDS-6` 诊断）、`lmhub-fairness-ledger-v1`（`FairnessLedger` 公平准入）、`lmhub-universal-fit-v1` 与 `lmhub-throughput-v1`。
