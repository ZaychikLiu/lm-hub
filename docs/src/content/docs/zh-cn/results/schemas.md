---
title: 数据与导出契约（Schemas）
description: benchmark_data.json、research_atlas.json、results/runs/*.json 与 lmhub-audit-v1 字段说明。
---

观测台所消费的 JSON 载荷通过 `python3 -m lmhub export-site` 生成，并在前端由 Zod（`website/src/lib/schemas.ts`）执行严格运行时校验：

- **`benchmark_data.json`**：严格有限浮点数（`allow_nan=False`），涵盖 `isoflop`（`tier: "T0"`、65 个运行、训练轨迹点、一致性预检、14 项健康信号、双口径 FLOPs 与三指标对齐）、`optimizers`（28 种优化器）、`parity`、`scaling`、`mup`、`systems`（16 套硬件配置）、`ablations`（14 组）、`conjectures`（42 项实验室）与 `vertical_tracks`。
- **`research_atlas.json`**：包含全部 244 个经过算力审计的预设（含 `tier` 分层）、8 个插件、12 个研究域、7 项原则、31 条工程规范、T2-50B/T3 清单摘要及 Arena 披露卡片。
- **`results/runs/*.json`**：可通过 `python3 -m lmhub export-run --check` 校验的不可变运行档案。
