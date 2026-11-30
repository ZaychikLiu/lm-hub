---
title: 签名研究 Gym
description: 面向 Agent 的 MCP/HTTP 隔离实验台、插件安全加载、SQLite 账本与 HMAC 验签。
---

## 工具接口

`lmhub/gym/` 向研究 Agent 提供 8 项标准 JSON Schema 工具（`list_methods`、`audit_candidate`、`calibrate_candidate`、`submit_candidate_run`、`get_budget`、`list_runs`、`compare_against_noise_floor`、`verify_evidence`），

- 支持纯 `architecture.json` 候选或通过 AST 安全扫描的隔离 `plugin/<name>/` 代码包（仅通过 `LMHUB_METHOD_PATHS` 注入子进程沙盒，永不导入控制器进程）；
- 在沙盒内执行有界多步训练、`dev_bpb` 评估及多项安全校验；
- 自动生成带 HMAC-SHA256 签名的 `lmhub-gym-evidence-v1` 凭据并结算 SQLite 账本。

```bash
python3 -m lmhub gym-demo
```

Gym 试验是有预算上限的本地验证。签名凭据用于验证已记录证据的完整性，不能据此认定 T3 已完成或取得了加速器实测性能。
