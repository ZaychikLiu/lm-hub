---
title: 证据链与审计账本
description: 算力证明（evidence/costs）、运行审计（evidence/audits）与 HMAC 签名回执。
---

LM Hub 在 `evidence/` 与 `results/` 中持久保存可机检的审计档案：

- **`evidence/costs/`**：锚点架构与候选架构的 `FakeTensorMode` 算力证明（要求 `unknown_ops` 为空）。
- **`evidence/audits/`**：`python3 -m lmhub audit-run` 输出的 `lmhub-run-audit-v1` 报告，核对步数单调递增、总 Token 数、累计摊销 FLOPs 误差（`<= 2%`）及指纹匹配情况。
- **`results/arena/`**：符合 `lmhub-arena-card-v1` 规范的人机协同研究披露卡片。

随时运行以下门禁校验全部已提交账本与公开卫生规范：

```bash
python3 -m lmhub export-run --check
python3 -m lmhub check-public
```
