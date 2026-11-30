---
title: 认领 T3 扩展研究单元
description: 认领 configs/scaling/t3.json 开放单元并提交经过审计结果的工作流。
---

1. 通过 Issue 模板（`.github/ISSUE_TEMPLATE/scaling_cell.yml`）声明拟执行的开放 `cell_id`。
2. 固定数据集校验摘要与机器存储配置 `site.local.json`。
3. 通过 `launch/train_ddp.sh` 或 `launch/train_fsdp2.sh` 以 `--mode formal` 完成训练。
4. 运行 `python3 -m lmhub audit-run <run_dir>` 与 `python3 -m lmhub check-public` 并提交 PR。
