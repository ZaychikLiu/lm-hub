---
title: 贡献结果与方法插件
description: 从 Issue 声明、隔离实现、运行审计到不可变结果 PR 提交的标准流程。
---

1. **先提交 Issue 声明**：从 `.github/ISSUE_TEMPLATE/` 选择对应表单（新方法 / 验证实验 / 认领 T3 扩展单元）。
2. **优先零改动插件接入**：在 `lmhub/methods/<name>/` 实现并运行 `python3 -m lmhub plugins --audit`。
3. **训练并执行事后审计**：
   ```bash
   python3 -m lmhub audit-run --run-dir runs/my_run --output evidence/audits/my_run.json
   ```
4. **导出不可变运行记录**：
   ```bash
   python3 -m lmhub export-run --run-dir runs/my_run --run-id t0_my_method --title "My Method" --method-id my_method --audit-path evidence/audits/my_run.json
   ```
5. **更新自动生成文档并运行全套门禁**：
   ```bash
   python3 docs/scripts/generate.py
   python3 -m lmhub check-public
   python3 -m lmhub export-run --check
   ```
6. 关联 Issue 号并填写 `.github/PULL_REQUEST_TEMPLATE.md` 检查清单后发起 PR。
