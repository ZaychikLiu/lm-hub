---
title: 人类参与度与披露规范
description: L0–L3 人类参与度分级与 lmhub-arena-card-v1 JSON 规范。
---

每张 Arena 卡片遵循 `/docs/arena/card.template.json` 规范并在首页 `#arena` 面板支持弹窗详查，

## 人类参与度分级（L0–L3）

| 层级 | 含义 |
|---|---|
| `L0` | 纯人工设计与调参，无 LLM 检索 |
| `L1` | 人类主导结构思路，AI 辅助编码编辑 |
| `L2` | 人机协同迭代搜索，人类负责核心评审与筛选 |
| `L3` | 完全由 Agent 在隔离 Gym 沙盒内自主完成假设、实现与提交 |
