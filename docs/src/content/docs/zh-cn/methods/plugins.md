---
title: 即插即用方法插件开发指南
description: 基于 method.json 清单与 9 项模块钩子零改动扩展 LM Hub。
---

通过 `lmhub/methods/<name>/` 插件契约，开发者无需修改共享核心 `lmhub/models/lm.py` 与 `config.py`，即可注入全新的序列混合器、FFN、整块 Block、训练阶段配置或整套模型架构。

## 清单结构（`method.json`）

```json
{
  "name": "my_method",
  "family": "others",
  "title": "My Custom Method",
  "description": "简短清晰的技术摘要。",
  "options": { "output_gate": "headwise" },
  "debug_options": { "d_model": 32, "n_layers": 4 },
  "config_fields": ["custom_flag"],
  "layer_multiple": 1,
  "paper": { "title": "Paper Title", "arxiv": "2505.06708" }
}
```

## 9 项标准模块钩子（`lmhub/models/plugins.py`）

LM Hub 通过模块级钩子加载插件（非基类继承）：

| 钩子名称 | 类型/签名 | 作用 |
|---|---|---|
| `config_overrides` | `dict[str, Any]` | 静态覆盖 `LMConfig` 默认字段 |
| `mixer` | `(config, layer_idx) -> nn.Module` | 替换单层序列混合器 |
| `ffn` | `(config, layer_idx) -> nn.Module` | 替换前馈或 MoE 子层 |
| `block` | `(config, layer_idx) -> nn.Module` | 替换完整 Transformer Block |
| `model` | `(config) -> nn.Module` | 构造自定义完整模型壳 |
| `init` | `(model, config) -> None` | 模型后置初始化与 `_lmhub_role` 参数标注 |
| `stages` | `(config) -> list[dict]` | 暴露多阶段训练调度信息给审计流水线 |
| `frozen` | `list[str]` 或函数 | 冻结或排除权重衰减的参数匹配模式 |
| `check` | `(model, config) -> None` | 自定义结构完整性自检 |

```bash
python3 -m lmhub plugins --audit
```
