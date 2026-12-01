---
title: 安装与环境配置
description: 在 CPU 开发机、GPU DDP/FSDP2、TPU XLA 及 Web 观测台环境中安装 LM Hub。
---

LM Hub 0.7.0 支持 **Python 3.10–3.13** 与 **PyTorch >= 2.2**，前端观测台与文档站点构建需要 **Node.js 22.13+**。

## 基础 CPU 安装

```bash
git clone https://github.com/ZaychikLiu/lm-hub.git
cd lm-hub
pip install -e ".[dev]"
```

安装完成后运行自检：

```bash
python3 -m pytest -q
python3 -m lmhub list
python3 -m lmhub plugins --audit
```

## 可选依赖分组

| 分组 | 用途 |
|---|---|
| `.[cpu]` | 基础 CPU 验证与确定性微基准套件 |
| `.[gpu]` | PyTorch CUDA 运行时与 Triton 兼容扩展 |
| `.[distributed]` | `accelerate` 与 FSDP2 多节点启动支持 |
| `.[tpu]` | `torch-xla` SPMD 控制器（Linux / Cloud TPU） |
| `.[data]` | `pyarrow` 与 `datasets` 语料分片读写支持 |
| `.[tracking]` | 可选 Weights & Biases 实验记录集成 |
| `.[dev]` | 本地验证套件（`pytest`、`pytest-xdist`） |

## 站点路径配置（`site.local.json`）

复制 `site.example.json` 为 `site.local.json`（已被 `.gitignore` 忽略）即可覆盖存储与缓存目录，优先级为：**CLI 参数 > `--site-config` > `LMHUB_*` 环境变量 > 默认值**。

## 前端与文档站构建

```bash
cd website && npm ci && npm test && npm run typecheck && npm run build
cd ../docs && npm ci && npm run build
```
