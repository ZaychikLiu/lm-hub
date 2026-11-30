---
title: 分布式训练与后端配置
description: 使用 site.local.json 配置目录，并在 CPU、DDP、FSDP2 与 TPU/XLA 上运行及自动重启。
---

## 站点路径配置（`site.example.json`）

复制 `site.example.json` 为 `site.local.json`（已被 `.gitignore` 忽略），即可自定义存储根目录、Hugging Face 缓存、Triton/Inductor 编译缓存与日志目录（优先级：`CLI > --site-config > LMHUB_* 环境变量 > 默认值`）。

## 后端矩阵（`lmhub train --backend`）

| 后端 | 启动入口 | 检查点与恢复机制 |
|---|---|---|
| `cpu` | `python3 -m lmhub train` | 确定性单线程 CPU，原子 `.pt` 与 JSONL 日志 |
| `ddp` | `launch/train_ddp.sh`（`torchrun`） | 支持 CPU/CUDA、中间微步 `no_sync()`、`all_reduce` 验证、每卡 RNG/数据游标保存 |
| `fsdp2` | `launch/train_fsdp2.sh` | 基于 CUDA FSDP2（`apply_fsdp2`），持久化完整便携状态 |
| `tpu_xla` | `lmhub/backends/tpu_xla.py` | SPMD 控制器与可选 `torch-xla` 张量切分 |

## 看门狗与断点续训

`launch/watchdog.sh` 在遭遇瞬态中断时自动使用 `--resume auto` 重启，并在触及平滑墙钟预算退出（exit code `3`，已保存完整检查点）时干净终止。
