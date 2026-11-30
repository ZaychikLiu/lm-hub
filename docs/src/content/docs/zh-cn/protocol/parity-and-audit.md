---
title: 一致性检验、源码指纹与审计
description: FP32 分块/递归等价性、执行轨迹指纹、事后累计审计与公开仓库防泄露门禁。
---

## 训推数值一致性（`lmhub/optim/parity.py`）

- **`chunk_vs_recurrent`**：线性注意力与快权重模型在相同输入下 FP32 分块并行与单步递归的最大绝对误差须满足 **`< 1e-4`**。
- **`batch_invariance`**：验证批内样本独立性与顺序无关稳定性。
- **低精度模拟**：量化评估 `bf16` / `mxfp8` / `fp4` 舍入误差与状态累积漂移。

```bash
python3 -m lmhub parity --preset stable_gdn2
```

## 单方法源码指纹（`lmhub/protocol/fingerprint.py`）

除全局配置指纹 `LMConfig.fingerprint` 外，`method_source_fingerprint(config)` 通过 `sys.settrace` 追踪特定模型在算力审计中实际访问与依赖的模块文件（包含 `lmhub/methods/<name>/` 插件代码），实现单方法粒度的证据防篡改绑定。

## 运行审计与仓库防泄露

- `python3 -m lmhub audit-run --run-dir <dir>`：校验步数单调递增、总 Token 数、实际累计 FLOPs（相对误差 `<= 2%`）与指纹一致性。
- `python3 -m lmhub export-run --check`：校验 `results/` 与 `evidence/` 中全部已提交账本。
- `python3 -m lmhub check-public`：扫描全仓路径、私密主机名、密钥与受限内部词汇。
