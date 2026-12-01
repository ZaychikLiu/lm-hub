---
title: Quick Start
description: Audit costs, check chunk/recurrent parity, run resumable training, inspect verification labs, and export the Observatory.
---

## 1. Cost Audits, Diff, Doctor & Parity

```bash
python3 -m lmhub list
python3 -m lmhub audit --preset kda
python3 -m lmhub diff dense_gqa mla
python3 -m lmhub doctor --preset dense_gqa
python3 -m lmhub calibrate --preset moe_aux_free --anchor dense_gqa --tol 0.01
python3 -m lmhub parity --preset stable_gdn2
python3 -m lmhub new-method my_method --family others --hook mixer --out-dir lmhub/methods --with-test
python3 -m lmhub plugins --audit
```

## 2. Deterministic Micro Benchmarks, Ablations & Labs

```bash
# 45 CPU-verifiable hypothesis labs
python3 -m lmhub conjectures --all --fast
python3 -m lmhub conjectures --lab polar_express_vs_ns_and_psgd_shampoo

# 20 single-axis & factorial controlled ablation suites
python3 -m lmhub ablate --suite residual_highways --fast

# Complete T0 / T0-v2 benchmark suite (110 IsoFLOP candidates)
python3 -m lmhub bench --fast --out results/bench.json
```

## 3. Resumable Training, Evaluation & Generation

```bash
OMP_NUM_THREADS=1 python3 -m lmhub train \
  --preset dense_gqa --backend cpu --width 32 --seq-len 32 --steps 60 \
  --output runs/example

python3 -m lmhub eval --checkpoint runs/example/checkpoints/step-60 --probes
python3 -m lmhub generate --checkpoint runs/example/checkpoints/step-60 --tokens 1,2,3 --max-new-tokens 16
```

For multi-GPU runs:

```bash
NPROC_PER_NODE=2 bash launch/train_ddp.sh --preset dense_gqa --output runs/ddp
NPROC_PER_NODE=2 bash launch/train_fsdp2.sh --preset dense_gqa --output runs/fsdp
bash launch/watchdog.sh --preset dense_gqa --output runs/restartable
```

## 4. Analytical Systems & Scaling Tools

```bash
python3 -m lmhub roofline --hw h100_sxm --arch mla --seq-len 32768
python3 -m lmhub parallelism --n-gpus 64 --params-total 671 --params-active 37 --ep 8
python3 -m lmhub mup-check --preset dense_gqa
python3 -m lmhub universal-fit --demo --schedule cosine --horizon-rule sqrt_t
python3 -m lmhub throughput --preset dense_gqa --batch-size 1 --seq-len 8 --steps 1 --no-backward
python3 -m lmhub check-speedups --preset dense_gqa --mode exact
python3 -m lmhub megatron-export --preset t3_moe_relu2 --tp 2 --ep 8
python3 -m lmhub dlm-demo --fast
python3 -m lmhub rl-demo --algorithm grpo
python3 -m lmhub gym-demo
```

## 5. Verify Hygiene & Export Observatory

```bash
python3 -m lmhub check-public
python3 -m lmhub export-run --check
python3 -m lmhub export-site --out-dir website/src/data
```
