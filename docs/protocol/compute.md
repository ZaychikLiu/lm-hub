# Compute Calibration & Cost Audits

Accurate FLOPs comparisons fail when closed-form formulas overlook custom mixer projections, short convolutions, normalization layers, sparse indexing, or looped execution blocks.

## Operator-Level Dispatch Auditing

`lmhub/protocol/compute.py` traces each candidate model using PyTorch `__torch_dispatch__` hooks across forward and backward passes:

- Counts every linear matmul, batched attention/recurrent contraction, convolution, and norm operation directly from tensor shapes.
- Refuses silent approximations: if any uncatalogued operator executes (`unknown_ops` non-empty), the preset audit raises `ValueError` rather than undercounting FLOPs.
- Captures looped recurrence naturally — tied parameters count once in `params_total`, while every recurrent iteration contributes to `flops_per_token`.

## Calibration Loop

`lmhub/protocol/calibrate.py` searches adjacent model widths/FFN dimensions relative to the frozen `dense_gqa` baseline:

1. Compute target baseline FLOPs/token (`C_base`).
2. Step candidate `d_model` (or `d_ff` / `n_kv_heads` when constrained) and measure audited `C_cand`.
3. Enforce `|C_cand - C_base| / C_base <= 0.01` preflight before IsoFLOP admission (`<= 0.015` for controlled ablation arms) and `<= 0.02` cumulative.
4. Record `rel_flops_err`, `cumulative_flops_err`, `adjusted_field`, and `calibrated_width` inside the run receipt and Observatory export.
