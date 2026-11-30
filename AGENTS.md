# LM Hub Contributor & Agent Guide (`AGENTS.md`)

1. **Architecture scope**: LM Hub covers 5 modular axes (`mixer`, `pe`, `residual`, `norm`, `ffn`/`moe`) plus orthogonal depth/memory/precision controls across 129 canonical presets, 8 `method.json` manifest plugins (`lmhub/methods/`), and 16 open `T3` `10^20`-FLOPs scaling cells (`configs/scaling/t3.json`).
2. **Protocol immutability & protected files**: Never alter compute admission tolerances (`1%` IsoFLOP preflight, `1.5%` ablation preflight, `2%` cumulative) or baseline seeds to favor one candidate. Avoid unapproved edits to shared contracts (`lmhub/protocol/`, `lmhub/train.py`, `lmhub/runtime/`, `configs/scaling/t3.json`, committed `results/`, or `evidence/`). Always run `python3 -m lmhub audit`, `python3 -m lmhub export-run --check`, and FP32 parity checks (`max_abs_diff < 1e-4`).
3. **Zero-edit plugin preference**: Implement new research methods cleanly as isolated plugins under `lmhub/methods/<name>/` rather than expanding `LMConfig` or core `ModularLM`, and validate via `python3 -m lmhub plugins --audit`.
4. **Tier & scope honesty**: Clearly separate deterministic **T0 Micro-CPU** diagnostics (`steps=60`, `d=32`, synthetic bytes) from `lmhub train` shard pretraining, analytical systems models (`lmhub/systems/`), and planned **T3** scaling cells. Never misrepresent synthetic/analytical outputs as large-scale cluster measurements.
5. **Sanitized exports & public hygiene**: `python3 -m lmhub export-site --out-dir website/src/data` generates strictly finite JSON validated by Zod (`website/src/lib/schemas.ts`). Always run `python3 -m lmhub check-public` before committing; never leak local user-home paths, hostnames, usernames, credentials, or private workspace notes.
6. **Scratch directory rule**: Store temporary scripts or experiments strictly inside `.agent-work/` (gitignored), never in `configs/`, `results/`, or `evidence/`.
7. **Verification gates**:
   - Host Python suite: `python3 -m pytest -q`
   - Ledger & hygiene: `python3 -m lmhub plugins --audit && python3 -m lmhub export-run --check && python3 -m lmhub check-public`
   - Docs sync: `python3 docs/scripts/generate.py --check`
   - Frontend & Docs build: `cd website && npm test && npm run typecheck && npm run build && cd ../docs && npm run build`
