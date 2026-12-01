## Summary

Closes #

## Change Scope

- [ ] Drop-in method plugin (`lmhub/methods/<name>/`)
- [ ] Built-in preset / architecture module (`lmhub/models/`)
- [ ] Ablation suite / Verification lab (`lmhub/experiments/`)
- [ ] Audited result / evidence ledger (`results/`, `evidence/`)
- [ ] Systems / Scaling (`lmhub/systems/`, `lmhub/scaling/`, `configs/scaling/`)
- [ ] Shared protocol / core training contract (`lmhub/protocol/`, `lmhub/train.py`, `lmhub/runtime/`)
- [ ] Observatory UI / Docs (`website/`, `docs/`, `README*.md`)

## Protocol & Verification Checklist

- [ ] `python3 -m pytest -q -m "not slow"` (or full `python3 -m pytest -q`) passes locally
- [ ] `python3 -m lmhub plugins --audit` passes with zero unknown operations
- [ ] `python3 -m lmhub check-public` reports zero leaked paths, hostnames, secrets, or private terms
- [ ] `python3 -m lmhub export-run --check` passes for all ledgered runs
- [ ] `python3 docs/scripts/generate.py --check` reports all generated docs and charts up to date
- [ ] `cd website && npm test && npm run typecheck && npm run build` passes
- [ ] No protocol tolerances (`1%` preflight, `1.5%` ablation, `2%` cumulative) or baseline seeds were modified without explicit justification

## AI Assistance & Autonomy Disclosure

- Involvement tier (`L0` no intervention / `L1` task specification / `L2` guided iteration / `L3` direct implementation):
- Tools / models used (if any) and verification summary:
