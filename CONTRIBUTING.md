# Contributing to LM Hub

Welcome to LM Hub! Contributions of method plugins, architecture presets, verification labs, ablation suites, runtime/kernel improvements, T3 scaling cell runs, and documentation/Observatory enhancements are welcome.

## What a Pull Request Contains

| Contribution Type | Required Files & Artifacts | Required Local Checks |
|---|---|---|
| **Drop-in Method Plugin** | `lmhub/methods/<name>/{method.json,__init__.py}`, unit/parity tests | `pytest`, `lmhub plugins --audit`, `lmhub check-public` |
| **Built-in Preset / Axis Variant** | `lmhub/models/`, `configs/<family>/<name>.json`, tests | `pytest`, `lmhub audit --preset <name>`, `docs/scripts/generate.py --check` |
| **Ablation / Verification Lab** | `lmhub/experiments/{ablations,conjectures}.py`, tests | `pytest`, `lmhub conjectures --lab ...` / `lmhub ablate --suite ...` |
| **Audited Training Result / T3 Cell** | `evidence/audits/<run>.json`, `results/runs/<id>.json` (or `results/scaling/`), Arena card if applicable | `lmhub audit-run`, `lmhub export-run --check`, `lmhub check-public` |
| **Shared Protocol / Core Runtime** | Linked GitHub Issue explaining motivation + updated tests | Full `pytest`, `lmhub.checks.golden`, `lmhub export-run --check` |
| **Observatory / Docs** | `website/src/`, `docs/src/content/docs/{,zh-cn}/`, refreshed `docs/scripts/generate.py` outputs | `npm test && npm run typecheck && npm run build` (`website`), `npm run build` (`docs`) |

## Workflow

1. **Open an issue first** using `.github/ISSUE_TEMPLATE/` before proposing a new method, T3 cell claim, or shared-code change.
2. **Work on a clean branch** from your fork with focused commits and complete `.github/PULL_REQUEST_TEMPLATE.md` (including AI assistance tier `L0–L3`).
3. **Run local gates before opening a PR:**

```bash
pip install -e ".[dev]"
OMP_NUM_THREADS=1 python3 -m pytest -q
python3 -m lmhub plugins --audit
python3 -m lmhub check-public
python3 -m lmhub export-run --check
python3 docs/scripts/generate.py --check
cd website && npm ci && npm test && npm run typecheck && npm run build
cd ../docs && npm ci && npm run build
```

## Fairness & Immutability Rules

- Never relax admission tolerances (`1%` preflight, `1.5%` ablation preflight, `2%` cumulative) or swap baseline seeds to favor a candidate.
- Always report total, active, and geometric-mean effective parameters alongside KV/token and fixed recurrent state bytes, plus retrieval/induction metrics alongside validation BPB.
- Historical files in `results/runs/` and `evidence/` are append-only.
- Never commit local user-home paths, private hostnames, credentials, large checkpoints, or unredacted host artifacts.

By contributing, you agree your contributions are licensed under the [MIT License](LICENSE).
