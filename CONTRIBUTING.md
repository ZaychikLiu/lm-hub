# Contributing to LM Hub

Welcome to LM Hub! Contributions of new architecture presets, method plugins, ablation suites, systems models, verification labs, and observatory improvements are welcome.

## How to contribute

1. **Open an issue first** to propose a new architecture preset, shared-protocol adjustment, or systems benchmark.
2. **Work on a branch from your fork** and keep each pull request focused on a single feature or bug fix.
3. **For new methods or plugins**, add:
   - The implementation under `lmhub/methods/<name>/` (or `lmhub/models/mixers/`)
   - A calibrated config under `configs/<family>/<name>.json`
   - Unit and parity tests under `tests/` (including FP32 train/infer parity `< 1e-4` for linear/recurrent kernels)
   - Registry metadata (`domain_code`, `arxiv_id`, `key_mechanism`, `design_caveat`)
4. **Run local checks before opening a PR:**

```bash
pip install -e ".[dev]"
python3 -m pytest -q
cd website && npm run typecheck && npm run build
```

## Fairness rules

- Never alter the dataset, token budget, optimizer roles, learning-rate schedule, seed, or evaluation points for a single candidate method.
- Admit IsoFLOP comparisons only when preflight FLOPs match within 1% and cumulative FLOPs within 2%.
- Always report total, active, and geometric-mean effective parameters alongside KV/token and fixed recurrent state bytes.
- Never commit local user paths, machine hostnames, tokens, checkpoints, or private notes.

## License

By contributing, you agree that your contributions will be licensed under the [MIT License](LICENSE).
