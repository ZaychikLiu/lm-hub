# LM Hub Contributor & Agent Guide (`AGENTS.md`)

1. **Architecture scope**: LM Hub covers 5 modular axes (`mixer`, `pe`, `residual`, `norm`, `ffn`/`moe`) plus orthogonal depth/memory/precision controls across 129 canonical presets and 8 `method.json` manifest plugins (`lmhub/methods/`).
2. **Protocol immutability**: Never alter compute admission tolerances (`1%` IsoFLOP preflight, `1.5%` ablation preflight, `2%` cumulative) or baseline seeds to favor one architecture. Always run cost audits (`python3 -m lmhub audit`) and parity checks (`max_abs_diff < 1e-4` for linear/recurrent chunk vs recurrent modes).
3. **Sanitized exports**: `python3 -m lmhub export-site --out-dir website/src/data` generates portable `benchmark_data.json` and `research_atlas.json`. All exports must contain strictly finite floats and zero local paths, hostnames, usernames, or private references.
4. **Testing & Website checks**:
   - Host Python suite: `python3 -m pytest -q`
   - Plugin checks: `python3 -m lmhub plugins --audit`
   - Frontend checks: `cd website && npm run typecheck && npm run build`
5. **Documentation hygiene**: Keep `README.md` (English), `README.zh-CN.md` (Chinese), and `docs/` synchronized with verified outputs from `export-site`.
