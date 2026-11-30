# LM Hub Documentation Site

Bilingual English and Simplified Chinese documentation built with [Astro Starlight](https://starlight.astro.build/) and deployed under `/lm-hub/docs/`.

## Commands

```bash
# Regenerate auto-synced tables, 129-preset zoo, 24 labs, 31 rules & SVG charts
python3 docs/scripts/generate.py
python3 docs/scripts/generate.py --check

# Build static Starlight documentation site (output: docs/dist/)
cd docs
npm ci
DOCS_BASE=/lm-hub/docs/ OBSERVATORY_URL=/lm-hub/ npm run build
```

- English sources live under `src/content/docs/`; Simplified Chinese counterparts live at identical paths under `src/content/docs/zh-cn/`.
- `docs/scripts/generate.py --check` enforces 1:1 EN ↔ `zh-cn/` route parity and zero drift across generated docs, SVG charts, and `README*.md` summary tables.
