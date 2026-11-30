# Drop-In Method Plugins (`lmhub/methods/`)

Plugins let researchers add a new sequence mixer, FFN, residual block, multi-stage training schedule, or full model wrapper without modifying shared `lmhub/models/lm.py` or `lmhub/models/config.py`.

## Contract

Each plugin directory contains:
1. `method.json`: manifest declaring `name`, `family`, `title`, `options`, `debug_options`, `config_fields`, `layer_multiple`, and `paper`.
2. `__init__.py`: module exposing zero-argument or config-accepting factory hooks from `HOOKS`:
   `mixer`, `ffn`, `block`, `model`, `init`, `stages`, `check`, `config_overrides`, and `frozen`.

## Local Validation

```bash
python3 -m lmhub plugins --audit
```

External plugin directories can be added without modifying this repository via `LMHUB_METHOD_PATHS=/path/to/plugins`. See [Plugins Guide](../../docs/src/content/docs/methods/plugins.md) for the complete schema and runnable template.
