"""Manifest-only discovery and lazy, zero-edit method extensions.

Hooks use the LM Hub block interfaces: mixer returns (output, loss, extras),
FFN returns (output, loss), and model subclasses ModularLM. Plugin options are
available as config.option(name); ordinary LMConfig fields remain accessible.
External roots are explicitly trusted code, imported only on load/build.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from fnmatch import fnmatchcase
import importlib.util
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from typing import Any

from .config import LMConfig

ROOT = Path(__file__).resolve().parents[1] / "methods"
FAMILIES = ("baseline", "linear", "sparse", "kv_friendly", "hybrid", "residual", "moe", "looped", "memory", "others")
HOOKS = ("mixer", "ffn", "block", "model", "init", "stages", "check", "config_overrides", "frozen")
NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")
_DISCOVERY_CACHE: dict[tuple[tuple[str, float], ...], dict[str, dict]] = {}


def clear_plugin_cache() -> None:
    """Invalidate cached plugin manifest discovery and loaded plugin modules."""
    _DISCOVERY_CACHE.clear()
    _load_plugin.cache_clear()


def _dir_signature(roots: list[Path]) -> tuple[tuple[str, float], ...]:
    entries: list[tuple[str, float]] = []
    for root in roots:
        if not root.is_dir():
            entries.append((str(root), -1.0))
            continue
        try:
            entries.append((str(root), root.stat().st_mtime))
            for manifest in sorted(root.glob("*/method.json")):
                entries.append((str(manifest), manifest.stat().st_mtime))
        except OSError:
            entries.append((str(root), -2.0))
    return tuple(entries)


def _value(value):
    return (isinstance(value, (str, bool, int)) or
            isinstance(value, float) and math.isfinite(value) or
            isinstance(value, list) and all(_value(v) for v in value))


def discover_plugins(extra_paths=None) -> dict[str, dict]:
    """Read declarations without importing packages; reject ambiguous names."""
    roots = [ROOT, *(Path(p).expanduser() for p in os.environ.get("LMHUB_METHOD_PATHS", "").split(os.pathsep) if p)]
    if extra_paths is not None:
        roots.extend([Path(extra_paths)] if isinstance(extra_paths, (str, os.PathLike)) else map(Path, extra_paths))
    unique_roots = list(dict.fromkeys(p.resolve() for p in roots))
    sig = _dir_signature(unique_roots)
    cached = _DISCOVERY_CACHE.get(sig)
    if cached is not None:
        return {k: dict(v, options=dict(v["options"])) for k, v in cached.items()}
    found = {}
    for root in unique_roots:
        for path in sorted(root.glob("*/method.json")):
            spec = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(spec, dict):
                raise ValueError("Plugin declaration must be a JSON object")
            name, options = spec.get("name"), spec.get("options", {})
            if not isinstance(name, str) or not NAME.fullmatch(name) or name != path.parent.name:
                raise ValueError("Plugin name must match its lowercase package directory")
            if name in found:
                raise ValueError(f"Duplicate plugin name: {name}")
            if spec.get("family") not in FAMILIES:
                raise ValueError(f"Plugin {name}: invalid family")
            if not isinstance(options, dict) or not all(NAME.fullmatch(k) and _value(v) for k, v in options.items()):
                raise ValueError(f"Plugin {name}: invalid options")
            aliases = spec.get("config_fields", {})
            if not isinstance(aliases, dict) or not set(aliases) <= set(options) or not all(v in LMConfig.__dataclass_fields__ for v in aliases.values()):
                raise ValueError(f"Plugin {name}: invalid config_fields aliases")
            debug = spec.get("debug_options", {})
            if not isinstance(debug, dict) or not set(debug) <= set(options) or not all(_value(v) for v in debug.values()):
                raise ValueError(f"Plugin {name}: invalid debug_options")
            multiple = spec.get("layer_multiple", 1)
            if type(multiple) is not int or multiple < 1:
                raise ValueError(f"Plugin {name}: layer_multiple must be positive")
            if not (path.parent / "__init__.py").is_file():
                raise ValueError(f"Plugin {name}: missing __init__.py")
            found[name] = dict(spec, options=options, path=str(path.parent))
    if len(_DISCOVERY_CACHE) > 32:
        _DISCOVERY_CACHE.clear()
    _DISCOVERY_CACHE[sig] = {k: dict(v, options=dict(v["options"])) for k, v in found.items()}
    return found


def load_plugin(name: str) -> SimpleNamespace:
    """Import and cache hooks from one explicitly selected plugin."""
    specs = discover_plugins()
    if name not in specs:
        raise KeyError(f"Unknown plugin {name!r}")
    spec = specs[name]
    return _load_plugin(name, spec["path"])


@lru_cache(maxsize=None)
def _load_plugin(name: str, plugin_dir: str) -> SimpleNamespace:
    spec = json.loads((Path(plugin_dir) / "method.json").read_text(encoding="utf-8"))
    spec.setdefault("options", {})
    spec["path"] = plugin_dir
    path = Path(plugin_dir)
    module_name = f"lmhub.methods.{name}" if path.parent == ROOT else f"lmhub_plugin_{name}_{hashlib.sha256(plugin_dir.encode()).hexdigest()[:12]}"
    if path.parent == ROOT:
        module = importlib.import_module(module_name)
    else:
        loader = importlib.util.spec_from_file_location(module_name, path / "__init__.py", submodule_search_locations=[str(path)])
        module = importlib.util.module_from_spec(loader)
        sys.modules[module_name] = module
        try:
            loader.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(module_name, None)
            raise
    hooks = SimpleNamespace(spec=spec, **{key: getattr(module, key, None) for key in HOOKS})
    for key in ("mixer", "ffn", "block", "init", "stages", "check"):
        if getattr(hooks, key) is not None and not callable(getattr(hooks, key)):
            raise ValueError(f"Plugin {name}: {key} must be callable")
    if hooks.config_overrides is not None and not isinstance(hooks.config_overrides, dict) and not callable(hooks.config_overrides):
        raise ValueError(f"Plugin {name}: invalid config_overrides")
    if not any(getattr(hooks, k) is not None for k in ("mixer", "ffn", "block", "model", "config_overrides")):
        raise ValueError(f"Plugin {name}: no implementation hooks")
    if hooks.model is not None:
        from .lm import ModularLM
        if not isinstance(hooks.model, type) or not issubclass(hooks.model, ModularLM):
            raise ValueError(f"Plugin {name}: model must subclass ModularLM")
    if hooks.frozen is not None and (not isinstance(hooks.frozen, (tuple, list)) or not all(isinstance(k, str) for k in hooks.frozen)):
        raise ValueError(f"Plugin {name}: frozen must list parameter names")
    return hooks


def _tupleize_option(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return tuple(_tupleize_option(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _tupleize_option(v)) for k, v in value.items()))
    return value


def _normalize_plugin_options(raw: Any) -> tuple:
    if raw is None:
        return ()
    if isinstance(raw, dict):
        return tuple(sorted((str(k), _tupleize_option(v)) for k, v in raw.items()))
    if isinstance(raw, (list, tuple)):
        items = []
        for entry in raw:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise ValueError(f"Invalid plugin_options entry: {entry!r}")
            items.append((entry[0], _tupleize_option(entry[1])))
        return tuple(items)
    raise ValueError(f"plugin_options must be a sequence of pairs or a mapping, got {type(raw).__name__}")


@dataclass(frozen=True)
class PluginConfig(LMConfig):
    """Retain non-core options in the config fingerprint, never in global state."""
    plugin_options: tuple = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PluginConfig":
        d = dict(data)
        if "layer_mixers" in d and isinstance(d["layer_mixers"], list):
            d["layer_mixers"] = tuple(d["layer_mixers"])
        if "ngram_orders" in d and isinstance(d["ngram_orders"], list):
            d["ngram_orders"] = tuple(d["ngram_orders"])
        if "plugin_options" in d:
            d["plugin_options"] = _normalize_plugin_options(d["plugin_options"])
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        unknown = set(d.keys()) - valid
        if unknown:
            raise ValueError(f"Unknown PluginConfig fields: {sorted(unknown)}")
        return cls(**d)


class _HookConfig:
    def __init__(self, config, options):
        self._config, self._options = config, options

    def __getattr__(self, key):
        if key.startswith("_"):
            raise AttributeError(key)
        options = object.__getattribute__(self, "_options")
        if key in options:
            return options[key]
        return getattr(object.__getattribute__(self, "_config"), key)

    def option(self, key):
        return self._options[key]


def _configure(config, name, options):
    hooks = load_plugin(name)
    values = dict(hooks.spec["options"])
    aliases = hooks.spec.get("config_fields", {})
    if config.name == name:
        values.update({key: getattr(config, field) for key, field in aliases.items()})
    values.update(dict(getattr(config, "plugin_options", ())))
    values.update({key: options[field] for key, field in aliases.items() if field in options})
    fields = LMConfig.__dataclass_fields__
    unknown = set(options) - set(values) - set(fields)
    if unknown:
        raise ValueError(f"Plugin {name}: unknown options {sorted(unknown)}")
    values.update({k: v for k, v in options.items() if k in values})
    view = _HookConfig(config, values)
    updates = hooks.config_overrides(view) if callable(hooks.config_overrides) else dict(hooks.config_overrides or {})
    updates.update({k: v for k, v in options.items() if k in fields})
    updates.update(name=name, family=hooks.spec["family"])
    config = config.with_updates(**updates)
    # Store only non-default options: built-in default configurations remain plain LMConfig.
    custom = tuple(sorted((k, _tupleize_option(v)) for k, v in values.items() if k not in aliases and v != hooks.spec["options"].get(k)))
    if custom:
        data = config.to_dict()
        data.pop("plugin_options", None)
        data["layer_mixers"] = tuple(data["layer_mixers"])
        data["ngram_orders"] = tuple(data["ngram_orders"])
        config = PluginConfig(**data, plugin_options=custom)
    elif isinstance(config, PluginConfig):
        data = config.to_dict()
        data.pop("plugin_options", None)
        data["layer_mixers"] = tuple(data["layer_mixers"])
        data["ngram_orders"] = tuple(data["ngram_orders"])
        config = LMConfig(**data)
    config.validate()
    if config.n_layers % hooks.spec.get("layer_multiple", 1):
        raise ValueError(f"Plugin {name}: incompatible layer count")
    view = _HookConfig(config, values)
    if hooks.check:
        hooks.check(view)
    return config, view, hooks


def _install(model, view, hooks):
    for i, block in enumerate(model.blocks):
        if hooks.mixer:
            block.mixer = hooks.mixer(view, i)
        if hooks.ffn:
            block.ffn = hooks.ffn(view, i)
        if hooks.block:
            model.blocks[i] = hooks.block(block, view, i)
            block = model.blocks[i]
        if hooks.mixer or hooks.block:
            sig_params = inspect.signature(block.mixer.forward).parameters
            block.mixer_keywords = frozenset(sig_params)
            block.mixer_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
    if hooks.init:
        hooks.init(model)
    for name, parameter in model.named_parameters():
        if any(fnmatchcase(name, prefix) or name.startswith(prefix + ".") for prefix in hooks.frozen or ()):
            parameter.requires_grad_(False)
    model.plugin_stages = hooks.stages(view) if callable(hooks.stages) else None
    return model


def apply_plugin(model_or_config, name: str, **options):
    """Configure an LMConfig, or install hooks on a structurally compatible model.

    Applying structural config changes to an already built model is rejected;
    use build_plugin_model so its parameters agree with its configuration.
    """
    if isinstance(model_or_config, LMConfig):
        return _configure(model_or_config, name, options)[0]
    from .lm import ModularLM
    if not isinstance(model_or_config, ModularLM):
        raise TypeError("Expected LMConfig or ModularLM")
    config, view, hooks = _configure(model_or_config.config, name, options)
    before, after = model_or_config.config.to_dict(), config.to_dict()
    identity = {"name", "family", "description", "plugin_options"}
    if any(before.get(k) != v for k, v in after.items() if k not in identity):
        raise ValueError("Structural plugin changes require build_plugin_model")
    if hooks.model and not isinstance(model_or_config, hooks.model):
        raise ValueError("Plugin model subclass requires build_plugin_model")
    model_or_config.config = config
    return _install(model_or_config, view, hooks)


def build_plugin_model(name: str, config: LMConfig | None = None, **overrides):
    """Build a method without requiring registration in shared core files."""
    from .lm import ModularLM
    if config is None:
        from .registry import PRESETS
        config = PRESETS.get(name, LMConfig())
    config, view, hooks = _configure(config, name, overrides)
    model = (hooks.model or ModularLM)(view if hooks.model else config)
    model.config = config
    return _install(model, view, hooks)


def validate_plugin_contract(name: str) -> dict:
    """Exercise shell shape, optimizer partition, fake backward and causal prefixes.

    This checks the local micro shell, not numerical equivalence to a published
    checkpoint or the correctness of a custom training-stage scheduler.
    """
    import torch
    from torch import nn
    from torch._subclasses.fake_tensor import FakeTensorMode
    shape = dict(vocab_size=32, seq_len=8, d_model=32, n_heads=2,
                 n_kv_heads=2, head_dim=16, d_ff=64, n_layers=4)
    with torch.random.fork_rng():
        torch.manual_seed(7)
        model = build_plugin_model(name, **shape).eval()
        if not isinstance(model.token_embedding, nn.Embedding) or not isinstance(model.lm_head, nn.Linear) or len(model.blocks) != 4:
            raise ValueError(f"Plugin {name}: invalid LM shell")
        if any(not isinstance(getattr(b, k, None), nn.Module) for b in model.blocks for k in ("mixer", "ffn", "norm1", "norm2")):
            raise ValueError(f"Plugin {name}: invalid block shell")
        model.parameter_groups_by_role()
        ids = torch.randint(0, 32, (2, 8))
        changed = ids.clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % 32
        with torch.no_grad():
            logits = model(ids)["logits"]
            future = model(changed)["logits"]
        if logits.shape != (2, 8, 32) or not torch.isfinite(logits).all():
            raise ValueError(f"Plugin {name}: invalid logits")
        error = (logits[:, :4] - future[:, :4]).abs().max().item()
        model(ids, targets=ids)["loss"].backward()
        missing = [key for key, p in model.named_parameters() if p.requires_grad and p.grad is None]
        if missing:
            raise ValueError(f"Plugin {name}: unused trainable shell parameters {missing}")
        if error > 1e-5:
            raise ValueError(f"Plugin {name}: noncausal prefix, max error {error}")
        with FakeTensorMode():
            fake = build_plugin_model(name, **shape)
            tokens = torch.zeros((2, 8), dtype=torch.long)
            fake(tokens, targets=tokens)["loss"].backward()
    return {"name": name, "shell": True, "gradients": True, "fake_tensor": True, "causal": True, "causal_max_abs_diff": error}
