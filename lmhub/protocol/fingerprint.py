"""Source fingerprints ignore comments, formatting and documentation strings."""
from __future__ import annotations
import ast
import hashlib
import json
from functools import lru_cache
from pathlib import Path


class _StripDocstrings(ast.NodeTransformer):
    def visit(self, node):
        node = super().visit(node)
        if getattr(node, "type_params", None) == []:
            node._fields = tuple(field for field in node._fields if field != "type_params")
        return node

    def _strip(self, node):
        self.generic_visit(node)
        if node.body and isinstance(node.body[0], ast.Expr):
            value = node.body[0].value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                node.body.pop(0)
        return node

    visit_Module = _strip
    visit_ClassDef = _strip
    visit_FunctionDef = _strip
    visit_AsyncFunctionDef = _strip


@lru_cache(maxsize=512)
def _source_metadata(filename: str, mtime_ns: int, size: int) -> tuple[str, frozenset[str]]:
    """Share one parse between portable source hashing and dependency discovery."""
    tree = ast.parse(Path(filename).read_text(encoding="utf-8"))
    imports = frozenset(
        alias.asname or (alias.name.split('.')[0] if isinstance(node, ast.Import) else alias.name)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names
    )
    normalized = ast.dump(_StripDocstrings().visit(tree), annotate_fields=True, include_attributes=False)
    return normalized, imports


def _file_metadata(path: str | Path) -> tuple[str, frozenset[str]]:
    path = Path(path)
    stat = path.stat()
    return _source_metadata(str(path), stat.st_mtime_ns, stat.st_size)


def ast_source_hash(paths: list[str | Path]) -> str:
    """Hash an order-independent source set without including host filenames."""
    trees = []
    for path in paths:
        trees.append(_file_metadata(path)[0])
    return hashlib.sha256(json.dumps(sorted(trees), separators=(",", ":")).encode()).hexdigest()


def project_fingerprint() -> dict[str, str]:
    package = Path(__file__).resolve().parents[1]
    return {name: ast_source_hash(list((package / name).rglob("*.py")))
            for name in ("models", "protocol")}


def method_source_fingerprint(config) -> str:
    """Hash executed method sources and their imported local module closure.

    A fake forward/backward selects the implementation without allocating model
    weights. The previous thread trace and RNG state are restored on failure.
    Filenames are never included in the portable digest.
    """
    import inspect
    import sys
    import types
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from lmhub.models.registry import build_model
    # Resolve lazy model imports before tracing so cold and warm calls agree.
    from lmhub.models import lm as _model_module
    from lmhub.models.plugins import discover_plugins

    package = Path(__file__).resolve().parents[1]
    plugin = discover_plugins().get(config.name)
    roots = [package]
    if plugin:
        roots.append(Path(plugin["path"]).resolve())
    paths, modules = set(), set()
    prefixes = tuple(str(root) + "/" for root in roots)

    def local(path):
        return any(path.is_relative_to(root) for root in roots)

    def trace(frame, event, arg):
        if event == "call":
            filename = frame.f_code.co_filename
            if filename.endswith(".py") and filename.startswith(prefixes):
                paths.add(Path(filename))
                modules.add(frame.f_globals.get("__name__", ""))
        # Only call events matter; suppress per-line tracing in tensor libraries.
        return None

    previous = sys.gettrace()
    try:
        sys.settrace(trace)
        with torch.random.fork_rng(devices=[]), FakeTensorMode(allow_non_fake_inputs=True):
            model = build_model(config)
            ids = torch.zeros((1, min(config.seq_len, 2)), dtype=torch.long)
            model(ids, targets=ids, collect_telemetry=False)["loss"].backward()
    finally:
        sys.settrace(previous)
    pending = list(modules)
    visited = set()
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        visited.add(name)
        module = sys.modules.get(name)
        if module is None:
            continue
        filename = getattr(module, "__file__", None)
        if not filename or not local(Path(filename).resolve()):
            continue
        path = Path(filename).resolve()
        if path.suffix == ".py":
            paths.add(path)
        # Import machinery attaches loaded children to package namespaces. Those
        # implicit attributes are not source dependencies of the parent package.
        imports = _file_metadata(path)[1]
        for binding, value in vars(module).items():
            if isinstance(value, types.ModuleType) and binding not in imports:
                continue
            dependency = (value.__name__ if isinstance(value, types.ModuleType)
                          else getattr(value, "__module__", None) if inspect.isclass(value) or inspect.isfunction(value)
                          else None)
            if dependency and dependency not in visited:
                pending.append(dependency)
    manifests = []
    if plugin:
        root = Path(plugin["path"])
        paths.update(root.rglob("*.py"))
        manifests.append(json.loads((root / "method.json").read_text(encoding="utf-8")))
    payload = {"sources": ast_source_hash(sorted(paths)), "manifests": manifests}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
