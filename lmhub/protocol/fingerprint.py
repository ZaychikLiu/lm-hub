"""Source fingerprints ignore comments, formatting and documentation strings."""
from __future__ import annotations
import ast
import hashlib
import json
from pathlib import Path


class _StripDocstrings(ast.NodeTransformer):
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


def ast_source_hash(paths: list[str | Path]) -> str:
    """Hash an order-independent source set without including host filenames."""
    trees = []
    for path in paths:
        tree = _StripDocstrings().visit(ast.parse(Path(path).read_text(encoding="utf-8")))
        trees.append(ast.dump(tree, annotate_fields=True, include_attributes=False))
    return hashlib.sha256(json.dumps(sorted(trees), separators=(",", ":")).encode()).hexdigest()


def project_fingerprint() -> dict[str, str]:
    package = Path(__file__).resolve().parents[1]
    return {name: ast_source_hash(list((package / name).rglob("*.py")))
            for name in ("models", "protocol")}
