"""Deterministic candidate snapshots and authenticated research evidence.

AST screening catches common accidental filesystem/network use. It is not a
security boundary for adversarial Python; execute candidates in a sandbox.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
import hashlib
import hmac
import io
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys
import tarfile


_IMPORTS = frozenset({"__future__", "math", "cmath", "typing", "collections",
                      "dataclasses", "functools", "itertools", "operator",
                      "enum", "abc", "torch", "numpy", "lmhub"})
_DANGEROUS = frozenset({"open", "exec", "eval", "compile", "__import__",
                        "getattr", "setattr", "delattr", "globals", "locals",
                        "vars", "breakpoint", "input", "help"})
_ATTRIBUTES = frozenset({"load", "save", "loadtxt", "savetxt", "fromfile",
                        "tofile", "memmap", "load_library", "load_inline",
                        "system", "popen", "spawn", "fork", "connect",
                        "urlopen", "download", "hub", "distributed",
                        "multiprocessing", "utils", "ctypes", "ctypeslib"})


def _canonical(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _name(name: str) -> str:
    if not isinstance(name, str) or not name or "\\" in name or "\x00" in name:
        raise ValueError("invalid candidate filename")
    path = PurePosixPath(name)
    if path.is_absolute() or any(p in {"", ".", ".."} for p in name.split("/")):
        raise ValueError("candidate paths must be normalized and relative")
    if ":" in name or path.suffix not in {".py", ".json", ".md", ".txt", ".toml"}:
        raise ValueError("candidate file type is not permitted")
    if path.parts[0].split(".")[0] in _IMPORTS | sys.stdlib_module_names | {"sitecustomize", "usercustomize"}:
        raise ValueError("candidate shadows a runtime module")
    return name


def _scan(source: str, local_modules: set[str], whitelist: frozenset[str]) -> None:
    try:
        tree = ast.parse(source, filename="<candidate>")
    except (SyntaxError, ValueError) as exc:
        raise ValueError("candidate Python syntax is invalid") from None
    allowed = _IMPORTS | local_modules | whitelist
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] not in allowed or
                   any(p in _ATTRIBUTES or p.startswith("__") for p in alias.name.split(".")[1:])
                   for alias in node.names):
                raise ValueError("candidate imports a forbidden module")
        elif isinstance(node, ast.ImportFrom):
            if node.module and (node.module.split(".")[0] not in allowed or
                                any(p in _ATTRIBUTES for p in node.module.split("."))):
                raise ValueError("candidate imports a forbidden module")
            if any(a.name == "*" or a.name in _ATTRIBUTES or a.name in _DANGEROUS or
                   a.name.startswith("__") for a in node.names):
                raise ValueError("candidate imports a forbidden capability")
        elif isinstance(node, ast.Name) and (node.id in _DANGEROUS or node.id.startswith("__")):
            raise ValueError("candidate uses a forbidden builtin")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr != "__init__":
                raise ValueError("candidate uses forbidden introspection")
            if node.attr in _ATTRIBUTES:
                raise ValueError("candidate uses a forbidden capability")


def package_candidate(candidate_dir_or_files, max_bytes: int = 1_048_576,
                      max_files: int = 32, *, import_whitelist=()) -> dict:
    """Snapshot UTF-8 source; hashes never depend on host paths or timestamps.

    Inputs are a directory or a mapping of relative paths to text/bytes.
    ``import_whitelist`` is an operator-owned extension to the import policy.
    """
    if type(max_bytes) is not int or max_bytes < 1 or type(max_files) is not int or max_files < 1:
        raise ValueError("candidate limits must be positive integers")
    files: dict[str, bytes] = {}
    total = 0

    def add(name, content):
        nonlocal total
        name = _name(name)
        if name in files:
            raise ValueError("duplicate candidate path")
        if len(files) >= max_files:
            raise ValueError("candidate exceeds file limit")
        if not isinstance(content, (str, bytes)):
            raise ValueError("candidate contents must be text or bytes")
        data = content.encode("utf-8") if isinstance(content, str) else content
        if total + len(data) > max_bytes:
            raise ValueError("candidate exceeds byte limit")
        try:
            text = data.decode("utf-8")
        except UnicodeError:
            raise ValueError("candidate files must be UTF-8 text") from None
        if any(ord(c) < 32 and c not in "\n\r\t" for c in text):
            raise ValueError("candidate contains binary content")
        files[name] = data
        total += len(data)

    if isinstance(candidate_dir_or_files, Mapping):
        for name, content in candidate_dir_or_files.items():
            add(name, content)
    else:
        root = Path(candidate_dir_or_files)
        if root.is_symlink() or not root.is_dir():
            raise ValueError("candidate must be a regular directory")
        try:
            for directory, dirs, names in os.walk(root, followlinks=False):
                for name in dirs + names:
                    if (Path(directory) / name).is_symlink():
                        raise ValueError("candidate symlinks are forbidden")
                for name in names:
                    path = Path(directory) / name
                    relative = path.relative_to(root).as_posix()
                    _name(relative)
                    if len(files) >= max_files:
                        raise ValueError("candidate exceeds file limit")
                    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) |
                                 getattr(os, "O_NONBLOCK", 0))
                    with os.fdopen(fd, "rb") as stream:
                        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                            raise ValueError("candidate contains a non-regular file")
                        add(relative, stream.read(max_bytes - total + 1))
        except OSError:
            raise ValueError("candidate files could not be read") from None
    if not files:
        raise ValueError("candidate is empty")
    local_modules = {p.split("/")[0].removesuffix(".py") for p in files}
    for name, data in files.items():
        if name.endswith(".py"):
            _scan(data.decode("utf-8"), local_modules, frozenset(import_whitelist))
    manifest = [{"path": name, "size_bytes": len(files[name]),
                 "sha256": hashlib.sha256(files[name]).hexdigest()}
                for name in sorted(files)]
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for entry in manifest:
            info = tarfile.TarInfo(entry["path"])
            info.size = entry["size_bytes"]
            info.mode = 0o444
            try:
                tar.addfile(info, io.BytesIO(files[entry["path"]]))
            except (ValueError, UnicodeError):
                raise ValueError("candidate path cannot be archived") from None
    return {"sha256": hashlib.sha256(archive.getvalue()).hexdigest(),
            "manifest_sha256": hashlib.sha256(_canonical({"files": manifest})).hexdigest(),
            "manifest": manifest, "files": {n: files[n].decode("utf-8") for n in sorted(files)},
            "total_bytes": total, "file_count": len(files)}


def sign_evidence(payload: dict, secret_key: str) -> dict:
    """Sign a detached JSON snapshot with HMAC-SHA256."""
    if not isinstance(payload, dict) or not isinstance(secret_key, str) or not secret_key:
        raise ValueError("evidence requires a dictionary and nonempty secret key")
    data = _canonical(payload)
    return {"payload": json.loads(data), "algorithm": "hmac-sha256",
            "signature": hmac.new(secret_key.encode("utf-8"), data, hashlib.sha256).hexdigest()}


def verify_evidence(signed_bundle: dict, secret_key: str) -> bool:
    """Reject malformed, modified, or incorrectly authenticated evidence."""
    try:
        if set(signed_bundle) != {"payload", "algorithm", "signature"}:
            return False
        if signed_bundle["algorithm"] != "hmac-sha256":
            return False
        expected = sign_evidence(signed_bundle["payload"], secret_key)["signature"]
        return hmac.compare_digest(expected, signed_bundle["signature"])
    except (TypeError, ValueError, KeyError, OverflowError, RecursionError):
        return False
