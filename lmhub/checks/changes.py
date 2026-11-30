"""Classify changed paths for selecting public contract checks."""
from __future__ import annotations

from pathlib import PurePosixPath
import subprocess
import shutil

CATEGORIES = ("tests", "website", "docs", "contract", "results")


def classify_paths(paths) -> dict[str, list[str]]:
    result = {category: [] for category in CATEGORIES}
    for raw in sorted(set(paths)):
        path = PurePosixPath(str(raw).replace("\\", "/"))
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Diff paths must be repository relative")
        name = path.as_posix()
        first = path.parts[0] if path.parts else ""
        if first == "tests":
            category = "tests"
        elif first == "website":
            category = "website"
        elif first == "docs" or name.lower().endswith((".md", ".rst")):
            category = "docs"
        elif first in {"results", "evidence"}:
            category = "results"
        else:
            category = "contract"
        result[category].append(name)
    return result


def classify_diff(root=".", base="HEAD") -> dict[str, list[str]]:
    """Compare working tree to a verified Git revision, including removed paths."""
    revision = subprocess.run([shutil.which("git") or "git", "-C", str(root), "rev-parse", "--verify", "--end-of-options", base],
                              check=True, capture_output=True, text=True, close_fds=False).stdout.strip()
    output = subprocess.run([shutil.which("git") or "git", "-C", str(root), "diff", "--name-only", "-z", revision, "--"],
                            check=True, capture_output=True, close_fds=False).stdout.decode()
    return classify_paths(name for name in output.split("\0") if name)
