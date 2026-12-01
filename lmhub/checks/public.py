"""Scan public text without echoing secret values in diagnostic reports."""
from __future__ import annotations

import re
import subprocess
import shutil
from pathlib import Path

# These files deliberately contain adversarial sanitizer fixtures or redaction rules.
SANITIZER_ALLOWLIST = frozenset({
    "lmhub/checks/public.py", "lmhub/experiments/export_data.py",
    "tests/test_fair_ablations_and_conjectures.py", "tests/test_protocol_and_calibrate.py",
    "tests/test_phase1b_checks.py",
    "website/tests/data_contract.test.mjs",
})
IGNORED_DIRS = frozenset({".git", "node_modules", "__pycache__", ".pytest_cache",
                          ".venv", "venv", "dist", "build", ".astro", ".next"})
TEXT_SUFFIXES = frozenset({".py", ".md", ".mdx", ".rst", ".txt", ".json", ".jsonl",
    ".yaml", ".yml", ".toml", ".cfg", ".ini", ".sh", ".sbatch", ".js", ".jsx",
    ".mjs", ".cjs", ".ts", ".tsx", ".css", ".html", ".astro", ".svg", ".xml", ".csv"})
RULES = {
    "access_token": re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|\bgh[pousr]_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b|\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b"),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----"),
    "local_path": re.compile(r"/Users/|/home/|[A-Za-z]:[\\/]Users[\\/]", re.I),
    "private_ip": re.compile(r"(?<![\w.])(?:10(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}|192\.168(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2}|172\.(?:1[6-9]|2\d|3[01])(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2})(?![\w.])"),
    "private_hostname": re.compile(r"(?:[\"']|https?://)[A-Za-z0-9][A-Za-z0-9.-]*\.(?:local|internal|lan)(?=[\"'/:\s]|$)", re.I),
    "internal_term": re.compile(
        r"\bFLA\b|flash-linear-attention|official_fla|"
        + "Next" + "Transformer"
        + r"|WeChat|微信|群聊|日报|修内科|SuSun|modules_meta|DS-V4|\bchats\b|daily digests",
        re.I,
    ),
    "personal_email": re.compile(r"\b[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}\b"),
}


def scan_text(text: str) -> list[dict]:
    """Return only rule names and line numbers; never return matched credentials."""
    findings = []
    for rule, pattern in RULES.items():
        for match in pattern.finditer(text):
            if rule == "personal_email":
                domain = match.group().rsplit("@", 1)[1].lower()
                if domain in {"example.com", "example.org", "example.net"} or domain.endswith(".invalid"):
                    continue
            findings.append({"rule": rule, "line": text.count("\n", 0, match.start()) + 1})
    return sorted(findings, key=lambda item: (item["line"], item["rule"]))


def _files(root: Path):
    try:
        proc = subprocess.run([shutil.which("git") or "git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                              check=True, capture_output=True, close_fds=True)
        names = [Path(p) for p in proc.stdout.decode().split("\0") if p]
    except (OSError, subprocess.CalledProcessError):
        names = [p.relative_to(root) for p in root.rglob("*") if p.is_file()]
    for relative in sorted(set(names)):
        path = root / relative
        if any(part in IGNORED_DIRS for part in relative.parts) or relative.as_posix() in SANITIZER_ALLOWLIST:
            continue
        if path.is_symlink() or not path.is_file():
            continue
        if path.suffix.lower() in TEXT_SUFFIXES or path.name in {"Dockerfile", "Makefile", ".gitignore", "LICENSE", "CODEOWNERS"}:
            yield relative, path


def check_public_repo(root=".") -> dict:
    """Check tracked and nonignored project text, or all project text without Git."""
    root = Path(root).resolve()
    findings, count = [], 0
    for relative, path in _files(root):
        count += 1
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            findings.append({"file": relative.as_posix(), "rule": "unreadable_text", "line": 0})
            continue
        findings.extend({"file": relative.as_posix(), **item} for item in scan_text(content))
    return {"schema": "lmhub-public-check-v1", "passed": not findings,
            "scanned_files": count, "findings": findings}
