"""Bounded checks with explicit, operator-selected isolation.

``none`` and ``subprocess_rlimit`` are for trusted code: limits do not prevent
filesystem or network access. macOS does not enforce an address-space limit;
CPU time, output-file size, core dumps and open-file limits still apply. Bubblewrap exposes required system directories and explicitly selected runtime
paths read-only, plus an isolated writable workspace. Do not place controller secrets where an
untrusted worker can read them. No backend silently falls back to another.
Worker output and exception text never cross the result boundary; command specs
are operator-facing and must not be included in public evidence.
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import base64
import math
import os
import pickle
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Sequence


# Apply limits inside a fresh interpreter, avoiding preexec_fn after HTTP threads
# have started. exec preserves the process group used for timeout cleanup.
_LIMIT_WRAPPER = """
import json, os, resource, sys
limits = json.loads(sys.argv[1])
for name, value in limits.items():
    key = getattr(resource, name)
    _, hard = resource.getrlimit(key)
    cap = value if hard == resource.RLIM_INFINITY else min(value, hard)
    resource.setrlimit(key, (cap, cap))
os.execvpe(sys.argv[2], sys.argv[2:], os.environ)
"""
_CALL_WRAPPER = """
from contextlib import nullcontext
from pathlib import Path
import base64, pickle, sys
fn = pickle.loads(base64.b64decode(sys.argv[1]))
result = fn()
if result is False:
    raise SystemExit(1)
"""


class ExecutionSandbox:
    """Run argv without a shell, or a pickleable importable zero-arg callable.

    Callable return values are deliberately not exposed. Returning exactly
    ``False`` fails the check; other normal returns succeed. Lambdas, closures,
    and functions in ``__main__`` are unsupported; use an explicit argv instead.
    """

    def __init__(self, mode: str = "none", *, memory_bytes: int = 2_147_483_648,
                 file_bytes: int = 16_777_216, max_open_files: int = 64,
                 docker_image: str = "lmhub-gym-worker:local", docker_cpus: float = 1.0):
        if mode not in {"none", "subprocess_rlimit", "bwrap", "docker"}:
            raise ValueError("unsupported sandbox mode")
        for value in (memory_bytes, file_bytes, max_open_files):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("resource limits must be positive integers")
        if isinstance(docker_cpus, bool) or not isinstance(docker_cpus, (int, float)) or not math.isfinite(docker_cpus) or docker_cpus <= 0:
            raise ValueError("docker_cpus must be positive finite")
        self.mode = mode
        self.memory_bytes = memory_bytes
        self.file_bytes = file_bytes
        self.max_open_files = max_open_files
        self.docker_image = docker_image
        self.docker_cpus = float(docker_cpus)

    @staticmethod
    def _timeout(timeout_s: float) -> float:
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
            raise ValueError("timeout must be a positive finite number")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout must be a positive finite number")
        return float(timeout_s)

    def build_spec(self, cmd: Sequence[str], timeout_s: float = 30,
                   workdir: str | None = None, *, environment=None, readonly_paths=(),
                   allow_missing_binary: bool = False) -> dict:
        """Build an internal launch spec; it contains operator-local paths."""
        timeout_s = self._timeout(timeout_s)
        if isinstance(cmd, (str, bytes)) or not isinstance(cmd, Sequence) or not cmd:
            raise ValueError("command must be a nonempty argv sequence")
        if any(not isinstance(arg, str) or "\x00" in arg for arg in cmd):
            raise ValueError("command arguments must be strings without NUL")
        command = list(cmd)
        env = {"PATH": os.defpath, "LANG": "C", "LC_ALL": "C",
               "PYTHONHASHSEED": "0", "PYTHONNOUSERSITE": "1",
               "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "HOME": "/tmp", "TMPDIR": "/tmp"}
        if environment:
            if set(environment) != {"LMHUB_METHOD_PATHS"}:
                raise ValueError("unsupported worker environment")
            env.update(environment)
        cwd = workdir or tempfile.gettempdir()
        if self.mode == "docker":
            from .isolation import build_docker_command

            docker_bin = shutil.which("docker")
            if docker_bin is None:
                if not allow_missing_binary:
                    raise RuntimeError("sandbox_unavailable")
                docker_bin = "docker"
            command = build_docker_command(
                command,
                image=self.docker_image,
                workdir=cwd,
                readonly_paths=readonly_paths,
                memory_bytes=self.memory_bytes,
                cpus=self.docker_cpus,
                extra_env=environment or None,
                docker_bin=docker_bin,
            )
            command = [
                sys.executable,
                "-I",
                "-c",
                "import os,sys;os.setsid();os.chdir(sys.argv[1]);os.execvpe(sys.argv[2],sys.argv[2:],os.environ)",
                cwd,
                *command,
            ]
            return {
                "command": command,
                "env": env,
                "cwd": cwd,
                "timeout_s": timeout_s,
                "mode": self.mode,
            }
        if self.mode != "none":
            import json
            limits = {"RLIMIT_CPU": max(1, math.ceil(timeout_s)),
                      "RLIMIT_FSIZE": self.file_bytes,
                      "RLIMIT_NOFILE": self.max_open_files,
                      "RLIMIT_CORE": 0}
            if sys.platform != "darwin":
                limits["RLIMIT_AS"] = self.memory_bytes
            command = [sys.executable, "-I", "-c", _LIMIT_WRAPPER,
                       json.dumps(limits), *command]
        if self.mode == "bwrap":
            bwrap = shutil.which("bwrap")
            if sys.platform != "linux" or bwrap is None:
                raise RuntimeError("sandbox_unavailable")
            binds = []
            system_paths = ["/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc/ld.so.cache"]
            runtime_paths = [sys.prefix, sys.base_prefix, *readonly_paths]
            for path in dict.fromkeys(system_paths + runtime_paths):
                resolved = str(Path(path).resolve())
                if resolved == "/":
                    raise ValueError("sandbox cannot expose host root")
                if Path(path).exists():
                    binds.extend(["--ro-bind", path, path])
            command = [bwrap, "--die-with-parent", "--new-session", "--unshare-all",
                       *binds, "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
                       "--bind", cwd, cwd, "--chdir", cwd, "--", *command]
        # A fresh launcher owns the session and cwd so Popen can use posix_spawn
        # after numerical libraries have initialized in the controller.
        command = [sys.executable, "-I", "-c",
                   "import os,sys;os.setsid();os.chdir(sys.argv[1]);os.execvpe(sys.argv[2],sys.argv[2:],os.environ)", cwd, *command]
        return {"command": command, "env": env, "cwd": cwd,
                "timeout_s": timeout_s, "mode": self.mode}

    def run_bounded(self, fn_or_cmd, timeout_s: float = 30, *, workdir=None,
                    environment=None, readonly_paths=()) -> dict:
        """Return only fixed status labels and numeric exit codes, never output."""
        timeout_s = self._timeout(timeout_s)
        command = fn_or_cmd
        if callable(fn_or_cmd):
            if (getattr(fn_or_cmd, "__module__", None) == "__main__"
                    or "<locals>" in getattr(fn_or_cmd, "__qualname__", "")):
                return {"ok": False, "status": "failed", "returncode": None,
                        "error": "unsupported_callable"}
            try:
                encoded = base64.b64encode(pickle.dumps(fn_or_cmd)).decode("ascii")
            except (pickle.PickleError, TypeError, AttributeError):
                return {"ok": False, "status": "failed", "returncode": None,
                        "error": "unsupported_callable"}
            command = [sys.executable, "-I", "-c", _CALL_WRAPPER, encoded]
        try:
            with (nullcontext(workdir) if workdir else tempfile.TemporaryDirectory(prefix="lmhub-gym-")) as directory:
                spec = self.build_spec(command, timeout_s, directory, environment=environment, readonly_paths=readonly_paths)
                proc = subprocess.Popen(spec["command"],
                                        env=spec["env"], stdin=subprocess.DEVNULL,
                                        stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL,
                                        close_fds=False)
                try:
                    code = proc.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    self._kill_group(proc)
                    proc.wait()
                    return {"ok": False, "status": "timeout", "returncode": None,
                            "error": "timeout"}
                finally:
                    # Stop descendants even when the direct child exits early.
                    self._kill_group(proc)
                return {"ok": code == 0,
                        "status": "completed" if code == 0 else "failed",
                        "returncode": code}
        except (OSError, RuntimeError, ValueError, OverflowError):
            return {"ok": False, "status": "failed", "returncode": None,
                    "error": "sandbox_unavailable" if self.mode in {"bwrap", "docker"}
                    else "launch_failed"}

    @staticmethod
    def _kill_group(proc: subprocess.Popen) -> None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
