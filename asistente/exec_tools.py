"""Ejecución segura y acotada de comandos Linux dentro del workspace sandbox."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .sandbox import WorkspaceSandbox


class ExecToolError(RuntimeError):
    """Error de validación o seguridad al ejecutar comandos en el sandbox."""


_FORBIDDEN_PATTERNS = [
    r"(?:^|\s|;|&)sudo\b",
    r"\brm\s+-[^\s]*r[^\s]*f[^\s]*\s+/(?:\s|$)",
    r"\brm\s+-[^\s]*f[^\s]*r[^\s]*\s+/(?:\s|$)",
    r"\bmkfs(?:\.[a-z0-9]+)?\b",
    r"\bdd\s+if=",
    r"\bshutdown\b",
    r"\breboot\b",
    r":\(\)\s*\{",
]


def _check_safe_command(command: str) -> str:
    clean = command.strip()
    if not clean:
        raise ExecToolError("El comando no puede estar vacío.")
    for pat in _FORBIDDEN_PATTERNS:
        if re.search(pat, clean, flags=re.IGNORECASE):
            raise ExecToolError("Comando bloqueado por regla de seguridad del sandbox.")
    return clean


def _truncate(text: str, limit: int = 4000) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[salida truncada]"


def _bwrap_path() -> str | None:
    return shutil.which("bwrap")


def _build_bwrap_argv(bwrap_bin: str, sandbox: WorkspaceSandbox, safe_cmd: str) -> list[str]:
    argv = [bwrap_bin]
    for ro_dir in ("/usr", "/bin", "/lib", "/lib64", "/etc/alternatives"):
        if Path(ro_dir).exists():
            argv.extend(["--ro-bind", ro_dir, ro_dir])
    argv.extend(
        [
            "--bind",
            str(sandbox.root),
            "/workspace",
            "--chdir",
            "/workspace",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--unshare-all",
            "--die-with-parent",
            "--setenv",
            "HOME",
            "/workspace",
            "--setenv",
            "PATH",
            "/usr/bin:/bin",
            "/bin/bash",
            "-lc",
            safe_cmd,
        ]
    )
    return argv


def run_sandbox_command(
    sandbox: WorkspaceSandbox,
    command: str,
    timeout_seconds: float = 20.0,
) -> dict[str, Any]:
    """Ejecuta un comando bash aislado con Bubblewrap (si existe) en /workspace."""
    safe_cmd = _check_safe_command(command)
    bwrap_bin = _bwrap_path()
    isolated = bool(bwrap_bin)
    argv = _build_bwrap_argv(bwrap_bin, sandbox, safe_cmd) if bwrap_bin else ["/bin/bash", "-lc", safe_cmd]
    try:
        proc = subprocess.run(
            argv,
            cwd=None if isolated else str(sandbox.root),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        return {
            "command": safe_cmd,
            "returncode": proc.returncode,
            "stdout": _truncate(proc.stdout or ""),
            "stderr": _truncate(proc.stderr or ""),
            "timed_out": False,
            "isolated": isolated,
        }
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return {
            "command": safe_cmd,
            "returncode": -1,
            "stdout": _truncate(stdout),
            "stderr": _truncate(stderr),
            "timed_out": True,
            "isolated": isolated,
        }

