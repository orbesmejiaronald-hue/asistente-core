"""Entorno aislado de archivos (workspace sandbox) para el asistente."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class SandboxError(ValueError):
    """Error de validación o acceso fuera del workspace sandbox."""


class WorkspaceSandbox:
    """Gestiona archivos del asistente estrictamente dentro de su carpeta raíz."""

    DEFAULT_USER_MD = (
        "# Perfil del usuario\n\n"
        "- Idioma: Español\n"
        "- Preferencia: Respuestas claras, directas y verificadas.\n"
    )
    DEFAULT_MEMORY_MD = (
        "# Memoria larga del asistente\n\n"
        "- Arquitectura: Router 2 niveles (Z.ai primario + Groq fallback).\n"
        "- Regla: Confirmación explícita antes de acciones sensibles o destructivas.\n"
    )

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "notes").mkdir(exist_ok=True)
        (self.root / "skills").mkdir(exist_ok=True)
        self._ensure_default_files()

    def _ensure_default_files(self) -> None:
        user_md = self.root / "USER.md"
        if not user_md.exists():
            user_md.write_text(self.DEFAULT_USER_MD, encoding="utf-8")
        memory_md = self.root / "MEMORY.md"
        if not memory_md.exists():
            memory_md.write_text(self.DEFAULT_MEMORY_MD, encoding="utf-8")

    def _resolve_safe(self, rel_path: str) -> Path:
        cleaned = rel_path.strip().lstrip("/")
        if not cleaned:
            raise SandboxError("La ruta del archivo no puede estar vacía.")
        candidate = (self.root / cleaned).resolve()
        if not candidate.is_relative_to(self.root):
            raise SandboxError("Acceso denegado: ruta fuera del workspace sandbox.")
        return candidate

    def list_files(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for path in sorted(self.root.rglob("*")):
            if path.is_file():
                rel = path.relative_to(self.root).as_posix()
                stat = path.stat()
                items.append(
                    {
                        "path": rel,
                        "size_bytes": stat.st_size,
                        "modified_ts": int(stat.st_mtime),
                    }
                )
        return items

    def read_file(self, rel_path: str, max_bytes: int = 100_000) -> dict[str, Any]:
        target = self._resolve_safe(rel_path)
        if not target.is_file():
            raise SandboxError(f"Archivo no encontrado en sandbox: {rel_path}")
        raw = target.read_bytes()
        truncated = len(raw) > max_bytes
        text = raw[:max_bytes].decode("utf-8", errors="replace")
        return {
            "path": target.relative_to(self.root).as_posix(),
            "content": text,
            "size_bytes": len(raw),
            "truncated": truncated,
        }

    def write_file(self, rel_path: str, content: str) -> dict[str, Any]:
        target = self._resolve_safe(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {
            "path": target.relative_to(self.root).as_posix(),
            "size_bytes": target.stat().st_size,
            "written": True,
        }

    def delete_file(self, rel_path: str) -> dict[str, Any]:
        target = self._resolve_safe(rel_path)
        if not target.is_file():
            raise SandboxError(f"Archivo no encontrado en sandbox: {rel_path}")
        target.unlink()
        return {
            "path": target.relative_to(self.root).as_posix(),
            "deleted": True,
        }

