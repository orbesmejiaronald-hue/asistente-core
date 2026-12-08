"""Generación de documentos Word (.docx) reales dentro del workspace sandbox."""

from __future__ import annotations

import re
import urllib.parse
from typing import Any

from docx import Document

from .sandbox import SandboxError, WorkspaceSandbox


def _normalize_docx_path(rel_path: str) -> str:
    clean = rel_path.strip().lstrip("/").replace("\\", "/")
    clean = re.sub(r"[^A-Za-z0-9_./-]", "_", clean).strip("._")
    if not clean:
        clean = "documento"
    if not clean.lower().endswith(".docx"):
        clean = f"{clean}.docx"
    if "/" not in clean:
        clean = f"docs/{clean}"
    return clean


def create_docx(
    sandbox: WorkspaceSandbox,
    rel_path: str,
    title: str,
    body: str,
) -> dict[str, Any]:
    """Crea un archivo .docx válido dentro de workspace/ y devuelve su URL de descarga."""
    normalized = _normalize_docx_path(rel_path)
    target = sandbox._resolve_safe(normalized)
    if target.suffix.lower() != ".docx":
        raise SandboxError("El archivo generado debe tener extensión .docx.")

    target.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    clean_title = title.strip() or target.stem.replace("_", " ").title()
    doc.add_heading(clean_title, level=1)

    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=2)
        elif line.startswith("# "):
            doc.add_heading(line[2:].strip(), level=2)
        elif line.startswith(("- ", "* ")):
            doc.add_paragraph(line[2:].strip(), style="List Bullet")
        else:
            doc.add_paragraph(line)

    doc.save(str(target))
    rel = target.relative_to(sandbox.root).as_posix()
    return {
        "path": rel,
        "size_bytes": target.stat().st_size,
        "download_url": f"/v1/workspace/files/download?path={urllib.parse.quote(rel)}",
    }

