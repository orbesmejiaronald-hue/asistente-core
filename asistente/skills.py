"""Registro de manuales de procedimiento (SKILL.md) dentro del workspace."""

from __future__ import annotations

import re
from pathlib import Path


class SkillRegistry:
    """Descubre y lee skills en formato Markdown dentro de workspace/skills/."""

    DEFAULT_INVESTIGACION_SKILL = (
        "# Skill: Investigación con fuentes verificadas\n\n"
        "1. Usa `web.search` para descubrir URLs reales (nunca inventes enlaces).\n"
        "2. Usa `web.read` para leer el contenido real de la fuente antes de afirmar cifras o fechas.\n"
        "3. Si una página falla o pide verificación anti-bot, repórtalo sin rellenar huecos.\n"
    )

    def __init__(self, skills_dir: str | Path) -> None:
        self.skills_dir = Path(skills_dir).resolve()
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_defaults()

    def _ensure_defaults(self) -> None:
        default_dir = self.skills_dir / "investigacion"
        default_file = default_dir / "SKILL.md"
        if not default_file.exists():
            default_dir.mkdir(parents=True, exist_ok=True)
            default_file.write_text(self.DEFAULT_INVESTIGACION_SKILL, encoding="utf-8")

    @staticmethod
    def _extract_summary(content: str) -> str:
        for line in content.splitlines():
            clean = line.strip().lstrip("#").strip()
            if clean:
                return clean[:120]
        return "Sin descripción"

    def list_skills(self) -> list[dict[str, str]]:
        items: list[dict[str, str]] = []
        for entry in sorted(self.skills_dir.iterdir()):
            if entry.is_dir():
                skill_file = entry / "SKILL.md"
                if skill_file.is_file():
                    text = skill_file.read_text(encoding="utf-8", errors="replace")
                    items.append(
                        {
                            "name": entry.name,
                            "path": f"skills/{entry.name}/SKILL.md",
                            "summary": self._extract_summary(text),
                        }
                    )
            elif entry.is_file() and entry.suffix.lower() == ".md":
                text = entry.read_text(encoding="utf-8", errors="replace")
                items.append(
                    {
                        "name": entry.stem,
                        "path": f"skills/{entry.name}",
                        "summary": self._extract_summary(text),
                    }
                )
        return items

    def read_skill(self, name: str) -> dict[str, str]:
        clean = name.strip().strip("\"'.,;:¿?¡!")
        if not clean or "/" in clean or "\\" in clean or ".." in clean or not re.match(r"^[A-Za-z0-9_.-]+$", clean):
            raise FileNotFoundError(f"Nombre de skill inválido: {name}")

        candidates = [
            (self.skills_dir / clean / "SKILL.md", f"skills/{clean}/SKILL.md"),
            (self.skills_dir / f"{clean}.md", f"skills/{clean}.md"),
        ]
        for path, rel in candidates:
            if path.is_file():
                return {
                    "name": clean,
                    "path": rel,
                    "content": path.read_text(encoding="utf-8", errors="replace"),
                }
        raise FileNotFoundError(f"Skill no encontrado: {clean}")

