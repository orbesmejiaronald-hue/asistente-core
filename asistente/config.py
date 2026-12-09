"""Configuración portable vía .env y variables de entorno (solo stdlib)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Parámetros de ejecución para el núcleo del asistente."""

    db_path: str = "/tmp/asistente.db"
    workspace_dir: str = "./workspace"
    llm_backend: str = "mock"  # mock | ollama | openai_compat
    llm_base_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen2.5:3b"
    llm_num_ctx: int = 2048
    llm_num_threads: int = 4
    llm_api_key: str = ""
    llm_fallback_backend: str = ""  # "", ollama, openai_compat, mock
    llm_fallback_base_url: str = ""
    llm_fallback_model: str = ""
    llm_fallback_api_key: str = ""
    llm_thinking_disabled: bool = True
    llm_timeout_seconds: float = 15.0
    tavily_api_key: str = ""
    allow_external_api: bool = False
    external_spend_cap_usd: float = 0.0
    max_steps_per_run: int = 3
    confirmation_ttl_seconds: int = 300


def _parse_dotenv(env_path: Path) -> dict[str, str]:
    """Lee un archivo .env simple (KEY=VALUE) sin dependencias externas."""
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1]
        if key:
            values[key] = val
    return values


def load_settings(env_file: str | Path | None = None) -> Settings:
    """Carga configuración combinando defaults, .env y variables de entorno."""
    file_vars: dict[str, str] = {}
    if env_file is not None:
        file_vars = _parse_dotenv(Path(env_file))
    else:
        default_env = Path.cwd() / ".env"
        if default_env.is_file():
            file_vars = _parse_dotenv(default_env)

    def _get(name: str, default: str) -> str:
        if name in os.environ:
            return os.environ[name]
        return file_vars.get(name, default)

    return Settings(
        db_path=_get("ASISTENTE_DB_PATH", "/tmp/asistente.db"),
        workspace_dir=_get("ASISTENTE_WORKSPACE_DIR", "./workspace"),
        llm_backend=_get("ASISTENTE_LLM_BACKEND", "mock").strip().lower(),
        llm_base_url=_get("ASISTENTE_LLM_BASE_URL", "http://127.0.0.1:11434").rstrip("/"),
        llm_model=_get("ASISTENTE_LLM_MODEL", "qwen2.5:3b"),
        llm_num_ctx=int(_get("ASISTENTE_LLM_NUM_CTX", "2048")),
        llm_num_threads=int(_get("ASISTENTE_LLM_NUM_THREADS", "4")),
        llm_api_key=_get("ASISTENTE_LLM_API_KEY", ""),
        llm_fallback_backend=_get("ASISTENTE_LLM_FALLBACK_BACKEND", "").strip().lower(),
        llm_fallback_base_url=_get("ASISTENTE_LLM_FALLBACK_BASE_URL", "").rstrip("/"),
        llm_fallback_model=_get("ASISTENTE_LLM_MODEL_FALLBACK", _get("ASISTENTE_LLM_FALLBACK_MODEL", "")),
        llm_fallback_api_key=_get("ASISTENTE_LLM_FALLBACK_API_KEY", ""),
        llm_thinking_disabled=_get("ASISTENTE_LLM_THINKING_DISABLED", "1").strip().lower() in {"1", "true", "yes", "si"},
        llm_timeout_seconds=float(_get("ASISTENTE_LLM_TIMEOUT_SECONDS", "15")),
        tavily_api_key=_get("ASISTENTE_TAVILY_API_KEY", "").strip(),
        allow_external_api=_get("ASISTENTE_ALLOW_EXTERNAL_API", "0").strip().lower() in {"1", "true", "yes", "si"},
        external_spend_cap_usd=float(_get("ASISTENTE_EXTERNAL_SPEND_CAP_USD", "0")),
        max_steps_per_run=int(_get("ASISTENTE_MAX_STEPS_PER_RUN", "3")),
        confirmation_ttl_seconds=int(_get("ASISTENTE_CONFIRMATION_TTL_SECONDS", "300")),
    )

