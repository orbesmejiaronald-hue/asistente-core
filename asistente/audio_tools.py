"""Transcripción de audio a texto usando Groq Whisper (solo stdlib)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
import uuid


class AudioToolError(RuntimeError):
    """Error al validar o transcribir audio."""


def build_multipart_body(
    *,
    file_field: str,
    filename: str,
    content_type: str,
    file_bytes: bytes,
    fields: dict[str, str],
    boundary: str | None = None,
) -> tuple[bytes, str]:
    """Construye un cuerpo multipart/form-data válido sin librerías externas."""
    bnd = boundary or f"----AsistenteCore{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for key, val in fields.items():
        chunks.append(
            (
                f"--{bnd}\r\n"
                f'Content-Disposition: form-data; name="{key}"\r\n\r\n'
                f"{val}\r\n"
            ).encode("utf-8")
        )
    safe_name = filename.replace('"', "") or "audio.webm"
    safe_ctype = content_type or "audio/webm"
    chunks.append(
        (
            f"--{bnd}\r\n"
            f'Content-Disposition: form-data; name="{file_field}"; filename="{safe_name}"\r\n'
            f"Content-Type: {safe_ctype}\r\n\r\n"
        ).encode("utf-8")
    )
    chunks.append(file_bytes)
    chunks.append(f"\r\n--{bnd}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={bnd}"


def transcribe_audio_groq(
    *,
    audio_bytes: bytes,
    filename: str,
    content_type: str,
    api_key: str,
    model: str = "whisper-large-v3-turbo",
    language: str = "es",
    timeout: float = 30.0,
) -> str:
    """Transcribe audio corto usando Groq OpenAI-compatible audio/transcriptions."""
    if not api_key.strip():
        raise AudioToolError("No hay API key de Groq configurada para transcripción de voz.")
    if not audio_bytes:
        raise AudioToolError("El archivo de audio está vacío.")

    body, ctype_header = build_multipart_body(
        file_field="file",
        filename=filename,
        content_type=content_type,
        file_bytes=audio_bytes,
        fields={"model": model, "language": language},
    )
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/audio/transcriptions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": ctype_header,
            "User-Agent": "asistente-core/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data.get("text", "")).strip()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="ignore")[:240]
        except Exception:
            pass
        raise AudioToolError(f"HTTP {exc.code} al transcribir audio: {detail or exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise AudioToolError(f"Error de red al transcribir audio: {exc}") from exc

