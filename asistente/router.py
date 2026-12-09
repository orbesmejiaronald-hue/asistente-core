"""Enrutador determinista inicial en español con guardas de negación y ambigüedad."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RouteDecision:
    """Resultado observable de la clasificación de una petición."""

    route: str  # direct | llm | clarify
    skill: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    effect_class: str = "read"  # read | write_local | destructive_local | external
    reason: str = ""
    clarify_options: list[str] = field(default_factory=list)


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", _strip_accents(text).lower()).strip()


def _clean_title(raw: str) -> str:
    title = raw.strip().strip(".,;:\"'¿?¡!")
    title = re.sub(r"^(?:la|el|de|del)\s+", "", title, flags=re.IGNORECASE).strip()
    return title


def _match_existing_note_title(text: str, notes: list[dict[str, Any]]) -> str | None:
    """Busca si el texto menciona el título de alguna nota existente."""
    norm_text = _norm(text)
    candidates: list[str] = []
    for note in notes:
        title = str(note.get("title", "")).strip()
        if not title:
            continue
        norm_title = _norm(title)
        if re.search(rf"\b{re.escape(norm_title)}\b", norm_text):
            candidates.append(title)
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        # Prioriza coincidencia más específica (título más largo)
        candidates.sort(key=len, reverse=True)
        return candidates[0]
    return None


def route_request(
    text: str,
    notes: list[dict[str, Any]] | None = None,
    preferences: list[dict[str, Any]] | None = None,
) -> RouteDecision:
    """Enruta peticiones en español evitando falsos positivos por negación o ambigüedad."""
    del preferences  # Reservado para reglas futuras dependientes de preferencias
    known_notes = notes or []
    raw = text.strip()
    norm = _norm(raw)

    if not norm:
        return RouteDecision(
            route="clarify",
            effect_class="read",
            reason="empty_input",
            clarify_options=["Escribe una petición o pregunta concreta."],
        )

    # 1. Guarda contra negación o subordinación de verbos destructivos
    has_negated_delete = bool(
        re.search(r"\b(?:no|nunca|sin)\s+(?:me\s+)?(?:borres|borrar|elimines|eliminar|quites|quitar)\b", norm)
    )
    has_read_intent = bool(
        re.search(r"\b(?:solo\s+dime|dime|muestrame|muestra|que\s+falta|que\s+hay|lee|ver)\b", norm)
    )
    if has_negated_delete and has_read_intent:
        matched_title = _match_existing_note_title(raw, known_notes)
        if matched_title:
            return RouteDecision(
                route="direct",
                skill="notes.get",
                params={"title": matched_title},
                effect_class="read",
                reason="negated_delete_resolved_to_read",
            )
        return RouteDecision(
            route="llm",
            skill=None,
            params={},
            effect_class="read",
            reason="negated_delete_safe_fallback_llm",
        )

    # 2. Guarda de ambigüedad (envío externo o referentes temporales/vagos con efecto)
    has_external_send = bool(
        re.search(r"\b(?:pasale|enviale|mandale|envia|manda|comparte)\b", norm)
    )
    has_temporal_vague = bool(
        re.search(
            r"\b(?:lo\s+de\s+manana|el\s+de\s+ayer|la\s+de\s+ayer|lo\s+de\s+ayer|nota\s+de\s+(?:ayer|manana|hoy))\b",
            norm,
        )
    )
    has_vague_target = has_temporal_vague or bool(
        re.search(r"\b(?:eso\s+de|esa\s+nota|la\s+nota)\b", norm)
    )
    has_modify_or_delete = bool(
        re.search(r"\b(?:quitame|quita|borra|elimina|cambia|mueve)\b", norm)
    )
    has_explicit_named_note = bool(
        re.search(r"\bnota\s+[\"']?[a-z0-9_ -]+", norm)
    ) and not has_temporal_vague
    if (has_external_send and (has_vague_target or has_modify_or_delete)) or (
        has_vague_target and has_modify_or_delete and not has_explicit_named_note
    ):
        options: list[str] = []
        if has_external_send:
            options.append("Indica el destinatario exacto y el canal (ej. correo o mensaje) antes de enviar.")
        note_titles = [str(n["title"]) for n in known_notes[:3] if n.get("title")]
        if note_titles:
            options.append(f"Especifica a qué nota te refieres: {', '.join(note_titles)}.")
        else:
            options.append("Especifica el nombre exacto de la nota o elemento a modificar.")
        return RouteDecision(
            route="clarify",
            skill=None,
            params={},
            effect_class="external" if has_external_send else "destructive_local",
            reason="ambiguous_reference_or_external_send",
            clarify_options=options,
        )

    # 3. Rutas directas claras en español
    # 3a. Listar notas
    if re.match(
        r"^(?:lista|ver|muestra|muestrame|dime)\s+(?:todas\s+)?(?:mis\s+|las\s+)?notas\b|^que\s+notas\s+tengo\b",
        norm,
    ):
        return RouteDecision(
            route="direct",
            skill="notes.list",
            params={},
            effect_class="read",
            reason="direct_notes_list",
        )

    # 3b. Leer una nota específica
    m_get = re.match(
        r"^[¿¡\s]*(?:lee|leer|muestra|mu[eé]strame|abre|ver|qu[eé]\s+hay\s+en|qu[eé]\s+falta\s+en)\s+(?:la\s+)?nota\s+(.+)$",
        raw.strip(),
        flags=re.IGNORECASE,
    )
    if m_get:
        title = _clean_title(m_get.group(1))
        matched = _match_existing_note_title(title, known_notes) or title
        if matched:
            return RouteDecision(
                route="direct",
                skill="notes.get",
                params={"title": matched},
                effect_class="read",
                reason="direct_notes_get",
            )

    # 3c. Crear o guardar nota
    m_upsert = re.match(
        r"^(?:crea|crear|guarda|guardar)\s+(?:una\s+|la\s+)?nota(?:\s+llamada)?\s+([^:]+?)\s*(?::|\bcon\s+(?:el\s+contenido\s+)?)\s*(.+)$",
        raw.strip(),
        flags=re.IGNORECASE,
    )
    if m_upsert:
        title = _clean_title(m_upsert.group(1))
        body = m_upsert.group(2).strip()
        if title and body:
            return RouteDecision(
                route="direct",
                skill="notes.upsert",
                params={"title": title, "body": body},
                effect_class="write_local",
                reason="direct_notes_upsert",
            )

    # 3d. Añadir a nota existente
    m_append = re.match(
        r"^(?:anade|añade|agrega|anota)\s+(?:a|en)\s+(?:la\s+)?nota\s+([^:]+?)\s*:\s*(.+)$",
        raw.strip(),
        flags=re.IGNORECASE,
    )
    if m_append:
        title = _clean_title(m_append.group(1))
        body = m_append.group(2).strip()
        if title and body:
            matched = _match_existing_note_title(title, known_notes) or title
            return RouteDecision(
                route="direct",
                skill="notes.append",
                params={"title": matched, "body": body},
                effect_class="write_local",
                reason="direct_notes_append",
            )

    # 3e. Borrar nota (destructivo: exige confirmación explícita)
    if not has_negated_delete:
        m_del = re.match(
            r"^(?:borra|borrar|elimina|eliminar)\s+(?:la\s+)?nota\s+(.+)$",
            raw.strip(),
            flags=re.IGNORECASE,
        )
        if m_del:
            title = _clean_title(m_del.group(1))
            matched = _match_existing_note_title(title, known_notes) or title
            if matched:
                return RouteDecision(
                    route="direct",
                    skill="notes.delete",
                    params={"title": matched},
                    effect_class="destructive_local",
                    reason="direct_notes_delete_requires_confirmation",
                )

    # 3f. Guardar preferencia explícita
    m_pref = re.match(
        r"^(?:recuerda\s+que\s+(?:yo\s+)?prefiero|guarda\s+(?:la\s+)?preferencia(?:\s+de)?|prefiero)\s+(.+)$",
        raw.strip(),
        flags=re.IGNORECASE,
    )
    if m_pref:
        pref_text = m_pref.group(1).strip().rstrip(".")
        if pref_text and len(pref_text.split()) <= 16:
            return RouteDecision(
                route="direct",
                skill="memory.add_preference",
                params={"text": f"Prefiero {pref_text}" if norm.startswith("prefiero") else pref_text},
                effect_class="write_local",
                reason="direct_add_preference",
            )

    # 3g. Documentos Word (.docx) en workspace/docs/
    m_docx_content = re.match(
        r"^(?:crea|crear|genera|generar|haz|hazme)\s+(?:un\s+)?(?:archivo\s+de\s+|documento\s+(?:de\s+)?)?word(?:\s+llamado)?\s+([^\s:]+?)\s*(?::|\bcon(?:\s+el\s+contenido)?\s*:?)\s*(.+)$",
        raw.strip(),
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m_docx_content:
        path = m_docx_content.group(1).strip("\"'.,;:¿?¡!")
        body = m_docx_content.group(2).strip()
        if path and body:
            title = path.rsplit("/", 1)[-1].removesuffix(".docx").replace("_", " ").strip().title() or "Documento"
            return RouteDecision(
                route="direct",
                skill="docs.create_docx",
                params={"path": path, "title": title, "body": body},
                effect_class="write_local",
                reason="direct_docs_create_docx",
            )

    m_docx_topic = re.match(
        r"^(?:crea|crear|genera|generar|haz|hazme)\s+(?:un\s+)?(?:archivo\s+de\s+|documento\s+(?:de\s+)?)?word(?:\s+llamado\s+([^\s]+))?\s+sobre\s+(.+?)\s*[?.!]*$",
        raw.strip(),
        flags=re.IGNORECASE,
    )
    if m_docx_topic:
        custom_name = (m_docx_topic.group(1) or "").strip("\"'.,;:¿?¡!")
        topic = m_docx_topic.group(2).strip()
        if topic:
            slug = re.sub(r"[^a-z0-9]+", "_", _norm(topic)).strip("_")[:36] or "documento"
            path = custom_name or f"docs/{slug}.docx"
            return RouteDecision(
                route="direct",
                skill="docs.create_docx",
                params={"path": path, "title": topic[:80], "topic": topic},
                effect_class="write_local",
                reason="direct_docs_create_docx_topic",
            )

    # 3g2. Acciones de Workspace Sandbox desde el chat (archivos)
    if re.match(
        r"^(?:lista|ver|muestra|muestrame|dime|que\s+hay)\s+(?:en\s+)?(?:todos\s+)?(?:los\s+)?(?:archivos(?:\s+del\s+(?:workspace|sandbox))?|workspace|sandbox)\b|^que\s+archivos\s+(?:tengo|hay)(?:\s+en\s+(?:el\s+)?(?:workspace|sandbox))?\b",
        norm,
    ):
        return RouteDecision(
            route="direct",
            skill="workspace.list",
            params={},
            effect_class="read",
            reason="direct_workspace_list",
        )

    m_ws_read = re.match(
        r"^[¿¡\s]*(?:lee|leer|muestra|mu[eé]strame|abre|ver|qu[eé]\s+hay\s+en)\s+(?:el\s+)?archivo\s+([^\s]+)\s*[?.!]*$",
        raw.strip(),
        flags=re.IGNORECASE,
    )
    if m_ws_read:
        path = m_ws_read.group(1).strip("\"'.,;:¿?¡!")
        if path:
            return RouteDecision(
                route="direct",
                skill="workspace.read",
                params={"path": path},
                effect_class="read",
                reason="direct_workspace_read",
            )

    m_ws_write = re.match(
        r"^(?:crea|crear|guarda|guardar|escribe|escribir)\s+(?:un\s+|el\s+|en\s+el\s+)?archivo\s+([^\s:]+?)\s*(?::|\bcon(?:\s+el\s+contenido)?\s*:?)\s*(.+)$",
        raw.strip(),
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m_ws_write:
        path = m_ws_write.group(1).strip("\"'.,;:¿?¡!")
        content = m_ws_write.group(2).strip()
        if path and content:
            return RouteDecision(
                route="direct",
                skill="workspace.write",
                params={"path": path, "content": content},
                effect_class="write_local",
                reason="direct_workspace_write",
            )

    if not has_negated_delete:
        m_ws_del = re.match(
            r"^(?:borra|borrar|elimina|eliminar)\s+(?:el\s+)?archivo\s+([^\s]+)\s*[?.!]*$",
            raw.strip(),
            flags=re.IGNORECASE,
        )
        if m_ws_del:
            path = m_ws_del.group(1).strip("\"'.,;:¿?¡!")
            if path:
                return RouteDecision(
                    route="direct",
                    skill="workspace.delete",
                    params={"path": path},
                    effect_class="destructive_local",
                    reason="direct_workspace_delete_requires_confirmation",
                )

    # 3h. Skills (manuales SKILL.md en workspace/skills/)
    if re.match(
        r"^(?:lista|ver|muestra|muestrame|dime)\s+(?:todos\s+)?(?:mis\s+|los\s+)?skills\b|^que\s+skills\s+(?:tengo|hay)\b",
        norm,
    ):
        return RouteDecision(
            route="direct",
            skill="skills.list",
            params={},
            effect_class="read",
            reason="direct_skills_list",
        )

    m_skill_read = re.match(
        r"^[¿¡\s]*(?:lee|leer|muestra|mu[eé]strame|abre|ver)\s+(?:el\s+)?skill\s+([A-Za-z0-9_.-]+)\s*[?.!]*$",
        raw.strip(),
        flags=re.IGNORECASE,
    )
    if m_skill_read:
        return RouteDecision(
            route="direct",
            skill="skills.read",
            params={"name": m_skill_read.group(1)},
            effect_class="read",
            reason="direct_skills_read",
        )

    # 3i0. Navegador real con JavaScript (Playwright bajo demanda)
    if re.match(
        r"^[¿¡\s]*(?:abre|abrir|inicia|iniciar|enciende|muestra|mu[eé]strame)\s+(?:el\s+)?navegador(?:\s+web)?(?:\b.*)?$",
        raw.strip(),
        flags=re.IGNORECASE,
    ) and "http" not in norm:
        return RouteDecision(
            route="direct",
            skill="web.browse_js",
            params={"url": "https://es.wikipedia.org", "take_screenshot": True},
            effect_class="read",
            reason="direct_open_live_browser",
        )

    m_browse_js = re.match(
        r"^[¿¡\s]*(?:(?:toma|haz|saca)(?:\s+una)?\s+captura(?:\s+de\s+pantalla)?(?:\s+de)?|(?:navega|navegar|visita|visitar|abre\s+en\s+(?:el\s+)?navegador|captura(?:\s+de)?))(?:\s+(?:en|la\s+p[aá]gina|la\s+url|el\s+sitio))?\s+(https?://\S+)\s*[?.!]*$",
        raw.strip(),
        flags=re.IGNORECASE,
    )
    if m_browse_js:
        url = m_browse_js.group(1).rstrip(").,;!?\"'")
        take_shot = bool(re.search(r"\b(?:captura|screenshot)\b", norm))
        return RouteDecision(
            route="direct",
            skill="web.browse_js",
            params={"url": url, "take_screenshot": take_shot},
            effect_class="read",
            reason="direct_web_browse_js",
        )

    # 3i. Navegador Modo 2: leer o resumir una página URL pública
    m_web_read = re.match(
        r"^[¿¡\s]*(?:(resume|resumir|resumen\s+de)|(?:lee|leer|abre|abrir|muestra|mu[eé]strame|ver))(?:\s+(?:la\s+p[aá]gina|la\s+url|el\s+enlace|la\s+web))?\s+(https?://\S+)\s*[?.!]*$",
        raw.strip(),
        flags=re.IGNORECASE,
    )
    if m_web_read:
        summarize = bool(m_web_read.group(1))
        url = m_web_read.group(2).rstrip(").,;!?\"'")
        return RouteDecision(
            route="direct",
            skill="web.read",
            params={"url": url, "summarize": summarize},
            effect_class="read",
            reason="direct_web_read",
        )

    # 3j. Navegador Modo 1: buscar en la web
    m_web_search = re.match(
        r"^[¿¡\s]*(?:busca|buscar|investiga|investigar|consulta|consultar)\s+(?:en\s+(?:internet|la\s+web)|en\s+web)\s+(.+?)\s*[?.!]*$",
        raw.strip(),
        flags=re.IGNORECASE,
    )
    if m_web_search:
        query = m_web_search.group(1).strip()
        if query:
            return RouteDecision(
                route="direct",
                skill="web.search",
                params={"query": query},
                effect_class="read",
                reason="direct_web_search",
            )

    # 3k. Terminal Linux en sandbox (siempre exige aprobación)
    m_exec = re.match(
        r"^(?:ejecuta|ejecutar|corre|correr)\s+(?:el\s+comando|en\s+(?:la\s+)?terminal|en\s+bash)\s+(.+)$",
        raw.strip(),
        flags=re.IGNORECASE,
    )
    if m_exec:
        cmd = m_exec.group(1).strip()
        if cmd:
            return RouteDecision(
                route="direct",
                skill="sandbox.exec",
                params={"command": cmd},
                effect_class="destructive_local",
                reason="direct_sandbox_exec_requires_confirmation",
            )

    # 4. Envío externo claro sin ambigüedad (para ejercicios de permiso / reconciliación)
    if has_external_send and not has_vague_target:
        return RouteDecision(
            route="direct",
            skill="external.simulate_send",
            params={"summary": raw},
            effect_class="external",
            reason="direct_external_requires_confirmation",
        )

    # 5. Resto de peticiones → modelo de lenguaje
    return RouteDecision(
        route="llm",
        skill=None,
        params={},
        effect_class="read",
        reason="open_or_complex_query",
    )
