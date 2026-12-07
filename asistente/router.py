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
