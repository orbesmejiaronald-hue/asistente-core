"""Herramientas web seguras (solo stdlib): búsqueda y lectura de páginas públicas."""

from __future__ import annotations

import ipaddress
import json
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from html import unescape
from html.parser import HTMLParser
from typing import Any


class WebToolError(RuntimeError):
    """Error de validación SSRF, red o parseo en herramientas web."""


_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
    )


def _validate_public_url(url: str) -> str:
    """Valida que la URL sea HTTP(S) pública y bloquea destinos internos (SSRF)."""
    raw = url.strip()
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise WebToolError(f"Esquema no permitido ({parsed.scheme or 'vacío'}): solo http/https.")

    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise WebToolError("La URL no contiene un host válido.")
    if host in {"localhost", "localhost.localdomain"} or host.endswith((".local", ".localhost", ".internal")):
        raise WebToolError(f"Acceso bloqueado a host local/interno: {host}")

    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        if _is_forbidden_ip(ip_obj):
            raise WebToolError(f"Acceso bloqueado a IP privada o reservada: {host}")
        return raw

    try:
        infos = socket.getaddrinfo(host, None)
        for info in infos:
            addr = info[4][0]
            try:
                resolved_ip = ipaddress.ip_address(addr.split("%")[0])
                if _is_forbidden_ip(resolved_ip):
                    raise WebToolError(f"El dominio {host} resuelve a una IP interna bloqueada.")
            except ValueError:
                continue
    except socket.gaierror:
        # Si falla la resolución DNS aquí, dejamos que la capa HTTP o mocks manejen el error.
        pass

    return raw


class _TextExtractor(HTMLParser):
    """Extrae título y texto legible de HTML ignorando scripts y estilos."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "head"}
    _BLOCK_TAGS = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr", "section", "article"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        t = tag.lower()
        if t == "title":
            self._in_title = True
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif t in self._BLOCK_TAGS and self._skip_depth == 0:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t in self._BLOCK_TAGS and self._skip_depth == 0:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        if self._skip_depth == 0:
            self.text_parts.append(data)


def parse_tavily_search_json(
    payload: dict[str, Any],
    limit: int = 5,
) -> list[dict[str, str]]:
    """Convierte la respuesta JSON de Tavily Search API en resultados limpios."""
    hits = payload.get("results") or []
    results: list[dict[str, str]] = []
    for hit in hits[: max(1, limit)]:
        url = str(hit.get("url", "")).strip()
        title = str(hit.get("title", "")).strip() or url
        content = re.sub(r"\s+", " ", str(hit.get("content", ""))).strip()
        if url.startswith(("http://", "https://")):
            results.append(
                {
                    "title": title,
                    "url": url,
                    "snippet": content[:320],
                }
            )
    return results


def parse_wikipedia_search_json(
    payload: dict[str, Any],
    lang: str = "es",
    limit: int = 5,
) -> list[dict[str, str]]:
    """Convierte la respuesta JSON de MediaWiki en resultados limpios con URL real."""
    hits = (payload.get("query") or {}).get("search") or []
    results: list[dict[str, str]] = []
    for hit in hits[: max(1, limit)]:
        title = str(hit.get("title", "")).strip()
        if not title:
            continue
        raw_snippet = str(hit.get("snippet", ""))
        clean_snippet = re.sub(r"<[^>]+>", "", unescape(raw_snippet))
        clean_snippet = re.sub(r"\s+", " ", clean_snippet).strip()
        slug = urllib.parse.quote(title.replace(" ", "_"), safe="/:_()-")
        results.append(
            {
                "title": title,
                "url": f"https://{lang}.wikipedia.org/wiki/{slug}",
                "snippet": clean_snippet,
            }
        )
    return results


def parse_readable_html(html: str, url: str, max_chars: int = 4000) -> dict[str, Any]:
    """Extrae título y texto limpio desde HTML."""
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    title = re.sub(r"\s+", " ", unescape("".join(parser.title_parts))).strip()
    raw_text = unescape("".join(parser.text_parts))
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw_text.splitlines()]
    compact = "\n".join(ln for ln in lines if ln)
    truncated = len(compact) > max_chars
    return {
        "url": url,
        "title": title or url,
        "text": compact[:max_chars],
        "truncated": truncated,
    }


def _fetch_text(url: str, timeout: float = 12.0, max_bytes: int = 512_000) -> tuple[str, str]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8",
            "Accept-Language": "es-ES,es;q=0.9,en;q=0.8",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            final_url = _validate_public_url(resp.geturl() or url)
            raw = resp.read(max_bytes)
            charset = resp.headers.get_content_charset() or "utf-8"
            return final_url, raw.decode(charset, errors="replace")
    except urllib.error.HTTPError as exc:
        raise WebToolError(f"HTTP {exc.code} al leer {url}: {exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise WebToolError(f"No se pudo acceder a {url}: {exc}") from exc


def _search_wikipedia_lang(query: str, lang: str, limit: int, timeout: float) -> list[dict[str, str]]:
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": str(max(1, min(limit, 10))),
            "format": "json",
        }
    )
    api_url = f"https://{lang}.wikipedia.org/w/api.php?{params}"
    _validate_public_url(api_url)
    req = urllib.request.Request(
        api_url,
        headers={
            "User-Agent": "asistente-core/1.0 (https://github.com/orbesmejiaronald-hue/asistente-core)",
            "Accept": "application/json",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise WebToolError(f"HTTP {exc.code} al consultar búsqueda ({lang}): {exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise WebToolError(f"Error en búsqueda ({lang}): {exc}") from exc
    return parse_wikipedia_search_json(payload, lang=lang, limit=limit)


def _search_tavily(
    query: str,
    api_key: str,
    limit: int,
    timeout: float,
) -> list[dict[str, str]]:
    api_url = "https://api.tavily.com/search"
    _validate_public_url(api_url)
    body = json.dumps(
        {
            "query": query,
            "search_depth": "basic",
            "max_results": max(1, min(limit, 10)),
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        api_url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {api_key.strip()}",
            "User-Agent": "asistente-core/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise WebToolError(f"HTTP {exc.code} al consultar Tavily: {exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise WebToolError(f"Error en búsqueda Tavily: {exc}") from exc
    return parse_tavily_search_json(payload, limit=limit)


def web_search(
    query: str,
    limit: int = 5,
    timeout: float = 12.0,
    tavily_api_key: str = "",
) -> list[dict[str, str]]:
    """Busca en la web abierta con Tavily si hay API key, con respaldo automático a Wikipedia."""
    clean_q = query.strip()
    if not clean_q:
        raise WebToolError("La consulta de búsqueda no puede estar vacía.")
    if tavily_api_key.strip():
        try:
            tavily_results = _search_tavily(clean_q, tavily_api_key, limit=limit, timeout=timeout)
            if tavily_results:
                return tavily_results
        except WebToolError:
            pass
    results = _search_wikipedia_lang(clean_q, lang="es", limit=limit, timeout=timeout)
    if not results:
        results = _search_wikipedia_lang(clean_q, lang="en", limit=limit, timeout=timeout)
    return results


def web_read(url: str, max_chars: int = 4000, timeout: float = 12.0) -> dict[str, Any]:
    """Lee una página pública y devuelve su título y texto limpio."""
    safe_url = _validate_public_url(url)
    final_url, body = _fetch_text(safe_url, timeout=timeout)
    return parse_readable_html(body, url=final_url, max_chars=max_chars)
