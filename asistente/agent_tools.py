"""Catálogo y ejecutor de herramientas agénticas para Tool Calling del LLM."""

from __future__ import annotations

from typing import Any

from .browser_tools import BrowserToolError, InteractiveBrowserManager, browse_js_page
from .doc_tools import create_docx
from .sandbox import SandboxError, WorkspaceSandbox
from .web_tools import WebToolError, web_read, web_search

DESTRUCTIVE_TOOL_MAP: dict[str, str] = {
    "workspace_delete": "workspace.delete",
    "sandbox_exec": "sandbox.exec",
}

AGENT_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "docs_create_docx",
            "description": "Crea un archivo Word (.docx) real en workspace/docs/ y devuelve su enlace de descarga.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "Nombre o ruta relativa (ej. gatos.docx o docs/resumen.docx)."},
                    "title": {"type": "string", "description": "Título principal del documento."},
                    "body": {"type": "string", "description": "Contenido en texto/markdown sencillo (## subtítulos y - viñetas)."},
                },
                "required": ["filename", "title", "body"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "workspace_list",
            "description": "Lista los archivos guardados en el workspace sandbox.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "workspace_read",
            "description": "Lee el contenido de un archivo dentro de workspace/.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Ruta relativa dentro de workspace/ (ej. USER.md)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "workspace_write",
            "description": "Crea o actualiza un archivo de texto/markdown en workspace/.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Ruta relativa dentro de workspace/ (ej. notes/ideas.md)."},
                    "content": {"type": "string", "description": "Contenido a escribir."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Busca información en fuentes públicas verificadas y devuelve títulos, URLs y extractos.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Consulta de búsqueda."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_read",
            "description": "Lee el contenido textual limpio de una página web pública por URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL HTTP(S) pública a leer."},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_browse_js",
            "description": "Abre una página web pública en un navegador Chrome real con JavaScript (ideal para páginas dinámicas/SPA o para tomar captura de pantalla PNG).",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL HTTP(S) pública a abrir."},
                    "take_screenshot": {"type": "boolean", "description": "True si el usuario pide captura de pantalla."},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "workspace_delete",
            "description": "Elimina un archivo del workspace (dispara tarjeta de confirmación para el usuario).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Ruta relativa del archivo a borrar."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sandbox_exec",
            "description": "Ejecuta un comando Linux dentro del workspace (dispara tarjeta de confirmación para el usuario).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Comando bash a ejecutar."},
                },
                "required": ["command"],
            },
        },
    },
]


def execute_safe_agent_tool(
    name: str,
    args: dict[str, Any],
    sandbox: WorkspaceSandbox,
    tavily_api_key: str = "",
    browser_manager: InteractiveBrowserManager | None = None,
) -> dict[str, Any]:
    """Ejecuta una herramienta segura del catálogo y devuelve resultado estructurado."""
    try:
        if name == "docs_create_docx":
            res = create_docx(
                sandbox,
                rel_path=str(args.get("filename", "documento.docx")),
                title=str(args.get("title", "Documento")),
                body=str(args.get("body", "")),
            )
            return {"ok": True, **res}
        if name == "workspace_list":
            return {"ok": True, "items": sandbox.list_files()}
        if name == "workspace_read":
            return {"ok": True, **sandbox.read_file(str(args.get("path", "")))}
        if name == "workspace_write":
            return {
                "ok": True,
                **sandbox.write_file(str(args.get("path", "")), str(args.get("content", ""))),
            }
        if name == "web_search":
            return {
                "ok": True,
                "results": web_search(
                    str(args.get("query", "")),
                    limit=5,
                    tavily_api_key=tavily_api_key,
                ),
            }
        if name == "web_read":
            return {"ok": True, **web_read(str(args.get("url", "")))}
        if name == "web_browse_js":
            url = str(args.get("url", ""))
            take_shot = bool(args.get("take_screenshot", False))
            if browser_manager is not None:
                res = browser_manager.open_url(
                    url,
                    include_text=True,
                    screenshot_sandbox=sandbox if take_shot else None,
                )
                return {"ok": True, "browser_live": True, **res}
            return {
                "ok": True,
                **browse_js_page(url, sandbox, take_screenshot=take_shot),
            }
        return {"ok": False, "error": f"Herramienta no soportada: {name}"}
    except (SandboxError, WebToolError, BrowserToolError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}

