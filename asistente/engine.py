"""Núcleo de ejecución persistente, permisos y reconciliación del asistente."""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any

from .agent_tools import (
    AGENT_TOOLS_SCHEMA,
    DESTRUCTIVE_TOOL_MAP,
    execute_safe_agent_tool,
)
from .browser_tools import BrowserToolError, InteractiveBrowserManager, browse_js_page
from .config import Settings
from .doc_tools import create_docx
from .exec_tools import ExecToolError, run_sandbox_command
from .llm import LLMClient, LLMResponse, MockLLMClient, _build_messages
from .router import RouteDecision, route_request
from .sandbox import SandboxError, WorkspaceSandbox
from .skills import SkillRegistry
from .storage import Storage
from .web_tools import WebToolError, web_read, web_search


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def compute_request_hash(
    text: str,
    enable_direct_route: bool,
    enable_memory: bool,
) -> str:
    canonical = json.dumps(
        {
            "text": text,
            "enable_direct_route": enable_direct_route,
            "enable_memory": enable_memory,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return _sha256_text(canonical)


def compute_step_hash(skill: str, params: dict[str, Any]) -> str:
    canonical = json.dumps(
        {"skill": skill, "params": params},
        sort_keys=True,
        ensure_ascii=False,
    )
    return _sha256_text(canonical)


class AssistantEngine:
    """Orquestador principal: enruta, recupera memoria, valida permisos y ejecuta."""

    SYSTEM_PROMPT = (
        "Eres un asistente personal en español con herramientas reales sobre un workspace Linux sandbox. "
        "Tienes herramientas reales para crear documentos Word (.docx) con docs_create_docx, leer/escribir/listar "
        "archivos del workspace, buscar y leer páginas web (web_search, web_read), navegar páginas con JavaScript "
        "y tomar capturas de pantalla (web_browse_js), y ejecutar comandos. "
        "Cuando el usuario te pida crear un Word, archivo, buscar en internet o navegar/capturar una web, USA las "
        "herramientas directamente; nunca digas que no puedes crear o descargar archivos. "
        "Responde con claridad, precisión y sin inventar datos. Si el usuario pide brevedad, responde en pocas palabras."
    )

    def __init__(
        self,
        storage: Storage,
        llm: LLMClient,
        settings: Settings | None = None,
        sandbox: WorkspaceSandbox | None = None,
        browser_manager: InteractiveBrowserManager | None = None,
    ) -> None:
        self.storage = storage
        self.llm = llm
        self.settings = settings or Settings()
        self.sandbox = sandbox or WorkspaceSandbox(self.settings.workspace_dir)
        self.skills = SkillRegistry(self.sandbox.root / "skills")
        self.browser_manager = browser_manager

    def reconcile_on_startup(self) -> list[str]:
        """Reconcilia pasos externos interrumpidos al reiniciar el servicio."""
        return self.storage.reconcile_interrupted_runs()

    def submit_request(
        self,
        *,
        user_id: str,
        device_id: str,
        client_request_key: str,
        text: str,
        enable_direct_route: bool = True,
        enable_memory: bool = True,
    ) -> dict[str, Any]:
        params_hash = compute_request_hash(text, enable_direct_route, enable_memory)
        run, created = self.storage.create_or_get_run(
            user_id=user_id,
            client_request_key=client_request_key,
            input_text=text,
            params_hash=params_hash,
        )
        run_id = run["run_id"]
        if not created:
            return self.storage.get_run_state(run_id)

        # 1. Recuperar preferencias activas y hasta 3 fragmentos de memoria
        preferences = self.storage.list_preferences(user_id) if enable_memory else []
        retrieved = (
            self.storage.search_memory(user_id, text, limit=3)
            if enable_memory
            else []
        )
        context_snapshot = {
            "device_id": device_id,
            "applied_preference_ids": [p["id"] for p in preferences],
            "retrieved_items": [
                {
                    "kind": item["kind"],
                    "id": item["id"],
                    "title": item["title"],
                    "source": item["source"],
                }
                for item in retrieved
            ],
            "retrieved_note_ids": [
                item["id"] for item in retrieved if item["kind"] == "note"
            ],
        }

        notes = self.storage.list_notes(user_id)
        if enable_direct_route:
            decision = route_request(text, notes=notes, preferences=preferences)
        else:
            decision = RouteDecision(
                route="llm",
                skill=None,
                params={},
                effect_class="read",
                reason="direct_route_disabled",
            )

        context_snapshot["route"] = decision.route
        context_snapshot["skill"] = decision.skill
        context_snapshot["route_reason"] = decision.reason
        self.storage.update_run(
            run_id,
            state="running",
            context_snapshot=context_snapshot,
            event_type="route_selected",
            event_payload={
                "route": decision.route,
                "skill": decision.skill,
                "effect_class": decision.effect_class,
                "reason": decision.reason,
            },
        )

        # 2. Ejecutar según ruta
        if decision.route == "clarify":
            msg = "Necesito aclarar tu petición antes de actuar:\n" + "\n".join(
                f"- {opt}" for opt in decision.clarify_options
            )
            self.storage.update_run(
                run_id,
                state="awaiting_clarification",
                result_text=msg,
                event_type="clarification_requested",
                event_payload={"options": decision.clarify_options},
            )
            return self.storage.get_run_state(run_id)

        if decision.route == "direct" and decision.skill is not None:
            step_hash = compute_step_hash(decision.skill, decision.params)
            if decision.effect_class in {"destructive_local", "external"}:
                return self._request_confirmation(
                    run_id=run_id,
                    skill=decision.skill,
                    params=decision.params,
                    effect_class=decision.effect_class,
                )

            # Ejecución directa segura (read o write_local)
            step = self.storage.create_step(
                run_id=run_id,
                seq=1,
                skill_name=decision.skill,
                params=decision.params,
                params_hash=step_hash,
                effect_class=decision.effect_class,
                state="executing",
            )
            self._execute_safe_direct_step(
                run_id=run_id,
                step_id=step["step_id"],
                user_id=user_id,
                skill=decision.skill,
                params=decision.params,
            )
            return self.storage.get_run_state(run_id)

        # 3. Ruta LLM (con bucle agéntico de Tool Calling)
        context_lines: list[str] = [
            f"Preferencia: {p['text']}" for p in preferences
        ]
        for item in retrieved:
            context_lines.append(
                f"{item['kind']} ({item['title']}): {item['text']}"
            )
        tools_used: list[str] = []
        last_download_url: str | None = None
        last_tool_result: dict[str, Any] | None = None
        browser_live = False
        llm_resp: LLMResponse | None = None
        try:
            if hasattr(self.llm, "generate_with_tools") and not isinstance(self.llm, MockLLMClient):
                if enable_memory:
                    context_lines.extend(self._read_workspace_memory_lines())
                base_msgs = list(_build_messages(text, self.SYSTEM_PROMPT, context_lines))
                history_msgs = (
                    self._build_recent_history_messages(user_id=user_id, exclude_run_id=run_id, limit=6)
                    if enable_memory
                    else []
                )
                if history_msgs and base_msgs and base_msgs[0]["role"] == "system":
                    messages: list[dict[str, Any]] = [base_msgs[0], *history_msgs, *base_msgs[1:]]
                else:
                    messages = [*history_msgs, *base_msgs]
                max_turns = max(3, min(self.settings.max_steps_per_run + 2, 6))
                for _ in range(max_turns):
                    llm_resp = self.llm.generate_with_tools(messages=messages, tools=AGENT_TOOLS_SCHEMA)
                    if not llm_resp.tool_calls:
                        break
                    for tc in llm_resp.tool_calls:
                        if tc.name in DESTRUCTIVE_TOOL_MAP:
                            mapped_skill = DESTRUCTIVE_TOOL_MAP[tc.name]
                            return self._request_confirmation(
                                run_id=run_id,
                                skill=mapped_skill,
                                params=tc.arguments,
                                effect_class="destructive_local",
                            )
                    messages.append(
                        {
                            "role": "assistant",
                            "content": llm_resp.text or None,
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                                    },
                                }
                                for tc in llm_resp.tool_calls
                            ],
                        }
                    )
                    for tc in llm_resp.tool_calls:
                        res = execute_safe_agent_tool(
                            tc.name,
                            tc.arguments,
                            self.sandbox,
                            tavily_api_key=self.settings.tavily_api_key,
                            browser_manager=self.browser_manager,
                        )
                        tools_used.append(tc.name)
                        last_tool_result = res
                        if res.get("download_url"):
                            last_download_url = str(res["download_url"])
                        if res.get("browser_live"):
                            browser_live = True
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": self._compact_tool_payload(res),
                            }
                        )

                # Regla anti-JSON crudo: si agotó pasos sin texto final, pedir síntesis en lenguaje natural
                if llm_resp is not None and not llm_resp.text.strip() and last_tool_result is not None:
                    try:
                        synth_msgs = [
                            *messages,
                            {
                                "role": "user",
                                "content": (
                                    "Con la información obtenida de las herramientas, redacta ahora tu respuesta "
                                    "final clara y estructurada en español citando las fuentes reales (sin devolver JSON)."
                                ),
                            },
                        ]
                        synth_resp = self.llm.generate_with_tools(messages=synth_msgs, tools=[])
                        if synth_resp.text.strip():
                            llm_resp = synth_resp
                    except Exception:
                        pass
            else:
                llm_resp = self.llm.generate(
                    prompt=text,
                    system=self.SYSTEM_PROMPT,
                    context=context_lines,
                )
        except Exception as exc:
            self.storage.update_run(
                run_id,
                state="failed",
                result_text=f"Error al consultar el modelo: {exc}",
                event_type="run_failed",
                event_payload={"error": str(exc)},
            )
            return self.storage.get_run_state(run_id)

        assert llm_resp is not None
        final_text = llm_resp.text.strip()
        if not final_text and last_tool_result is not None:
            final_text = self._human_fallback_for_tool_result(last_tool_result, last_download_url)

        completed_payload: dict[str, Any] = {
            "model": llm_resp.model,
            "eval_tokens": llm_resp.eval_tokens,
            "load_ms": llm_resp.load_ms,
            "prompt_eval_ms": llm_resp.prompt_eval_ms,
            "eval_ms": llm_resp.eval_ms,
        }
        if tools_used:
            completed_payload["tools_used"] = tools_used
        if last_download_url:
            completed_payload["download_url"] = last_download_url
        if browser_live:
            completed_payload["browser_live"] = True

        self.storage.update_run(
            run_id,
            state="completed",
            result_text=final_text,
            event_type="run_completed",
            event_payload=completed_payload,
        )
        return self.storage.get_run_state(run_id)

    @staticmethod
    def _compact_tool_payload(res: dict[str, Any], max_chars: int = 2200) -> str:
        compact: dict[str, Any] = {}
        for k, v in res.items():
            if isinstance(v, str) and len(v) > 1400:
                compact[k] = v[:1400] + "..."
            else:
                compact[k] = v
        raw = json.dumps(compact, ensure_ascii=False)
        if len(raw) <= max_chars:
            return raw
        return raw[:max_chars]

    @staticmethod
    def _human_fallback_for_tool_result(
        res: dict[str, Any],
        download_url: str | None,
    ) -> str:
        if download_url and res.get("path"):
            return f"Archivo creado en '{res['path']}'. Descarga: {download_url}"
        if res.get("error"):
            return f"No se pudo completar la acción: {res['error']}"
        if res.get("title") and res.get("url"):
            excerpt = str(res.get("text") or "").strip()[:1200]
            return f"**{res['title']}** ({res['url']})\n\n{excerpt}"
        if res.get("results"):
            lines = [
                f"{idx}. **{it.get('title', '')}** — {it.get('url', '')}"
                for idx, it in enumerate(res["results"], start=1)
            ]
            return "Resultados encontrados:\n\n" + "\n".join(lines)
        return "Acción completada en el workspace."

    def _read_workspace_memory_lines(self) -> list[str]:
        """Lee fragmentos acotados de USER.md y MEMORY.md dentro del sandbox."""
        lines: list[str] = []
        for fname in ("USER.md", "MEMORY.md"):
            try:
                data = self.sandbox.read_file(fname, max_bytes=500)
                content = str(data.get("content", "")).strip()
                if content:
                    compact = " ".join(content.splitlines())[:400]
                    lines.append(f"Archivo {fname}: {compact}")
            except SandboxError:
                continue
        return lines

    def _build_recent_history_messages(
        self,
        *,
        user_id: str,
        exclude_run_id: str,
        limit: int = 6,
    ) -> list[dict[str, str]]:
        """Recupera los últimos turnos completados del chat para continuidad conversacional."""
        recent = self.storage.list_recent_runs(user_id=user_id, limit=limit + 2)
        completed = [
            item
            for item in recent
            if item["run_id"] != exclude_run_id
            and item["state"] == "completed"
            and item["result_text"].strip()
        ]
        history: list[dict[str, str]] = []
        for item in completed[-limit:]:
            history.append({"role": "user", "content": item["input_text"][:400]})
            history.append({"role": "assistant", "content": item["result_text"][:600]})
        return history

    def _request_confirmation(
        self,
        *,
        run_id: str,
        skill: str,
        params: dict[str, Any],
        effect_class: str,
    ) -> dict[str, Any]:
        step_hash = compute_step_hash(skill, params)
        step = self.storage.create_step(
            run_id=run_id,
            seq=1,
            skill_name=skill,
            params=params,
            params_hash=step_hash,
            effect_class=effect_class,
            state="awaiting_confirmation",
        )
        conf = self.storage.create_confirmation(
            run_id=run_id,
            step_id=step["step_id"],
            params_hash=step_hash,
            ttl_seconds=self.settings.confirmation_ttl_seconds,
        )
        self.storage.update_run(
            run_id,
            state="awaiting_confirmation",
            result_text=(
                f"Confirmación requerida para '{skill}' "
                f"con parámetros {json.dumps(params, ensure_ascii=False)}."
            ),
            event_type="run_awaiting_confirmation",
            event_payload={
                "confirmation_id": conf["confirmation_id"],
                "step_id": step["step_id"],
                "skill": skill,
                "params": params,
            },
        )
        return self.storage.get_run_state(run_id)

    def _execute_safe_direct_step(
        self,
        *,
        run_id: str,
        step_id: str,
        user_id: str,
        skill: str,
        params: dict[str, Any],
    ) -> None:
        if skill == "notes.list":
            items = self.storage.list_notes(user_id)
            titles = [n["title"] for n in items]
            summary = (
                "Tus notas: " + ", ".join(titles)
                if titles
                else "No tienes notas guardadas."
            )
            self.storage.complete_read_step(
                run_id=run_id,
                step_id=step_id,
                receipt={"action": "notes.list", "count": len(items), "titles": titles},
                result_text=summary,
            )
            return

        if skill == "notes.get":
            title = str(params["title"])
            note = self.storage.get_note(user_id, title)
            if note is None:
                self.storage.complete_read_step(
                    run_id=run_id,
                    step_id=step_id,
                    receipt={"action": "notes.get", "found": False, "title": title},
                    result_text=f"No encontré la nota '{title}'.",
                )
            else:
                self.storage.complete_read_step(
                    run_id=run_id,
                    step_id=step_id,
                    receipt={
                        "action": "notes.get",
                        "found": True,
                        "note_id": note["id"],
                        "title": note["title"],
                        "body": note["body"],
                    },
                    result_text=f"Nota '{note['title']}': {note['body']}",
                )
            return

        if skill == "notes.upsert":
            self.storage.execute_local_note_step_atomic(
                run_id=run_id,
                step_id=step_id,
                action="upsert",
                user_id=user_id,
                title=str(params["title"]),
                body=str(params.get("body", "")),
            )
            return

        if skill == "notes.append":
            self.storage.execute_local_note_step_atomic(
                run_id=run_id,
                step_id=step_id,
                action="append",
                user_id=user_id,
                title=str(params["title"]),
                body=str(params.get("body", "")),
            )
            return

        if skill == "memory.add_preference":
            pref = self.storage.add_preference(user_id, str(params["text"]))
            self.storage.complete_read_step(
                run_id=run_id,
                step_id=step_id,
                receipt={
                    "action": "memory.add_preference",
                    "preference_id": pref["id"],
                    "text": pref["text"],
                },
                result_text=f"Preferencia guardada: {pref['text']}.",
            )
            return

        if skill == "workspace.list":
            items = self.sandbox.list_files()
            paths = [f"{item['path']} ({item['size_bytes']} B)" for item in items]
            summary = (
                "Archivos en workspace:\n" + "\n".join(f"- {p}" for p in paths)
                if paths
                else "El workspace está vacío."
            )
            self.storage.complete_read_step(
                run_id=run_id,
                step_id=step_id,
                receipt={"action": "workspace.list", "count": len(items), "paths": [i["path"] for i in items]},
                result_text=summary,
            )
            return

        if skill == "workspace.read":
            path = str(params["path"])
            try:
                res = self.sandbox.read_file(path)
                self.storage.complete_read_step(
                    run_id=run_id,
                    step_id=step_id,
                    receipt={"action": "workspace.read", "found": True, "path": res["path"]},
                    result_text=f"Contenido de {res['path']}:\n\n{res['content']}",
                )
            except SandboxError as exc:
                self.storage.complete_read_step(
                    run_id=run_id,
                    step_id=step_id,
                    receipt={"action": "workspace.read", "found": False, "path": path, "error": str(exc)},
                    result_text=str(exc),
                )
            return

        if skill == "workspace.write":
            path = str(params["path"])
            content = str(params.get("content", ""))
            try:
                res = self.sandbox.write_file(path, content)
                self.storage.complete_read_step(
                    run_id=run_id,
                    step_id=step_id,
                    receipt={"action": "workspace.write", **res},
                    result_text=f"Archivo '{res['path']}' guardado en workspace ({res['size_bytes']} B).",
                )
            except SandboxError as exc:
                self.storage.complete_read_step(
                    run_id=run_id,
                    step_id=step_id,
                    receipt={"action": "workspace.write", "written": False, "error": str(exc)},
                    result_text=str(exc),
                )
            return

        if skill == "skills.list":
            items = self.skills.list_skills()
            summary = (
                "Skills disponibles:\n"
                + "\n".join(f"- {s['name']} ({s['path']}): {s['summary']}" for s in items)
                if items
                else "No hay skills registrados en workspace/skills/."
            )
            self.storage.complete_read_step(
                run_id=run_id,
                step_id=step_id,
                receipt={"action": "skills.list", "count": len(items), "names": [s["name"] for s in items]},
                result_text=summary,
            )
            return

        if skill == "skills.read":
            name = str(params["name"])
            try:
                sk = self.skills.read_skill(name)
                self.storage.complete_read_step(
                    run_id=run_id,
                    step_id=step_id,
                    receipt={"action": "skills.read", "found": True, "name": sk["name"], "path": sk["path"]},
                    result_text=f"Skill '{sk['name']}' ({sk['path']}):\n\n{sk['content']}",
                )
            except FileNotFoundError as exc:
                self.storage.complete_read_step(
                    run_id=run_id,
                    step_id=step_id,
                    receipt={"action": "skills.read", "found": False, "name": name},
                    result_text=str(exc),
                )
            return

        if skill == "web.search":
            query = str(params["query"])
            try:
                results = web_search(
                    query,
                    limit=5,
                    tavily_api_key=self.settings.tavily_api_key,
                )
                if results:
                    lines = [
                        f"{idx}. {item['title']}\n   {item['url']}"
                        + (f"\n   {item['snippet']}" if item["snippet"] else "")
                        for idx, item in enumerate(results, start=1)
                    ]
                    out_text = f"Resultados web para '{query}':\n\n" + "\n\n".join(lines)
                else:
                    out_text = f"No se encontraron resultados web para '{query}'."
                self.storage.complete_read_step(
                    run_id=run_id,
                    step_id=step_id,
                    receipt={"action": "web.search", "query": query, "count": len(results), "results": results},
                    result_text=out_text,
                )
            except WebToolError as exc:
                self.storage.complete_read_step(
                    run_id=run_id,
                    step_id=step_id,
                    receipt={"action": "web.search", "query": query, "error": str(exc)},
                    result_text=f"Error en búsqueda web: {exc}",
                )
            return

        if skill == "web.read":
            url = str(params["url"])
            summarize = bool(params.get("summarize", False))
            try:
                page = web_read(url)
                if summarize:
                    try:
                        llm_resp = self.llm.generate(
                            prompt=f"Resume en español de forma breve y verificada el contenido de {page['url']} ({page['title']}):\n\n{page['text']}",
                            system=self.SYSTEM_PROMPT,
                        )
                        out_text = f"Resumen de {page['title']} ({page['url']}):\n\n{llm_resp.text}"
                    except Exception as exc:
                        out_text = f"No se pudo resumir {page['url']} ({exc}). Extracto:\n\n{page['text']}"
                else:
                    suffix = "\n\n[Texto truncado]" if page["truncated"] else ""
                    out_text = f"{page['title']} ({page['url']}):\n\n{page['text']}{suffix}"
                self.storage.complete_read_step(
                    run_id=run_id,
                    step_id=step_id,
                    receipt={"action": "web.read", "url": page["url"], "title": page["title"], "summarized": summarize},
                    result_text=out_text,
                )
            except WebToolError as exc:
                self.storage.complete_read_step(
                    run_id=run_id,
                    step_id=step_id,
                    receipt={"action": "web.read", "url": url, "error": str(exc)},
                    result_text=f"No se pudo leer la página: {exc}",
                )
            return

        if skill == "web.browse_js":
            url = str(params["url"])
            take_shot = bool(params.get("take_screenshot", False))
            try:
                is_live = False
                if self.browser_manager is not None:
                    page = self.browser_manager.open_url(
                        url,
                        include_text=True,
                        screenshot_sandbox=self.sandbox if take_shot else None,
                    )
                    is_live = True
                else:
                    page = browse_js_page(url, self.sandbox, take_screenshot=take_shot)
                suffix = "\n\n[Texto truncado]" if page.get("truncated") else ""
                shot_note = (
                    f"\n\nCaptura guardada en '{page['screenshot_path']}'."
                    if page.get("screenshot_path")
                    else ""
                )
                live_note = (
                    "\n\nEl navegador está activo en vivo. Pulsa **Abrir navegador en vivo** para ver o tomar el control."
                    if is_live
                    else ""
                )
                out_text = f"**{page['title']}** ({page['url']}):\n\n{page.get('text', '')}{suffix}{shot_note}{live_note}"
                self.storage.complete_read_step(
                    run_id=run_id,
                    step_id=step_id,
                    receipt={
                        "action": "web.browse_js",
                        "url": page["url"],
                        "title": page["title"],
                        "screenshot_path": page.get("screenshot_path"),
                        "download_url": page.get("download_url"),
                        "browser_live": is_live,
                    },
                    result_text=out_text,
                )
            except BrowserToolError as exc:
                self.storage.complete_read_step(
                    run_id=run_id,
                    step_id=step_id,
                    receipt={"action": "web.browse_js", "url": url, "error": str(exc)},
                    result_text=f"No se pudo abrir en el navegador: {exc}",
                )
            return

        if skill == "docs.create_docx":
            path = str(params["path"])
            title = str(params.get("title", "Documento"))
            body = str(params.get("body", "")).strip()
            topic = str(params.get("topic", "")).strip()
            if not body and topic:
                try:
                    llm_resp = self.llm.generate(
                        prompt=(
                            f"Redacta el contenido en español para un documento Word sobre: {topic}. "
                            "Usa subtítulos con '## ' y viñetas con '- '."
                        ),
                        system=self.SYSTEM_PROMPT,
                    )
                    body = llm_resp.text.strip()
                except Exception as exc:
                    body = f"Documento sobre {topic}.\n\n(No se pudo ampliar con el modelo: {exc})"
            try:
                res = create_docx(self.sandbox, rel_path=path, title=title, body=body or title)
                self.storage.complete_read_step(
                    run_id=run_id,
                    step_id=step_id,
                    receipt={"action": "docs.create_docx", **res},
                    result_text=(
                        f"Documento Word creado en '{res['path']}' ({res['size_bytes']} B). "
                        f"Descarga: {res['download_url']}"
                    ),
                )
            except SandboxError as exc:
                self.storage.complete_read_step(
                    run_id=run_id,
                    step_id=step_id,
                    receipt={"action": "docs.create_docx", "created": False, "error": str(exc)},
                    result_text=str(exc),
                )
            return

        raise ValueError(f"Habilidad directa no implementada: {skill}")

    def confirm_action(
        self,
        *,
        confirmation_id: str,
        params_hash: str,
        device_id: str,
    ) -> dict[str, Any]:
        outcome = self.storage.consume_confirmation(
            confirmation_id=confirmation_id,
            params_hash=params_hash,
            device_id=device_id,
        )
        run_id = outcome["run_id"]
        if not outcome["won"]:
            run_state = self.storage.get_run_state(run_id) if run_id else None
            return {
                "executed": False,
                "won": False,
                "reason": outcome["reason"],
                "consumed_by_device": outcome["consumed_by_device"],
                "run": run_state,
            }

        step = self.storage.get_step(outcome["step_id"])
        run_state = self.storage.get_run_state(run_id)
        assert step is not None
        params = json.loads(step["params_json"])
        skill = step["skill_name"]

        if skill == "notes.delete":
            self.storage.execute_local_note_step_atomic(
                run_id=run_id,
                step_id=step["step_id"],
                action="delete",
                user_id=run_state["user_id"],
                title=str(params["title"]),
            )
        elif skill == "workspace.delete":
            path = str(params["path"])
            try:
                res = self.sandbox.delete_file(path)
                self.storage.complete_read_step(
                    run_id=run_id,
                    step_id=step["step_id"],
                    receipt={"action": "workspace.delete", **res},
                    result_text=f"Archivo '{res['path']}' eliminado del workspace.",
                )
            except SandboxError as exc:
                self.storage.complete_read_step(
                    run_id=run_id,
                    step_id=step["step_id"],
                    receipt={"action": "workspace.delete", "deleted": False, "error": str(exc)},
                    result_text=str(exc),
                )
        elif skill == "sandbox.exec":
            cmd = str(params["command"])
            try:
                res = run_sandbox_command(self.sandbox, cmd)
                out_parts: list[str] = [f"Comando: {res['command']}", f"Código de salida: {res['returncode']}"]
                if res["timed_out"]:
                    out_parts.append("Estado: tiempo límite agotado")
                if res["stdout"].strip():
                    out_parts.append(f"Salida:\n{res['stdout'].strip()}")
                if res["stderr"].strip():
                    out_parts.append(f"Errores:\n{res['stderr'].strip()}")
                self.storage.complete_read_step(
                    run_id=run_id,
                    step_id=step["step_id"],
                    receipt={"action": "sandbox.exec", **res},
                    result_text="\n".join(out_parts),
                )
            except ExecToolError as exc:
                self.storage.complete_read_step(
                    run_id=run_id,
                    step_id=step["step_id"],
                    receipt={"action": "sandbox.exec", "blocked": True, "error": str(exc)},
                    result_text=str(exc),
                )
        elif skill == "external.simulate_send":
            idem_key = f"ext-{uuid.uuid4().hex}"
            self.storage.mark_external_step_executing(
                run_id=run_id,
                step_id=step["step_id"],
                idempotency_key=idem_key,
            )
            self.storage.complete_external_step(
                run_id=run_id,
                step_id=step["step_id"],
                receipt={
                    "action": "external.simulate_send",
                    "idempotency_key": idem_key,
                    "status": "delivered_simulated",
                    "summary": params.get("summary", ""),
                },
                result_text="Envío simulado completado y verificado.",
            )
        else:
            raise ValueError(f"Habilidad con confirmación no soportada: {skill}")

        return {
            "executed": True,
            "won": True,
            "reason": "consumed",
            "consumed_by_device": device_id,
            "run": self.storage.get_run_state(run_id),
        }

    def get_run_status(self, run_id: str, after_event_seq: int = 0) -> dict[str, Any]:
        return self.storage.get_run_state(run_id, after_event_seq=after_event_seq)

    def cancel_run(self, run_id: str) -> dict[str, Any]:
        return self.storage.cancel_run(run_id)

