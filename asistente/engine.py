"""Núcleo de ejecución persistente, permisos y reconciliación del asistente."""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any

from .config import Settings
from .llm import LLMClient
from .router import RouteDecision, route_request
from .storage import Storage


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
        "Eres un asistente personal en español. Responde con claridad, precisión y sin inventar datos. "
        "Si el usuario pide brevedad, responde en pocas palabras."
    )

    def __init__(
        self,
        storage: Storage,
        llm: LLMClient,
        settings: Settings | None = None,
    ) -> None:
        self.storage = storage
        self.llm = llm
        self.settings = settings or Settings()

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
                step = self.storage.create_step(
                    run_id=run_id,
                    seq=1,
                    skill_name=decision.skill,
                    params=decision.params,
                    params_hash=step_hash,
                    effect_class=decision.effect_class,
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
                        f"Confirmación requerida para '{decision.skill}' "
                        f"con parámetros {json.dumps(decision.params, ensure_ascii=False)}."
                    ),
                    event_type="run_awaiting_confirmation",
                    event_payload={
                        "confirmation_id": conf["confirmation_id"],
                        "step_id": step["step_id"],
                        "skill": decision.skill,
                        "params": decision.params,
                    },
                )
                return self.storage.get_run_state(run_id)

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

        # 3. Ruta LLM
        context_lines: list[str] = [
            f"Preferencia: {p['text']}" for p in preferences
        ]
        for item in retrieved:
            context_lines.append(
                f"{item['kind']} ({item['title']}): {item['text']}"
            )
        llm_resp = self.llm.generate(
            prompt=text,
            system=self.SYSTEM_PROMPT,
            context=context_lines,
        )
        self.storage.update_run(
            run_id,
            state="completed",
            result_text=llm_resp.text,
            event_type="run_completed",
            event_payload={
                "model": llm_resp.model,
                "eval_tokens": llm_resp.eval_tokens,
                "load_ms": llm_resp.load_ms,
                "prompt_eval_ms": llm_resp.prompt_eval_ms,
                "eval_ms": llm_resp.eval_ms,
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

