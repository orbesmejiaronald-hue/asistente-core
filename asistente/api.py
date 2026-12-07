"""API HTTP versionada (/v1) y eventos SSE sobre FastAPI."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .config import Settings, load_settings
from .engine import AssistantEngine
from .llm import build_llm_client
from .storage import IdempotencyConflictError, Storage, StorageError


class CreateRunRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    device_id: str = Field(..., min_length=1)
    client_request_key: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    enable_direct_route: bool = True
    enable_memory: bool = True


class ConfirmRequest(BaseModel):
    params_hash: str = Field(..., min_length=1)
    device_id: str = Field(..., min_length=1)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construye la aplicación FastAPI con ciclo de vida y reconciliación."""
    cfg = settings or load_settings()
    storage = Storage(cfg.db_path)
    llm = build_llm_client(cfg)
    engine = AssistantEngine(storage=storage, llm=llm, settings=cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        engine.reconcile_on_startup()
        try:
            yield
        finally:
            storage.close()

    app = FastAPI(
        title="Asistente Personal Core",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.engine = engine
    app.state.storage = storage
    app.state.settings = cfg

    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": cfg.llm_backend,
            "model": cfg.llm_model,
            "db_path": cfg.db_path,
        }

    @app.post("/v1/runs")
    def create_run(body: CreateRunRequest) -> dict[str, Any]:
        try:
            return engine.submit_request(
                user_id=body.user_id,
                device_id=body.device_id,
                client_request_key=body.client_request_key,
                text=body.text,
                enable_direct_route=body.enable_direct_route,
                enable_memory=body.enable_memory,
            )
        except IdempotencyConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/v1/runs/{run_id}")
    def get_run(
        run_id: str,
        after_event_seq: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        try:
            return engine.get_run_status(run_id, after_event_seq=after_event_seq)
        except StorageError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/v1/runs/{run_id}/events")
    async def stream_run_events(
        run_id: str,
        after_event_seq: int = Query(default=0, ge=0),
    ) -> StreamingResponse:
        try:
            engine.get_run_status(run_id, after_event_seq=after_event_seq)
        except StorageError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        async def event_generator() -> AsyncIterator[str]:
            cursor = after_event_seq
            terminal_states = {
                "completed",
                "failed",
                "cancelled",
                "awaiting_clarification",
                "pending_verification",
            }
            for _ in range(120):
                state = engine.get_run_status(run_id, after_event_seq=cursor)
                for ev in state["events"]:
                    cursor = ev["event_seq"]
                    data = json.dumps(ev, ensure_ascii=False)
                    yield f"id: {cursor}\nevent: {ev['event_type']}\ndata: {data}\n\n"
                if state["state"] in terminal_states:
                    break
                await asyncio.sleep(0.25)

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app.post("/v1/confirmations/{confirmation_id}/confirm")
    def confirm_action(confirmation_id: str, body: ConfirmRequest) -> Any:
        result = engine.confirm_action(
            confirmation_id=confirmation_id,
            params_hash=body.params_hash,
            device_id=body.device_id,
        )
        if not result["won"]:
            status_code = 404 if result["reason"] == "not_found" else 409
            return JSONResponse(status_code=status_code, content=result)
        return result

    @app.post("/v1/runs/{run_id}/cancel")
    def cancel_run(run_id: str) -> dict[str, Any]:
        try:
            return engine.cancel_run(run_id)
        except StorageError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/v1/memory/preferences")
    def list_preferences(user_id: str = Query(..., min_length=1)) -> dict[str, Any]:
        return {"items": storage.list_preferences(user_id)}

    @app.delete("/v1/memory/preferences/{pref_id}")
    def delete_preference(
        pref_id: int,
        user_id: str = Query(..., min_length=1),
    ) -> dict[str, Any]:
        deleted = storage.delete_preference(user_id=user_id, pref_id=pref_id, checkpoint=True)
        if not deleted:
            raise HTTPException(status_code=404, detail="Preferencia no encontrada")
        return {"deleted": True, "pref_id": pref_id}

    return app


app = create_app()

