"""API HTTP versionada (/v1) y eventos SSE sobre FastAPI."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .audio_tools import AudioToolError, transcribe_audio_groq
from .browser_tools import BrowserToolError, InteractiveBrowserManager, _find_browser_executable
from .config import Settings, load_settings
from .engine import AssistantEngine
from .exec_tools import _bwrap_path
from .llm import FallbackLLMClient, build_llm_client
from .sandbox import SandboxError, WorkspaceSandbox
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


class WorkspaceWriteRequest(BaseModel):
    path: str = Field(..., min_length=1)
    content: str = ""


class SpeedModeRequest(BaseModel):
    mode: str = Field(..., pattern="^(auto|fast)$")


class BrowserOpenRequest(BaseModel):
    url: str = Field(..., min_length=1)


class BrowserActionRequest(BaseModel):
    type: str = Field(..., pattern="^(click|type|key|scroll|back|reload)$")
    x: int = 0
    y: int = 0
    text: str = ""
    press_enter: bool = False
    key: str = ""
    delta_y: int = 400


WEB_DIR = Path(__file__).resolve().parent / "web"


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construye la aplicación FastAPI con ciclo de vida y reconciliación."""
    cfg = settings or load_settings()
    storage = Storage(cfg.db_path)
    llm = build_llm_client(cfg)
    sandbox = WorkspaceSandbox(cfg.workspace_dir)
    browser_manager = InteractiveBrowserManager()
    engine = AssistantEngine(
        storage=storage,
        llm=llm,
        settings=cfg,
        sandbox=sandbox,
        browser_manager=browser_manager,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        engine.reconcile_on_startup()
        try:
            yield
        finally:
            browser_manager.close()
            storage.close()

    app = FastAPI(
        title="Asistente Personal Core",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.engine = engine
    app.state.storage = storage
    app.state.settings = cfg
    app.state.sandbox = sandbox
    app.state.browser_manager = browser_manager

    @app.get("/")
    def pwa_index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", media_type="text/html; charset=utf-8")

    @app.get("/manifest.json")
    def pwa_manifest() -> FileResponse:
        return FileResponse(WEB_DIR / "manifest.json", media_type="application/manifest+json")

    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        speed_mode = (
            "fast"
            if isinstance(llm, FallbackLLMClient) and llm.prefer_fallback
            else "auto"
        )
        active_model = (
            cfg.llm_fallback_model
            if speed_mode == "fast" and cfg.llm_fallback_model
            else cfg.llm_model
        )
        return {
            "status": "ok",
            "backend": cfg.llm_backend,
            "model": cfg.llm_model,
            "fallback_model": cfg.llm_fallback_model or None,
            "active_model": active_model,
            "speed_mode": speed_mode,
            "web_search_provider": "tavily" if cfg.tavily_api_key else "wikipedia",
            "browser_js_available": bool(_find_browser_executable()),
            "sandbox_bwrap_available": bool(_bwrap_path()),
            "daily_usage": storage.get_daily_llm_usage(),
            "workspace_dir": str(sandbox.root),
            "db_path": cfg.db_path,
        }

    @app.post("/v1/settings/speed")
    def set_speed_mode(body: SpeedModeRequest) -> dict[str, Any]:
        if isinstance(llm, FallbackLLMClient):
            llm.prefer_fallback = body.mode == "fast"
        return health()

    @app.get("/v1/skills")
    def list_skills() -> dict[str, Any]:
        return {"items": engine.skills.list_skills()}

    @app.get("/v1/browser/status")
    def browser_status() -> dict[str, Any]:
        return browser_manager.status()

    @app.post("/v1/browser/open")
    def browser_open(body: BrowserOpenRequest) -> dict[str, Any]:
        try:
            return browser_manager.open_url(body.url)
        except BrowserToolError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/browser/action")
    def browser_action(body: BrowserActionRequest) -> dict[str, Any]:
        try:
            return browser_manager.act(
                body.type,
                x=body.x,
                y=body.y,
                text=body.text,
                press_enter=body.press_enter,
                key=body.key,
                delta_y=body.delta_y,
            )
        except BrowserToolError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/browser/screenshot")
    def browser_screenshot() -> Response:
        try:
            png = browser_manager.screenshot_png()
        except BrowserToolError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return Response(
            content=png,
            media_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/v1/browser/close")
    def browser_close() -> dict[str, Any]:
        return browser_manager.close()

    @app.get("/v1/workspace/files")
    def list_workspace_files() -> dict[str, Any]:
        return {"root": str(sandbox.root), "items": sandbox.list_files()}

    @app.get("/v1/workspace/files/read")
    def read_workspace_file(path: str = Query(..., min_length=1)) -> dict[str, Any]:
        try:
            return sandbox.read_file(path)
        except SandboxError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/workspace/files/download")
    def download_workspace_file(path: str = Query(..., min_length=1)) -> FileResponse:
        try:
            target = sandbox._resolve_safe(path)
        except SandboxError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"Archivo no encontrado: {path}")
        return FileResponse(target, filename=target.name)

    @app.post("/v1/workspace/files/write")
    def write_workspace_file(body: WorkspaceWriteRequest) -> dict[str, Any]:
        try:
            return sandbox.write_file(body.path, body.content)
        except SandboxError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/v1/workspace/files")
    def delete_workspace_file(path: str = Query(..., min_length=1)) -> dict[str, Any]:
        try:
            return sandbox.delete_file(path)
        except SandboxError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/runs")
    def list_runs(
        user_id: str = Query(..., min_length=1),
        limit: int = Query(default=25, ge=1, le=100),
    ) -> dict[str, Any]:
        return {"items": storage.list_recent_runs(user_id=user_id, limit=limit)}

    @app.post("/v1/audio/transcribe")
    async def transcribe_audio(file: UploadFile = File(...)) -> dict[str, Any]:
        groq_key = ""
        if "groq.com" in cfg.llm_fallback_base_url and cfg.llm_fallback_api_key:
            groq_key = cfg.llm_fallback_api_key
        elif "groq.com" in cfg.llm_base_url and cfg.llm_api_key:
            groq_key = cfg.llm_api_key
        audio_bytes = await file.read()
        try:
            text = transcribe_audio_groq(
                audio_bytes=audio_bytes,
                filename=file.filename or "audio.webm",
                content_type=file.content_type or "audio/webm",
                api_key=groq_key,
            )
            return {"text": text}
        except AudioToolError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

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

