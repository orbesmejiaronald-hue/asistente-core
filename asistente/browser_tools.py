"""Navegador real con JavaScript bajo demanda usando Playwright y Chrome del sistema."""

from __future__ import annotations

import queue
import re
import shutil
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

from .sandbox import WorkspaceSandbox
from .web_tools import WebToolError, _validate_public_url


class BrowserToolError(RuntimeError):
    """Error al lanzar, navegar o validar seguridad en el navegador Playwright."""


_CANDIDATE_BROWSERS = (
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/usr/bin/brave-browser",
    "google-chrome",
    "chromium",
    "chromium-browser",
    "brave-browser",
)

_CAPTCHA_VISIBLE_MARKERS = (
    "verify you are human",
    "checking your browser",
    "just a moment...",
    "attention required! | cloudflare",
    "please complete the security check",
)

_CAPTCHA_WIDGET_MARKERS = (
    'class="cf-turnstile"',
    'id="cf-challenge-running"',
    'class="g-recaptcha"',
    'class="h-captcha"',
)


def _has_captcha_gate(title: str, body_text: str, html: str) -> bool:
    """Detecta retos reales de verificación humana evitando falsos positivos en scripts."""
    visible = f"{title}\n{body_text}".lower()
    if any(m in visible for m in _CAPTCHA_VISIBLE_MARKERS):
        return True
    html_lower = (html or "").lower()
    return any(m in html_lower for m in _CAPTCHA_WIDGET_MARKERS)


def _find_browser_executable() -> str | None:
    """Localiza un navegador Chromium/Chrome instalado en el sistema."""
    for candidate in _CANDIDATE_BROWSERS:
        p = Path(candidate)
        if p.is_absolute() and p.is_file():
            return str(p)
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    return None


def _normalize_url(url: str) -> str:
    raw = url.strip()
    if raw and "://" not in raw and not raw.lower().startswith("file:"):
        return f"https://{raw}"
    return raw


def _save_screenshot_file(sandbox: WorkspaceSandbox, final_url: str, png_bytes: bytes) -> tuple[str, str]:
    parsed = urllib.parse.urlparse(final_url)
    slug = re.sub(r"[^a-z0-9]+", "_", (parsed.hostname or "pagina").lower()).strip("_") or "pagina"
    ts = int(time.time())
    rel_path = f"screenshots/{slug}_{ts}.png"
    target = sandbox._resolve_safe(rel_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(png_bytes)
    rel = target.relative_to(sandbox.root).as_posix()
    return rel, f"/v1/workspace/files/download?path={urllib.parse.quote(rel)}"


def browse_js_page(
    url: str,
    sandbox: WorkspaceSandbox,
    *,
    take_screenshot: bool = False,
    max_chars: int = 4000,
    timeout_ms: int = 20000,
) -> dict[str, Any]:
    """Abre una URL pública en Chrome headless real (ejecutando JavaScript) y la cierra al terminar."""
    try:
        safe_url = _validate_public_url(_normalize_url(url))
    except WebToolError as exc:
        raise BrowserToolError(str(exc)) from exc

    exe = _find_browser_executable()
    if not exe:
        raise BrowserToolError(
            "No se encontró google-chrome, chromium ni brave-browser en el sistema."
        )

    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:
        raise BrowserToolError(f"Playwright no está disponible: {exc}") from exc

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            executable_path=exe,
            args=["--disable-gpu", "--disable-dev-shm-usage"],
        )
        try:
            context = browser.new_context(viewport={"width": 1280, "height": 800})
            page = context.new_page()
            page.goto(safe_url, wait_until="domcontentloaded", timeout=timeout_ms)
            page.wait_for_timeout(1200)

            final_url = page.url or safe_url
            try:
                _validate_public_url(final_url)
            except WebToolError as exc:
                raise BrowserToolError(f"Redirección bloqueada: {exc}") from exc

            title = (page.title() or final_url).strip()
            html_raw = page.content() or ""
            body_text = (page.inner_text("body") or "").strip()
            if _has_captcha_gate(title, body_text, html_raw):
                raise BrowserToolError(
                    "La página requiere verificación humana/CAPTCHA; operación detenida."
                )

            lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in body_text.splitlines()]
            compact = "\n".join(ln for ln in lines if ln)
            truncated = len(compact) > max_chars

            screenshot_rel: str | None = None
            download_url: str | None = None
            if take_screenshot:
                parsed = urllib.parse.urlparse(final_url)
                slug = re.sub(r"[^a-z0-9]+", "_", (parsed.hostname or "pagina").lower()).strip("_") or "pagina"
                ts = int(time.time())
                rel_path = f"screenshots/{slug}_{ts}.png"
                target = sandbox._resolve_safe(rel_path)
                target.parent.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=str(target), full_page=False)
                screenshot_rel = target.relative_to(sandbox.root).as_posix()
                download_url = f"/v1/workspace/files/download?path={urllib.parse.quote(screenshot_rel)}"

            return {
                "url": final_url,
                "title": title,
                "text": compact[:max_chars],
                "truncated": truncated,
                "screenshot_path": screenshot_rel,
                "download_url": download_url,
            }
        except BrowserToolError:
            raise
        except Exception as exc:
            raise BrowserToolError(f"Error al navegar en {safe_url}: {exc}") from exc
        finally:
            browser.close()


class InteractiveBrowserManager:
    """Sesión interactiva de Chrome/Playwright bajo demanda en hilo dedicado."""

    VIEWPORT_WIDTH = 1280
    VIEWPORT_HEIGHT = 800

    def __init__(self, idle_timeout_seconds: float = 300.0) -> None:
        self.idle_timeout_seconds = max(30.0, idle_timeout_seconds)
        self._lock = threading.Lock()
        self._queue: queue.Queue[tuple[str, dict[str, Any], threading.Event, dict[str, Any]] | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._active = False
        self._url = ""
        self._title = ""
        self._last_activity = 0.0

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._queue = queue.Queue()
            self._thread = threading.Thread(target=self._worker_loop, daemon=True)
            self._thread.start()

    def _worker_loop(self) -> None:
        pw_cm = None
        pw = None
        browser = None
        page = None

        def _close_browser() -> None:
            nonlocal pw_cm, pw, browser, page
            page = None
            if browser is not None:
                try:
                    browser.close()
                except Exception:
                    pass
                browser = None
            if pw_cm is not None:
                try:
                    pw_cm.__exit__(None, None, None)
                except Exception:
                    pass
                pw_cm = None
                pw = None
            self._active = False
            self._url = ""
            self._title = ""

        def _ensure_page() -> Any:
            nonlocal pw_cm, pw, browser, page
            if page is not None and browser is not None:
                return page
            exe = _find_browser_executable()
            if not exe:
                raise BrowserToolError(
                    "No se encontró google-chrome, chromium ni brave-browser en el sistema."
                )
            from playwright.sync_api import sync_playwright

            pw_cm = sync_playwright()
            pw = pw_cm.__enter__()
            browser = pw.chromium.launch(
                headless=True,
                executable_path=exe,
                args=["--disable-gpu", "--disable-dev-shm-usage"],
            )
            context = browser.new_context(
                viewport={"width": self.VIEWPORT_WIDTH, "height": self.VIEWPORT_HEIGHT}
            )
            page = context.new_page()
            return page

        while True:
            try:
                item = self._queue.get(timeout=10.0)
            except queue.Empty:
                if self._active and (time.time() - self._last_activity) > self.idle_timeout_seconds:
                    _close_browser()
                continue

            if item is None:
                _close_browser()
                break

            cmd, kwargs, ev, box = item
            if cmd == "_shutdown":
                _close_browser()
                box["value"] = {"active": False}
                ev.set()
                break

            try:
                if cmd == "close":
                    _close_browser()
                    box["value"] = self.status()
                elif cmd == "open":
                    safe_url = _validate_public_url(str(kwargs["url"]))
                    p = _ensure_page()
                    p.goto(safe_url, wait_until="domcontentloaded", timeout=20000)
                    p.wait_for_timeout(700)
                    final_url = p.url or safe_url
                    _validate_public_url(final_url)
                    page_title = (p.title() or final_url).strip()
                    html_raw = p.content() or ""
                    body_text = (p.inner_text("body") or "").strip()
                    if _has_captcha_gate(page_title, body_text, html_raw):
                        raise BrowserToolError(
                            "La página requiere verificación humana/CAPTCHA; operación detenida."
                        )
                    self._active = True
                    self._url = final_url
                    self._title = page_title
                    self._last_activity = time.time()
                    out = self.status()
                    if kwargs.get("include_text"):
                        max_c = int(kwargs.get("max_chars", 3500))
                        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in body_text.splitlines()]
                        compact = "\n".join(ln for ln in lines if ln)
                        out["text"] = compact[:max_c]
                        out["truncated"] = len(compact) > max_c
                    sb = kwargs.get("screenshot_sandbox")
                    if sb is not None:
                        png_bytes = p.screenshot(type="png", full_page=False)
                        rel, dl_url = _save_screenshot_file(sb, final_url, png_bytes)
                        out["screenshot_path"] = rel
                        out["download_url"] = dl_url
                    box["value"] = out
                elif cmd == "action":
                    if not self._active or page is None:
                        raise BrowserToolError("No hay una sesión de navegador abierta.")
                    act_type = str(kwargs["action_type"])
                    if act_type == "click":
                        x = max(0, min(int(kwargs.get("x", 0)), self.VIEWPORT_WIDTH))
                        y = max(0, min(int(kwargs.get("y", 0)), self.VIEWPORT_HEIGHT))
                        page.mouse.click(x, y)
                    elif act_type == "type":
                        txt = str(kwargs.get("text", ""))
                        if txt:
                            page.keyboard.type(txt)
                        if kwargs.get("press_enter"):
                            page.keyboard.press("Enter")
                    elif act_type == "key":
                        key_name = str(kwargs.get("key", "")).strip()
                        if key_name:
                            page.keyboard.press(key_name)
                    elif act_type == "scroll":
                        delta_y = int(kwargs.get("delta_y", 400))
                        page.mouse.wheel(0, delta_y)
                    elif act_type == "back":
                        page.go_back(wait_until="domcontentloaded", timeout=15000)
                    elif act_type == "reload":
                        page.reload(wait_until="domcontentloaded", timeout=15000)
                    else:
                        raise BrowserToolError(f"Acción no soportada: {act_type}")
                    page.wait_for_timeout(450)
                    final_url = page.url or self._url
                    _validate_public_url(final_url)
                    self._url = final_url
                    self._title = (page.title() or final_url).strip()
                    self._last_activity = time.time()
                    box["value"] = self.status()
                elif cmd == "screenshot":
                    if not self._active or page is None:
                        raise BrowserToolError("No hay una sesión de navegador abierta.")
                    self._last_activity = time.time()
                    box["value"] = page.screenshot(type="png", full_page=False)
                else:
                    raise BrowserToolError(f"Comando interno desconocido: {cmd}")
            except BrowserToolError as exc:
                box["error"] = exc
            except WebToolError as exc:
                box["error"] = BrowserToolError(str(exc))
            except Exception as exc:
                box["error"] = BrowserToolError(f"Error en navegador interactivo: {exc}")
            finally:
                ev.set()

    def _call(self, cmd: str, timeout: float = 30.0, **kwargs: Any) -> Any:
        self._ensure_worker()
        ev = threading.Event()
        box: dict[str, Any] = {}
        self._queue.put((cmd, kwargs, ev, box))
        if not ev.wait(timeout=timeout):
            raise BrowserToolError("Tiempo de espera agotado en el navegador interactivo.")
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def status(self) -> dict[str, Any]:
        return {
            "active": self._active,
            "url": self._url,
            "title": self._title,
            "viewport": {"width": self.VIEWPORT_WIDTH, "height": self.VIEWPORT_HEIGHT},
            "available": bool(_find_browser_executable()),
        }

    def open_url(
        self,
        url: str,
        *,
        include_text: bool = False,
        max_chars: int = 3500,
        screenshot_sandbox: WorkspaceSandbox | None = None,
    ) -> dict[str, Any]:
        norm = _normalize_url(url)
        try:
            _validate_public_url(norm)
        except WebToolError as exc:
            raise BrowserToolError(str(exc)) from exc
        return self._call(
            "open",
            url=norm,
            include_text=include_text,
            max_chars=max_chars,
            screenshot_sandbox=screenshot_sandbox,
        )

    def act(self, action_type: str, **kwargs: Any) -> dict[str, Any]:
        return self._call("action", action_type=action_type, **kwargs)

    def screenshot_png(self) -> bytes:
        return self._call("screenshot")

    def close(self) -> dict[str, Any]:
        with self._lock:
            th = self._thread
        if th is None or not th.is_alive():
            self._active = False
            self._url = ""
            self._title = ""
            return self.status()
        ev = threading.Event()
        box: dict[str, Any] = {}
        self._queue.put(("_shutdown", {}, ev, box))
        ev.wait(timeout=5.0)
        th.join(timeout=3.0)
        return self.status()

