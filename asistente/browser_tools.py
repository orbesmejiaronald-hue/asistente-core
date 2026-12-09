"""Navegador real con JavaScript bajo demanda usando Playwright y Chrome del sistema."""

from __future__ import annotations

import re
import shutil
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

_CAPTCHA_MARKERS = (
    "verify you are human",
    "cloudflare turnstile",
    "g-recaptcha",
    "hcaptcha",
)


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
        safe_url = _validate_public_url(url)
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
            html_lower = (page.content() or "").lower()
            body_text = (page.inner_text("body") or "").strip()
            combined_lower = html_lower + "\n" + body_text.lower()
            if any(marker in combined_lower for marker in _CAPTCHA_MARKERS):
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

