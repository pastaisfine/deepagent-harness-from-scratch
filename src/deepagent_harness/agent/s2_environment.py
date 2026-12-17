"""Pillar 1 (Part A) — Harness-Owned Computer-Use Environment (`s2_environment.py`).

Following Tejas Kumar's core harness principle:
  "Tools don't manage the browser. The harness opens it, binds tools to the
   session, runs the loop, and closes it in `finally:` — even on error."

Implements `ComputerBrowserSession` (Playwright Chromium in Hybrid mode:
multimodal `1280x800` screenshots + `(x, y)` mouse/keyboard actions + fast DOM
X-ray helpers). Runs Playwright on a dedicated 1-worker thread so LangGraph
tool worker threads never hit greenlet thread-affinity errors.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, TypeVar

from playwright.sync_api import Browser, BrowserContext, Page, Playwright, sync_playwright

from deepagent_harness.config import DEFAULT_ARTIFACTS_DIR

T = TypeVar("T")


class ComputerSession(Protocol):
    """Shared lifecycle protocol (implemented by Browser now, Docker Desktop in Step 7)."""

    def open(self) -> None: ...
    def close(self) -> None: ...


@dataclass
class InteractiveElement:
    """An interactive DOM element along with its center `(x, y)` viewport coordinates."""

    index: int
    tag: str
    role: str
    label: str
    x: int
    y: int
    href: str = ""


@dataclass
class ScreenshotCapture:
    """Result of capturing the current 1280x800 viewport."""

    url: str
    title: str
    width: int
    height: int
    base64_png: str
    saved_path: Path | None = None


class ComputerBrowserSession:
    """Isolated Playwright browser environment owned and torn down by the harness."""

    def __init__(
        self,
        *,
        headless: bool = True,
        viewport_width: int = 1280,
        viewport_height: int = 800,
        artifacts_dir: Path | None = None,
        navigation_timeout_ms: int = 25_000,
    ) -> None:
        self.headless = headless
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self.artifacts_dir = (artifacts_dir or DEFAULT_ARTIFACTS_DIR).resolve()
        self.navigation_timeout_ms = navigation_timeout_ms

        self._executor: ThreadPoolExecutor | None = None
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._is_open = False
        self.saved_screenshots: list[Path] = []
        self.visited_urls: list[str] = []

    @property
    def is_open(self) -> bool:
        return self._is_open

    def _run_on_browser_thread(self, fn: Callable[[], T]) -> T:
        if self._executor is None:
            raise RuntimeError("ComputerBrowserSession is not open. Call session.open() first.")
        return self._executor.submit(fn).result()

    def open(self) -> None:
        """Launch isolated Chromium browser + 1280x800 viewport on a dedicated thread."""
        if self._is_open:
            return
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="playwright-session")

        def _start() -> None:
            self._playwright = sync_playwright().start()
            self._browser = self._playwright.chromium.launch(headless=self.headless)
            self._context = self._browser.new_context(
                viewport={"width": self.viewport_width, "height": self.viewport_height},
                user_agent=(
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36"
                ),
            )
            self._page = self._context.new_page()
            self._page.set_default_timeout(self.navigation_timeout_ms)

        try:
            self._executor.submit(_start).result()
            self._is_open = True
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        """Deterministically close Page, Context, Browser, Playwright, and worker thread."""
        if self._executor is not None:

            def _stop() -> None:
                for obj, method in (
                    (self._context, "close"),
                    (self._browser, "close"),
                    (self._playwright, "stop"),
                ):
                    if obj is not None:
                        try:
                            getattr(obj, method)()
                        except Exception:
                            pass
                self._page = None
                self._context = None
                self._browser = None
                self._playwright = None

            try:
                self._executor.submit(_stop).result(timeout=10)
            except Exception:
                pass
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

        self._is_open = False

    def __enter__(self) -> ComputerBrowserSession:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _require_page(self) -> Page:
        if self._page is None:
            raise RuntimeError("Browser page is not initialized.")
        return self._page

    # ------------------------------------------------------------------
    # Fast DOM Helpers ("X-Ray Glasses")
    # ------------------------------------------------------------------

    def navigate(self, url: str) -> str:
        """Open a URL and wait for DOM content to load."""

        def _op() -> str:
            page = self._require_page()
            page.goto(url, wait_until="domcontentloaded", timeout=self.navigation_timeout_ms)
            page.wait_for_timeout(400)
            final_url = page.url
            title = page.title() or "(untitled)"
            self.visited_urls.append(final_url)
            return f"Navigated to {final_url} | Title: {title}"

        return self._run_on_browser_thread(_op)

    def get_page_text(self, max_chars: int = 6000) -> str:
        """Extract visible innerText of the current page quickly without screenshots."""

        def _op() -> str:
            page = self._require_page()
            title = page.title() or "(untitled)"
            body_text: str = page.evaluate(
                "() => document.body ? document.body.innerText : ''"
            )
            cleaned = "\n".join(
                line.strip() for line in body_text.splitlines() if line.strip()
            )
            if len(cleaned) > max_chars:
                cleaned = cleaned[:max_chars] + f"\n...[truncated at {max_chars} chars]"
            return f"URL: {page.url}\nTitle: {title}\n\n{cleaned}"

        return self._run_on_browser_thread(_op)

    def list_interactive_elements(self, limit: int = 30) -> list[InteractiveElement]:
        """List visible links, buttons, and inputs with exact center (x, y) coordinates."""

        def _op() -> list[InteractiveElement]:
            page = self._require_page()
            raw_items: list[dict[str, Any]] = page.evaluate(
                """(maxItems) => {
                    const selectors = 'a[href], button, input, textarea, select, [role="button"], [onclick]';
                    const nodes = Array.from(document.querySelectorAll(selectors));
                    const results = [];
                    for (const el of nodes) {
                        if (results.length >= maxItems) break;
                        const rect = el.getBoundingClientRect();
                        if (rect.width < 4 || rect.height < 4) continue;
                        if (rect.bottom < 0 || rect.right < 0) continue;
                        if (rect.top > window.innerHeight || rect.left > window.innerWidth) continue;
                        const style = window.getComputedStyle(el);
                        if (style.visibility === 'hidden' || style.display === 'none') continue;

                        const label = (
                            el.innerText ||
                            el.getAttribute('aria-label') ||
                            el.getAttribute('placeholder') ||
                            el.getAttribute('value') ||
                            el.getAttribute('title') ||
                            ''
                        ).replace(/\\s+/g, ' ').trim().slice(0, 80);

                        results.push({
                            tag: el.tagName.toLowerCase(),
                            role: el.getAttribute('role') || el.getAttribute('type') || '',
                            label: label || '(unlabeled)',
                            x: Math.round(rect.left + rect.width / 2),
                            y: Math.round(rect.top + rect.height / 2),
                            href: el.getAttribute('href') || '',
                        });
                    }
                    return results;
                }""",
                limit,
            )
            return [
                InteractiveElement(
                    index=idx + 1,
                    tag=item["tag"],
                    role=item["role"],
                    label=item["label"],
                    x=int(item["x"]),
                    y=int(item["y"]),
                    href=item["href"],
                )
                for idx, item in enumerate(raw_items)
            ]

        return self._run_on_browser_thread(_op)

    # ------------------------------------------------------------------
    # Visual Computer-Use Actions ("Eyes & Finger")
    # ------------------------------------------------------------------

    def screenshot(self, save_as: str | None = None) -> ScreenshotCapture:
        """Capture a 1280x800 PNG viewport screenshot (optionally saving to /artifacts/)."""

        def _op() -> ScreenshotCapture:
            page = self._require_page()
            png_bytes = page.screenshot(type="png", full_page=False)
            saved_path: Path | None = None

            if save_as:
                clean_name = Path(save_as).name
                if not clean_name.lower().endswith(".png"):
                    clean_name += ".png"
                saved_path = self.artifacts_dir / clean_name
                saved_path.write_bytes(png_bytes)
                self.saved_screenshots.append(saved_path)

            return ScreenshotCapture(
                url=page.url,
                title=page.title() or "(untitled)",
                width=self.viewport_width,
                height=self.viewport_height,
                base64_png=base64.b64encode(png_bytes).decode("ascii"),
                saved_path=saved_path,
            )

        return self._run_on_browser_thread(_op)

    def click_at(self, x: int, y: int) -> str:
        """Move virtual mouse to `(x, y)` viewport pixels and left-click."""

        def _op() -> str:
            page = self._require_page()
            hit_desc: str = page.evaluate(
                """([cx, cy]) => {
                    const el = document.elementFromPoint(cx, cy);
                    if (!el) return 'none';
                    const txt = (el.innerText || el.getAttribute('aria-label') || '').trim().slice(0, 60);
                    return `<${el.tagName.toLowerCase()}> "${txt}"`;
                }""",
                [x, y],
            )
            page.mouse.click(x, y)
            try:
                page.wait_for_load_state("domcontentloaded", timeout=4_000)
            except Exception:
                pass
            page.wait_for_timeout(350)
            if page.url and (not self.visited_urls or self.visited_urls[-1] != page.url):
                self.visited_urls.append(page.url)
            return f"Clicked ({x}, {y}) on {hit_desc} -> now at {page.url} | Title: {page.title()}"

        return self._run_on_browser_thread(_op)

    def type_text(self, text: str, press_enter: bool = False) -> str:
        """Type text into whichever browser element currently has focus."""

        def _op() -> str:
            page = self._require_page()
            page.keyboard.type(text, delay=15)
            if press_enter:
                page.keyboard.press("Enter")
                try:
                    page.wait_for_load_state("domcontentloaded", timeout=5_000)
                except Exception:
                    pass
                page.wait_for_timeout(350)
            return f"Typed {len(text)} chars (press_enter={press_enter}) -> now at {page.url}"

        return self._run_on_browser_thread(_op)

    def press_key(self, key: str) -> str:
        """Press a keyboard key or shortcut (e.g. 'Enter', 'Escape', 'Tab', 'PageDown')."""

        def _op() -> str:
            page = self._require_page()
            page.keyboard.press(key)
            page.wait_for_timeout(250)
            return f"Pressed key '{key}' -> now at {page.url}"

        return self._run_on_browser_thread(_op)

    def scroll(self, delta_y: int = 500) -> str:
        """Scroll the viewport vertically (`delta_y > 0` down, `delta_y < 0` up)."""

        def _op() -> str:
            page = self._require_page()
            page.mouse.wheel(0, delta_y)
            page.wait_for_timeout(250)
            pos: dict[str, int] = page.evaluate(
                "() => ({ y: Math.round(window.scrollY), h: Math.round(document.documentElement.scrollHeight) })"
            )
            return f"Scrolled by {delta_y}px -> scrollY={pos['y']} / totalHeight={pos['h']}"

        return self._run_on_browser_thread(_op)
