"""Pillar 1 (Part B) — Domain Tool Registry (`s3_tools.py`).

Provides two separate tool factories so Step 3's specialized subagents can
isolate responsibilities cleanly:
  1. `create_research_tools()` -> Stateless fast web search (`ddgs`) & clean
     Markdown article extraction (`httpx` + `trafilatura`).
  2. `create_browser_tools(session)` -> Hybrid Playwright Computer-Use tools
     bound to a harness-owned `ComputerBrowserSession` (never globals!).
"""

from __future__ import annotations

import html
import re
from typing import Any

import httpx
import trafilatura
from ddgs import DDGS
from langchain_core.tools import BaseTool, tool

from deepagent_harness.agent.s2_environment import ComputerBrowserSession

_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}


def _fallback_strip_html(raw_html: str) -> str:
    """Fallback plain-text extractor for minimal pages where trafilatura returns None."""
    no_scripts = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.S | re.I)
    no_tags = re.sub(r"<[^>]+>", " ", no_scripts)
    unescaped = html.unescape(no_tags)
    return re.sub(r"\s+", " ", unescaped).strip()


# ======================================================================
# 1. Stateless Fast Web Research Tools (used by `web-researcher`)
# ======================================================================


def create_research_tools() -> list[BaseTool]:
    """Create stateless DuckDuckGo search and Markdown webpage reader tools."""

    @tool
    def web_search(query: str, max_results: int = 5) -> str:
        """Search the live web using DuckDuckGo and return titles, URLs, and snippets.

        Args:
            query: Clear search query (e.g. 'LangGraph deepagents python release').
            max_results: Number of search results to return (1 to 10).
        """
        capped = max(1, min(int(max_results), 10))
        try:
            rows = DDGS().text(query, max_results=capped)
        except Exception as exc:
            return f"Search error for '{query}': {exc}"

        if not rows:
            return f"No search results found for '{query}'."

        lines: list[str] = [f"Search results for: {query}\n"]
        for idx, row in enumerate(rows, start=1):
            title = row.get("title") or "(untitled)"
            href = row.get("href") or ""
            body = (row.get("body") or "").strip()
            lines.append(f"[{idx}] {title}\n    URL: {href}\n    Snippet: {body}")
        return "\n\n".join(lines)

    @tool
    def read_webpage_markdown(url: str, max_chars: int = 8000) -> str:
        """Fetch a web URL over HTTP and extract clean, readable Markdown text.

        Fast and lightweight (no browser tab needed). For JavaScript-heavy apps
        or visual proof screenshots, use the browser computer-use tools instead.

        Args:
            url: Full https:// or http:// URL to read.
            max_chars: Maximum characters to return (truncates long articles cleanly).
        """
        capped = max(500, min(int(max_chars), 25_000))
        try:
            with httpx.Client(
                headers=_DEFAULT_HEADERS,
                follow_redirects=True,
                timeout=15.0,
            ) as client:
                resp = client.get(url)
                resp.raise_for_status()
                final_url = str(resp.url)
                raw_text = resp.text
        except Exception as exc:
            return f"Failed to fetch {url}: {exc}"

        extracted = trafilatura.extract(
            raw_text,
            url=final_url,
            output_format="markdown",
            include_links=True,
            include_tables=True,
        )
        content = extracted if extracted else _fallback_strip_html(raw_text)
        if not content:
            return f"Fetched {final_url}, but no readable text could be extracted (page may require JS browser)."

        if len(content) > capped:
            content = content[:capped] + f"\n\n...[truncated at {capped} chars]"
        return f"Source URL: {final_url}\n\n{content}"

    return [web_search, read_webpage_markdown]


# ======================================================================
# 2. Session-Bound Hybrid Browser Computer-Use Tools (`browser-operator`)
# ======================================================================


def create_browser_tools(session: ComputerBrowserSession) -> list[BaseTool]:
    """Bind Hybrid Computer-Use tools (DOM X-Ray + Visual Screenshot/x,y) to `session`."""

    @tool
    def browser_navigate(url: str) -> str:
        """Open a URL in the isolated Chromium browser session (`1280x800` viewport)."""
        try:
            return session.navigate(url)
        except Exception as exc:
            return f"Navigation error for {url}: {exc}"

    @tool
    def browser_get_page_text(max_chars: int = 6000) -> str:
        """Fast DOM X-Ray: read visible text on the current browser page without taking a screenshot."""
        capped = max(500, min(int(max_chars), 20_000))
        try:
            return session.get_page_text(max_chars=capped)
        except Exception as exc:
            return f"Error reading page text: {exc}"

    @tool
    def browser_list_elements(limit: int = 25) -> str:
        """Fast DOM X-Ray: list visible buttons, links, and inputs with their exact center `(x, y)` pixel coordinates."""
        capped = max(1, min(int(limit), 60))
        try:
            elements = session.list_interactive_elements(limit=capped)
        except Exception as exc:
            return f"Error listing interactive elements: {exc}"

        if not elements:
            return "No visible interactive elements found in current viewport."

        lines = [f"Visible interactive elements ({len(elements)} shown, viewport {session.viewport_width}x{session.viewport_height}):"]
        for el in elements:
            role_note = f" [{el.role}]" if el.role else ""
            href_note = f" -> {el.href[:70]}" if el.href else ""
            lines.append(
                f"  [#{el.index}] <{el.tag}>{role_note} \"{el.label}\" at (x={el.x}, y={el.y}){href_note}"
            )
        return "\n".join(lines)

    @tool
    def browser_screenshot(save_as: str = "") -> list[dict[str, Any]] | str:
        """Visual Computer-Use: capture a `1280x800` PNG screenshot of the browser so you can visually inspect layout & coordinates.

        Args:
            save_as: Optional filename (e.g. 'hn_top.png') to also save a permanent
                visual proof PNG into `/artifacts/` on real disk. Leave empty for
                temporary visual inspection only.
        """
        try:
            cap = session.screenshot(save_as=save_as.strip() or None)
        except Exception as exc:
            return f"Screenshot error: {exc}"

        saved_note = (
            f" | Saved proof PNG to /artifacts/{cap.saved_path.name}"
            if cap.saved_path
            else ""
        )
        summary = (
            f"Captured {cap.width}x{cap.height} screenshot of {cap.url} "
            f"(Title: {cap.title}){saved_note}"
        )
        return [
            {"type": "text", "text": summary},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{cap.base64_png}"},
            },
        ]

    @tool
    def browser_click_at(x: int, y: int) -> str:
        """Visual Computer-Use: move cursor to `(x, y)` pixels in the `1280x800` viewport and left-click (for read/navigation actions)."""
        try:
            return session.click_at(int(x), int(y))
        except Exception as exc:
            return f"Click error at ({x}, {y}): {exc}"

    @tool
    def browser_type_text(text: str, press_enter: bool = False) -> str:
        """Type text on the keyboard into the currently focused browser input (click an input first!)."""
        try:
            return session.type_text(text, press_enter=press_enter)
        except Exception as exc:
            return f"Typing error: {exc}"

    @tool
    def browser_press_key(key: str) -> str:
        """Press a keyboard key in the browser (e.g. 'Enter', 'Escape', 'Tab', 'PageDown', 'ArrowDown')."""
        try:
            return session.press_key(key)
        except Exception as exc:
            return f"Key press error for '{key}': {exc}"

    @tool
    def browser_scroll(delta_y: int = 500) -> str:
        """Scroll the browser viewport vertically (`delta_y > 0` scrolls down, `delta_y < 0` scrolls up)."""
        try:
            return session.scroll(int(delta_y))
        except Exception as exc:
            return f"Scroll error: {exc}"

    @tool
    def browser_submit_or_confirm(x: int, y: int, action_summary: str) -> str:
        """State-changing click (form submit, login, post, purchase, confirmation).

        Use this tool instead of `browser_click_at` whenever clicking `(x, y)` submits
        data or triggers a side effect. (Gated by human-in-the-loop `[y/N]` approval in Step 4.)

        Args:
            x: Horizontal pixel coordinate (0..1280).
            y: Vertical pixel coordinate (0..800).
            action_summary: Clear 1-sentence description of what will be submitted.
        """
        try:
            click_res = session.click_at(int(x), int(y))
            return f"[Confirmed action: {action_summary}] {click_res}"
        except Exception as exc:
            return f"Submit click error at ({x}, {y}): {exc}"

    return [
        browser_navigate,
        browser_get_page_text,
        browser_list_elements,
        browser_screenshot,
        browser_click_at,
        browser_type_text,
        browser_press_key,
        browser_scroll,
        browser_submit_or_confirm,
    ]
