"""Pillar 3 (Part B) — Subagents, Memory & Context Compaction (`s5_subagents.py`).

Implements the remaining layers of Context Engineering:
  1. Two isolated subagents (`web-researcher` + `browser-operator`) so neither
     raw scraped HTML nor heavy base64 PNG screenshots enter the Main
     Coordinator's context window.
  2. `MemoryMiddleware` loading `AGENTS.md` into the static top prompt prefix
     (maximizing Gemini Implicit Prefix Cache hits across iterations).
  3. `SummarizationMiddleware` + `compact_conversation` tool to compact long
     runs while archiving raw transcripts into `StateBackend` RAM.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from deepagents.backends import BackendProtocol, FilesystemBackend
from deepagents.middleware.memory import MemoryMiddleware
from deepagents.middleware.subagents import SubAgent
from deepagents.middleware.summarization import (
    SummarizationMiddleware,
    create_summarization_tool_middleware,
)
from langchain.agents.middleware import TodoListMiddleware
from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.language_models.chat_models import BaseChatModel

from deepagent_harness.agent.s1_model import build_gemini_model
from deepagent_harness.agent.s2_environment import ComputerBrowserSession
from deepagent_harness.agent.s3_tools import create_browser_tools, create_research_tools
from deepagent_harness.agent.s6_guardrails import (
    GuardrailViolation,
    SharedPipelineBudget,
    build_subagent_guardrails,
)
from deepagent_harness.config import PROJECT_ROOT, HarnessConfig, load_config


def build_subagents(
    session: ComputerBrowserSession,
    config: HarnessConfig | None = None,
    *,
    hitl_enabled: bool = False,
    pipeline_budget: SharedPipelineBudget | None = None,
    allow_data_urls: bool = False,
    blocked_domains: set[str] | None = None,
    violations_sink: list[GuardrailViolation] | None = None,
    researcher_model: BaseChatModel | None = None,
    browser_model: BaseChatModel | None = None,
) -> list[SubAgent]:
    """Create the two specialized subagents (`web-researcher` & `browser-operator`).

    Why two separate subagents:
    - `web-researcher` runs on `thinking_level="low"` with stateless HTTP tools
      (`web_search`, `read_webpage_markdown`), so the Coordinator can safely run
      2–3 `web-researcher` tasks in parallel without browser tab collisions.
    - `browser-operator` runs on `thinking_level="medium"` and exclusively owns
      the stateful Playwright `session`. Heavy `1280x800` base64 PNG screenshots
      live and die inside `browser-operator`'s isolated chat window!
    """
    cfg = config or load_config()
    r_model = researcher_model or build_gemini_model(role="researcher", config=cfg)
    b_model = browser_model or build_gemini_model(role="browser", config=cfg)

    web_researcher: SubAgent = {
        "name": "web-researcher",
        "description": (
            "Fast stateless web researcher. Delegate web searches (`web_search`) "
            "and reading documentation, articles, PyPI/GitHub pages (`read_webpage_markdown`) "
            "to this subagent. Safe to call multiple times in parallel for independent topics."
        ),
        "model": r_model,
        "tools": create_research_tools(),
        "middleware": build_subagent_guardrails(
            "researcher",
            cfg,
            pipeline_budget=pipeline_budget,
            allow_data_urls=allow_data_urls,
            blocked_domains=blocked_domains,
            violations_sink=violations_sink,
        ),
        "system_prompt": (
            "You are `web-researcher`, a fast technical research subagent.\n"
            "- Be concise and call-efficient: run at most 1–2 targeted `web_search` queries, "
            "then call `read_webpage_markdown` on the most authoritative URL directly. "
            "Once you have verified the answer from an authoritative page, STOP searching and return immediately.\n"
            "- When gathering rich notes, you may save structured findings to `/scratch/<topic>.md` "
            "(shared RAM whiteboard) and mention that path in your reply.\n"
            "- Return a concise, factual summary with exact `https://...` source URLs for every claim. "
            "Never invent facts or URLs."
        ),
    }

    browser_operator: SubAgent = {
        "name": "browser-operator",
        "description": (
            "Stateful Hybrid Browser Computer-Use specialist (`1280x800` Chromium). "
            "Delegate opening live websites, reading JS-rendered UIs, clicking `(x, y)` "
            "coordinates, typing into inputs, and saving visual proof PNG screenshots "
            "to `/artifacts/<name>.png`. Invoke at most ONE `browser-operator` task at a time."
        ),
        "model": b_model,
        "tools": create_browser_tools(session),
        "middleware": build_subagent_guardrails(
            "browser",
            cfg,
            pipeline_budget=pipeline_budget,
            allow_data_urls=allow_data_urls,
            blocked_domains=blocked_domains,
            violations_sink=violations_sink,
        ),
        "system_prompt": (
            "You are `browser-operator`, a Hybrid Computer-Use subagent controlling a "
            f"`{cfg.viewport_width}x{cfg.viewport_height}` Chromium browser.\n"
            "- Hybrid workflow:\n"
            "  1. Navigate with `browser_navigate(url)`.\n"
            "  2. Use fast DOM X-Ray (`browser_get_page_text`, `browser_list_elements`) to "
            "read text and get exact `(x, y)` element centers quickly.\n"
            "  3. Use `browser_screenshot(save_as=...)` to inspect visual layout or save "
            "requested proof PNGs directly into `/artifacts/`.\n"
            "  4. Use `browser_click_at(x, y)`, `browser_type_text`, `browser_press_key`, "
            "and `browser_scroll` for navigation/inspection. Use `browser_submit_or_confirm` "
            "ONLY when submitting forms or triggering state-changing actions.\n"
            "- Return a concise summary of what you observed, exact URLs visited, and any "
            "`/artifacts/<name>.png` proof files saved."
        ),
    }

    if hitl_enabled:
        browser_operator["interrupt_on"] = {"browser_submit_or_confirm": True}

    return [web_researcher, browser_operator]


def build_context_middleware(
    model: BaseChatModel,
    backend: BackendProtocol,
    project_root: Path | None = None,
    *,
    compaction_trigger_tokens: int = 80_000,
    keep_recent_messages: int = 8,
) -> list[AgentMiddleware[Any, Any, Any]]:
    """Assemble context management middlewares for the Main Coordinator.

    Includes:
    1. `TodoListMiddleware`: `write_todos` checklist tool.
    2. `SummarizationMiddleware`: auto-compacts older messages when input tokens
       cross `compaction_trigger_tokens`, offloading raw history into `backend`
       (`StateBackend` RAM) so exact details remain retrievable via `read_file`.
    3. `SummarizationToolMiddleware`: exposes `compact_conversation` so the agent
       can proactively compact after finishing a heavy research phase.
    4. `MemoryMiddleware`: reads `AGENTS.md` from `project_root` via a dedicated
       read-only-scoped `FilesystemBackend` (without exposing `project_root` to
       the agent's `write_file`/`delete` tools!) and injects it into the static
       system-prompt prefix for Gemini Implicit Prefix Caching.
    """
    root = (project_root or PROJECT_ROOT).resolve()
    middlewares: list[AgentMiddleware[Any, Any, Any]] = [
        TodoListMiddleware(),
        SummarizationMiddleware(
            model=model,
            backend=backend,
            trigger=("tokens", compaction_trigger_tokens),
            keep=("messages", keep_recent_messages),
        ),
        create_summarization_tool_middleware(model, backend),
    ]

    agents_md = root / "AGENTS.md"
    if agents_md.exists():
        memory_fs = FilesystemBackend(root_dir=root, virtual_mode=True)
        middlewares.append(
            MemoryMiddleware(
                backend=memory_fs,
                sources=["/AGENTS.md"],
                # Safe across providers: only attaches Anthropic tags on Claude;
                # on Gemini, static placement in system prompt enables implicit cache.
                add_cache_control=False,
            )
        )

    return middlewares
