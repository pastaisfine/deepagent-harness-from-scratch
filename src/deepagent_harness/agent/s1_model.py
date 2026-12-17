"""Pillar 2 — Model Factory (`s1_model.py`).

Configures Gemini 3.5 Flash-Lite via Google AI Studio with role-specific
`thinking_level` budgets and extracts token + implicit prefix-cache metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from deepagent_harness.config import HarnessConfig, ThinkingLevel, load_config

AgentRole = Literal["coordinator", "browser", "researcher"]


@dataclass
class TokenUsageStats:
    """Tracks input, output, reasoning, and Gemini implicit prefix-cached tokens."""

    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0

    def add(self, other: TokenUsageStats) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cached_tokens += other.cached_tokens
        self.reasoning_tokens += other.reasoning_tokens


def thinking_for_role(role: AgentRole, config: HarnessConfig) -> ThinkingLevel:
    """Return the configured Gemini thinking level for a specific agent role."""
    if role == "coordinator":
        return config.coordinator_thinking
    if role == "browser":
        return config.browser_thinking
    return config.researcher_thinking


def build_gemini_model(
    role: AgentRole = "coordinator",
    config: HarnessConfig | None = None,
    timeout: float = 45.0,
    max_retries: int = 2,
) -> ChatGoogleGenerativeAI:
    """Create a `ChatGoogleGenerativeAI` instance for `gemini-3.5-flash-lite`.

    Why per-role `thinking_level` matters:
    - `gemini-3.5-flash-lite` defaults to `minimal` thinking for raw speed.
    - Giving the main coordinator and browser-operator `medium` thinking improves
      multi-step planning (`write_todos`) and visual coordinate reasoning.
    - Keeping `web-researcher` on `low` thinking makes text extraction fast and cheap.

    Note on Sampling & Timeouts:
    - Gemini 3.5 thinking models use fixed sampling defaults (custom `temperature`
      is ignored with a warning, so we omit it).
    - Always enforce explicit `timeout` + `max_retries` so a stalled HTTP socket
      never freezes the harness loop silently.

    Note on Prompt Caching:
    - Unlike Claude's manual `cache_control: {"type": "ephemeral"}`, Gemini 3.5
      performs Implicit Context Caching automatically whenever request prefixes
      (system instructions + tool schemas + prior turns) match across turns.
    """
    cfg = config or load_config()
    if not cfg.has_api_key:
        raise RuntimeError(
            "Missing GEMINI_API_KEY! Copy `.env.example` to `.env` inside "
            "`deepagent-harness/` and set your Google AI Studio key."
        )

    level = thinking_for_role(role, cfg)
    return ChatGoogleGenerativeAI(
        model=cfg.model_name,
        google_api_key=cfg.gemini_api_key,
        thinking_level=level,
        timeout=timeout,
        max_retries=max_retries,
    )


def extract_token_usage(message: BaseMessage) -> TokenUsageStats:
    """Extract token counts (including Gemini implicit cache hits) from an AIMessage."""
    if not isinstance(message, AIMessage) or not message.usage_metadata:
        return TokenUsageStats()

    meta: dict[str, Any] = dict(message.usage_metadata)
    in_details: dict[str, Any] = meta.get("input_token_details") or {}
    out_details: dict[str, Any] = meta.get("output_token_details") or {}

    return TokenUsageStats(
        input_tokens=int(meta.get("input_tokens") or 0),
        output_tokens=int(meta.get("output_tokens") or 0),
        cached_tokens=int(in_details.get("cache_read") or 0),
        reasoning_tokens=int(out_details.get("reasoning") or 0),
    )
