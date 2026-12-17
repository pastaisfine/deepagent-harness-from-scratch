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


def model_for_role(role: AgentRole, config: HarnessConfig) -> str:
    """Return the configured model ID for a specific agent role."""
    return config.model_for_role(role)


def normalize_thinking_level(model_name: str, level: ThinkingLevel) -> ThinkingLevel:
    """Clamp `thinking_level` to values accepted by `model_name`.

    - Gemma 4 (`gemma-4-*`) only accepts `"minimal"` (off) or `"high"` (on).
    - Gemini 4 (`gemini-4-*`) and Gemini 3.6–3.8 Flash (`gemini-3.6-*`, `gemini-3.7-*`,
      `gemini-3.8-*`) do NOT accept `"minimal"` (lowest valid level is `"low"`).
    - Gemini 3.5 / 3.1 Flash-Lite support all four levels (`minimal`/`low`/`medium`/`high`).
    """
    m = model_name.strip().lower()
    if m.startswith("gemma-4"):
        return "minimal" if level in ("minimal", "low") else "high"
    if m.startswith(("gemini-4-", "gemini-3.8-", "gemini-3.7-", "gemini-3.6-")) and level == "minimal":
        return "low"
    return level


def thinking_for_role(role: AgentRole, config: HarnessConfig) -> ThinkingLevel:
    """Return the configured (and model-valid) thinking level for a specific role."""
    if role == "coordinator":
        raw = config.coordinator_thinking
    elif role == "browser":
        raw = config.browser_thinking
    else:
        raw = config.researcher_thinking
    return normalize_thinking_level(model_for_role(role, config), raw)


def build_gemini_model(
    role: AgentRole = "coordinator",
    config: HarnessConfig | None = None,
    timeout: float | None = None,
    max_retries: int = 1,
) -> ChatGoogleGenerativeAI:
    """Create a `ChatGoogleGenerativeAI` instance for the role's configured model.

    Default Free-Tier split (two independent 15-RPM buckets, ~1s latency):
    - `coordinator` & `browser-operator`: `gemini-3.5-flash-lite` (`thinking_level="medium"`)
    - `web-researcher`: `gemini-3.1-flash-lite` (`thinking_level="minimal"`)
    All 3 roles are independently configurable in `.env`.
    """
    cfg = config or load_config()
    if not cfg.has_api_key:
        raise RuntimeError(
            "Missing GEMINI_API_KEY! Copy `.env.example` to `.env` inside "
            "`deepagent-harness/` and set your Google AI Studio key."
        )

    model_name = model_for_role(role, cfg)
    level = thinking_for_role(role, cfg)
    is_heavy = model_name.lower().startswith(("gemma-4", "gemini-4-"))
    effective_timeout = timeout if timeout is not None else (60.0 if is_heavy else 45.0)
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=cfg.gemini_api_key,
        thinking_level=level,
        timeout=effective_timeout,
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
