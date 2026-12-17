"""Typed configuration for DeepAgent Harness."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

ThinkingLevel = Literal["minimal", "low", "medium", "high"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# Load deepagent-harness/.env automatically regardless of current working directory
load_dotenv(PROJECT_ROOT / ".env")


class HarnessConfig(BaseModel):
    """Central settings for models, thinking budgets, guardrails, and paths."""

    gemini_api_key: str = Field(default="")
    model_name: str = Field(default="gemini-3.5-flash-lite")

    # Per-role Gemini 3.5 thinking levels
    coordinator_thinking: ThinkingLevel = Field(default="medium")
    browser_thinking: ThinkingLevel = Field(default="medium")
    researcher_thinking: ThinkingLevel = Field(default="low")

    # Guardrail, global pipeline request cap, RPM pacer & retry limits
    max_model_calls: int = Field(default=15, ge=1)
    max_rpm: int = Field(default=12, ge=0)
    max_tool_calls: int = Field(default=20, ge=1)
    max_attempts: int = Field(default=2, ge=1)

    # Computer-use viewport
    viewport_width: int = Field(default=1280, ge=320)
    viewport_height: int = Field(default=800, ge=240)

    # Paths
    project_root: Path = Field(default=PROJECT_ROOT)
    artifacts_dir: Path = Field(default=DEFAULT_ARTIFACTS_DIR)

    @property
    def has_api_key(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key != "your_google_ai_studio_api_key_here")


def load_config() -> HarnessConfig:
    """Load HarnessConfig from environment variables / .env."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""

    def _thinking(env_name: str, default: ThinkingLevel) -> ThinkingLevel:
        raw = (os.getenv(env_name) or default).strip().lower()
        if raw in ("minimal", "low", "medium", "high"):
            return raw  # type: ignore[return-value]
        return default

    return HarnessConfig(
        gemini_api_key=api_key.strip(),
        model_name=os.getenv("HARNESS_MODEL", "gemini-3.5-flash-lite").strip(),
        coordinator_thinking=_thinking("HARNESS_COORDINATOR_THINKING", "medium"),
        browser_thinking=_thinking("HARNESS_BROWSER_THINKING", "medium"),
        researcher_thinking=_thinking("HARNESS_RESEARCHER_THINKING", "low"),
        max_model_calls=int(os.getenv("HARNESS_MAX_MODEL_CALLS", "15")),
        max_rpm=int(os.getenv("HARNESS_MAX_RPM", "12")),
        max_tool_calls=int(os.getenv("HARNESS_MAX_TOOL_CALLS", "20")),
        max_attempts=int(os.getenv("HARNESS_MAX_ATTEMPTS", "2")),
    )
