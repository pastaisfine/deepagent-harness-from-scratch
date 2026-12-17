"""Typed configuration for DeepAgent Harness."""

from __future__ import annotations

import os
import re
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
    """Central settings for per-role models, thinking budgets, guardrails, and paths."""

    gemini_api_key: str = Field(default="")

    # Per-role models (separate Google AI Studio RPM buckets!):
    #   - Coordinator + browser-operator -> gemini-3.5-flash-lite (fast, rock-solid multimodal)
    #   - web-researcher                 -> gemini-3.1-flash-lite (separate 15-RPM bucket for searches)
    model_name: str = Field(default="gemini-3.5-flash-lite")
    browser_model_name: str = Field(default="gemini-3.5-flash-lite")
    researcher_model_name: str = Field(default="gemini-3.1-flash-lite")

    # Per-role thinking levels (auto-clamped in s1_model.py for models with restricted levels)
    coordinator_thinking: ThinkingLevel = Field(default="medium")
    browser_thinking: ThinkingLevel = Field(default="medium")
    researcher_thinking: ThinkingLevel = Field(default="minimal")

    # Guardrail, global pipeline request cap, per-model RPM pacer & retry limits
    max_model_calls: int = Field(default=25, ge=1)
    max_rpm: int = Field(default=12, ge=0)
    subagent_max_rpm: int = Field(default=12, ge=0)
    max_tool_calls: int = Field(default=20, ge=1)
    max_attempts: int = Field(default=2, ge=1)

    # Quota protection: per-model on-disk RPM window (None = per-process only) + 429/503 retry
    rpm_state_dir: Path | None = Field(default=None)
    rpm_state_file: Path | None = Field(default=None)
    rate_limit_retries: int = Field(default=2, ge=0)
    rate_limit_max_wait: float = Field(default=90.0, ge=0)
    transient_error_retries: int = Field(default=2, ge=0)
    transient_error_backoff: float = Field(default=5.0, ge=0)

    # Computer-use viewport
    viewport_width: int = Field(default=1280, ge=320)
    viewport_height: int = Field(default=800, ge=240)

    # Paths
    project_root: Path = Field(default=PROJECT_ROOT)
    artifacts_dir: Path = Field(default=DEFAULT_ARTIFACTS_DIR)

    @property
    def has_api_key(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key != "your_google_ai_studio_api_key_here")

    def model_for_role(self, role: str) -> str:
        """Return the configured model ID for 'coordinator', 'browser', or 'researcher'."""
        if role == "coordinator":
            return self.model_name
        if role == "browser":
            return self.browser_model_name
        return self.researcher_model_name

    @property
    def all_models(self) -> tuple[str, ...]:
        """Unique ordered tuple of all active models across roles."""
        return tuple(dict.fromkeys((self.model_name, self.browser_model_name, self.researcher_model_name)))

    @property
    def models_summary(self) -> str:
        if self.model_name == self.browser_model_name == self.researcher_model_name:
            return self.model_name
        if self.model_name == self.browser_model_name:
            return f"{self.model_name} (coord/browser) + {self.researcher_model_name} (researcher)"
        if self.browser_model_name == self.researcher_model_name:
            return f"{self.model_name} (coord) + {self.browser_model_name} (subagents)"
        return (
            f"{self.model_name} (coord) + {self.browser_model_name} (browser) + "
            f"{self.researcher_model_name} (researcher)"
        )

    def rpm_limit_for(self, model_name: str) -> int:
        """Return the per-minute pacer limit for a given model bucket."""
        if model_name != self.model_name:
            return self.subagent_max_rpm
        return self.max_rpm

    def rpm_state_file_for(self, model_name: str) -> Path | None:
        """Return the on-disk RPM window file for a specific model (None = in-memory only)."""
        slug = re.sub(r"[^A-Za-z0-9_.\-]+", "_", model_name).strip("_") or "default"
        if self.rpm_state_dir is not None:
            return self.rpm_state_dir / f"rpm-{slug}.json"
        if self.rpm_state_file is not None:
            if model_name == self.model_name:
                return self.rpm_state_file
            return self.rpm_state_file.parent / f"rpm-{slug}.json"
        return None


def load_config() -> HarnessConfig:
    """Load HarnessConfig from environment variables / .env."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""

    def _thinking(env_name: str, default: ThinkingLevel) -> ThinkingLevel:
        raw = (os.getenv(env_name) or default).strip().lower()
        if raw in ("minimal", "low", "medium", "high"):
            return raw  # type: ignore[return-value]
        return default

    model_name = os.getenv("HARNESS_MODEL", "gemini-3.5-flash-lite").strip()
    legacy_sub = (os.getenv("HARNESS_SUBAGENT_MODEL") or "").strip()
    browser_model_name = (
        (os.getenv("HARNESS_BROWSER_MODEL") or legacy_sub or model_name).strip()
    )
    researcher_model_name = (
        (os.getenv("HARNESS_RESEARCHER_MODEL") or legacy_sub or "gemini-3.1-flash-lite").strip()
    )
    max_rpm = int(os.getenv("HARNESS_MAX_RPM", "12"))
    subagent_max_rpm = int(os.getenv("HARNESS_SUBAGENT_MAX_RPM", str(max_rpm)))

    # Google counts RPM per project + per model, so each model gets its own state file.
    raw_state = os.getenv("HARNESS_RPM_STATE_FILE")
    if raw_state is None:
        rpm_state_dir: Path | None = Path.home() / ".cache" / "deepagent-harness"
        rpm_state_file: Path | None = rpm_state_dir / f"rpm-{model_name}.json"
    elif raw_state.strip().lower() in ("", "off", "none", "0"):
        rpm_state_dir = None
        rpm_state_file = None
    else:
        rpm_state_dir = None
        rpm_state_file = Path(raw_state.strip()).expanduser()

    return HarnessConfig(
        gemini_api_key=api_key.strip(),
        model_name=model_name,
        browser_model_name=browser_model_name,
        researcher_model_name=researcher_model_name,
        coordinator_thinking=_thinking("HARNESS_COORDINATOR_THINKING", "medium"),
        browser_thinking=_thinking("HARNESS_BROWSER_THINKING", "medium"),
        researcher_thinking=_thinking("HARNESS_RESEARCHER_THINKING", "minimal"),
        max_model_calls=int(os.getenv("HARNESS_MAX_MODEL_CALLS", "25")),
        max_rpm=max_rpm,
        subagent_max_rpm=subagent_max_rpm,
        max_tool_calls=int(os.getenv("HARNESS_MAX_TOOL_CALLS", "20")),
        max_attempts=int(os.getenv("HARNESS_MAX_ATTEMPTS", "2")),
        rpm_state_dir=rpm_state_dir,
        rpm_state_file=rpm_state_file,
        rate_limit_retries=int(os.getenv("HARNESS_RATE_LIMIT_RETRIES", "2")),
        rate_limit_max_wait=float(os.getenv("HARNESS_RATE_LIMIT_MAX_WAIT", "90")),
        transient_error_retries=int(os.getenv("HARNESS_TRANSIENT_RETRIES", "2")),
        transient_error_backoff=float(os.getenv("HARNESS_TRANSIENT_BACKOFF", "5")),
    )
