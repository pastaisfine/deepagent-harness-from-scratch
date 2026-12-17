"""Pillar 6 — Deterministic Post-Run Verification (`s7_verify.py`).

Tejas Kumar's core lesson from `basically-ai-harness`:
  "Guardrails catch structural failures. Verify catches wrong answers.
   Both models stopped without hitting a guardrail — only `verify` caught
   that one model skipped tools and hallucinated."

Every verifier here is 100% deterministic Python (zero extra LLM API calls!):
it inspects the actual tool trace, real files on disk in `/artifacts/`, PNG
magic bytes, URL citations, and regex patterns after the agent claims it's done.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_URL_PATTERN = re.compile(r"https?://[^\s<>)\]}\"']+")
_GROUNDING_TOOLS = {
    "web_search",
    "read_webpage_markdown",
    "browser_navigate",
    "browser_get_page_text",
    "browser_screenshot",
}


@dataclass
class ToolTraceEvent:
    """Record of a single tool invocation captured during a harness attempt."""

    tool_name: str
    args: dict[str, Any]
    output_preview: str
    is_subagent: bool = False
    blocked_by_guardrail: bool = False


@dataclass
class HarnessAttemptSnapshot:
    """Everything produced by an attempt, handed to deterministic verifiers."""

    task: str
    answer: str
    tool_events: list[ToolTraceEvent]
    artifacts_dir: Path
    visited_urls: list[str]
    saved_screenshots: list[Path]
    ram_files: dict[str, Any]
    requests_used: int
    max_requests: int

    @property
    def budget_exhausted(self) -> bool:
        return self.requests_used >= self.max_requests


@dataclass
class VerifyResult:
    """Outcome of running deterministic verification after an attempt."""

    passed: bool
    reason: str
    failed_checks: list[str] = field(default_factory=list)
    fatal: bool = False


VerifierFn = Callable[[HarnessAttemptSnapshot], VerifyResult]


def combine_verifiers(*verifiers: VerifierFn) -> VerifierFn:
    """Run all verifiers and merge every failure reason into one actionable report."""

    def _combined(snapshot: HarnessAttemptSnapshot) -> VerifyResult:
        failures: list[str] = []
        passed_notes: list[str] = []
        is_fatal = False

        for vf in verifiers:
            res = vf(snapshot)
            if res.passed:
                passed_notes.append(res.reason)
            else:
                if res.failed_checks:
                    failures.extend(res.failed_checks)
                else:
                    failures.append(res.reason)
                if res.fatal:
                    is_fatal = True

        if failures:
            return VerifyResult(
                passed=False,
                reason="; ".join(failures),
                failed_checks=failures,
                fatal=is_fatal or snapshot.budget_exhausted,
            )
        summary = "; ".join(passed_notes) if passed_notes else "All checks passed."
        return VerifyResult(passed=True, reason=summary)

    return _combined


def require_non_empty_answer(min_chars: int = 20) -> VerifierFn:
    """Verify the Coordinator returned a non-empty final answer."""

    def _check(snapshot: HarnessAttemptSnapshot) -> VerifyResult:
        cleaned = (snapshot.answer or "").strip()
        if (
            "[PIPELINE REQUEST CAP REACHED" in cleaned
            or "[GEMINI RATE LIMIT" in cleaned
            or "[MODEL SERVICE UNAVAILABLE" in cleaned
        ):
            return VerifyResult(
                passed=False,
                reason="Pipeline stopped early (request cap, rate limit, or transient 5xx) before completing final answer.",
                fatal=True,
            )
        if len(cleaned) < min_chars:
            return VerifyResult(
                passed=False,
                reason=f"Final answer is too short ({len(cleaned)} chars < {min_chars} required).",
            )
        return VerifyResult(passed=True, reason=f"Final answer present ({len(cleaned)} chars)")

    return _check


def require_live_grounding() -> VerifierFn:
    """Verify the agent actually executed at least one live web/browser tool (anti-hallucination!)."""

    def _check(snapshot: HarnessAttemptSnapshot) -> VerifyResult:
        grounded = [
            ev.tool_name
            for ev in snapshot.tool_events
            if ev.tool_name in _GROUNDING_TOOLS and not ev.blocked_by_guardrail
        ]
        if not grounded:
            return VerifyResult(
                passed=False,
                reason=(
                    "No live grounding tool was called (`web_search`, `read_webpage_markdown`, "
                    "or `browser_navigate`). Delegate to `web-researcher` or `browser-operator` "
                    "instead of answering from memory."
                ),
            )
        unique_tools = ", ".join(dict.fromkeys(grounded))
        return VerifyResult(passed=True, reason=f"Grounded via live tools ({unique_tools})")

    return _check


def require_citations(min_urls: int = 1, *, check_artifact: str | None = None) -> VerifierFn:
    """Verify real `http(s)://` citation URLs appear in the answer or target artifact."""

    def _check(snapshot: HarnessAttemptSnapshot) -> VerifyResult:
        target_label = "final answer"
        text = snapshot.answer or ""
        if check_artifact:
            clean_name = Path(check_artifact).name
            art_path = snapshot.artifacts_dir / clean_name
            target_label = f"/artifacts/{clean_name}"
            if not art_path.exists():
                return VerifyResult(
                    passed=False,
                    reason=f"Cannot verify citations in {target_label} because the file does not exist on disk.",
                )
            text = art_path.read_text(encoding="utf-8", errors="replace")

        urls = list(dict.fromkeys(_URL_PATTERN.findall(text)))
        if len(urls) < min_urls:
            return VerifyResult(
                passed=False,
                reason=(
                    f"Expected at least {min_urls} http(s):// source citation URL(s) in "
                    f"{target_label}, found {len(urls)}."
                ),
            )
        return VerifyResult(passed=True, reason=f"Verified {len(urls)} citation URL(s) in {target_label}")

    return _check


def require_artifact_file(
    filename: str,
    *,
    min_bytes: int = 40,
    required_substrings: Sequence[str] = (),
) -> VerifierFn:
    """Verify `/artifacts/<filename>` exists on real disk, is non-empty, and has expected sections."""
    clean_name = Path(filename).name

    def _check(snapshot: HarnessAttemptSnapshot) -> VerifyResult:
        path = snapshot.artifacts_dir / clean_name
        if not path.exists() or not path.is_file():
            return VerifyResult(
                passed=False,
                reason=f"Required deliverable `/artifacts/{clean_name}` was NOT written to disk.",
            )
        size = path.stat().st_size
        if size < min_bytes:
            return VerifyResult(
                passed=False,
                reason=f"Deliverable `/artifacts/{clean_name}` is too small ({size} bytes < {min_bytes} required).",
            )
        if required_substrings:
            body = path.read_text(encoding="utf-8", errors="replace").lower()
            missing = [s for s in required_substrings if s.lower() not in body]
            if missing:
                return VerifyResult(
                    passed=False,
                    reason=f"`/artifacts/{clean_name}` is missing required content: {missing}.",
                )
        return VerifyResult(passed=True, reason=f"Artifact `/artifacts/{clean_name}` verified ({size} bytes)")

    return _check


def require_png_screenshot(filename: str | None = None, *, min_bytes: int = 2_000) -> VerifierFn:
    """Verify a genuine PNG screenshot exists on real disk in `/artifacts/`."""

    def _check(snapshot: HarnessAttemptSnapshot) -> VerifyResult:
        if filename:
            clean_name = Path(filename).name
            if not clean_name.lower().endswith(".png"):
                clean_name += ".png"
            candidate = snapshot.artifacts_dir / clean_name
            if not candidate.exists():
                return VerifyResult(
                    passed=False,
                    reason=(
                        f"Required proof screenshot `/artifacts/{clean_name}` was NOT saved. "
                        f"Delegate to `browser-operator` and call `browser_screenshot(save_as='{clean_name}')`."
                    ),
                )
            targets = [candidate]
        else:
            targets = [p for p in snapshot.saved_screenshots if p.exists()]
            if not targets:
                return VerifyResult(
                    passed=False,
                    reason="No proof PNG screenshot was saved during this session (`browser_screenshot(save_as=...)`).",
                )

        for png_path in targets:
            raw = png_path.read_bytes()
            if len(raw) < min_bytes or raw[:8] != _PNG_MAGIC:
                return VerifyResult(
                    passed=False,
                    reason=f"`/artifacts/{png_path.name}` is not a valid PNG image >= {min_bytes} bytes.",
                )

        names = ", ".join(f"/artifacts/{p.name}" for p in targets)
        return VerifyResult(passed=True, reason=f"Valid PNG screenshot(s) verified ({names})")

    return _check


def require_regex_match(
    pattern: str,
    description: str,
    *,
    check_artifact: str | None = None,
) -> VerifierFn:
    """Verify a regex pattern (e.g. numeric point score `\\d+ points`) matches output."""
    compiled = re.compile(pattern, re.IGNORECASE)

    def _check(snapshot: HarnessAttemptSnapshot) -> VerifyResult:
        text = snapshot.answer or ""
        target_label = "final answer"
        if check_artifact:
            clean_name = Path(check_artifact).name
            art_path = snapshot.artifacts_dir / clean_name
            target_label = f"/artifacts/{clean_name}"
            if not art_path.exists():
                return VerifyResult(
                    passed=False,
                    reason=f"Cannot check '{description}' because {target_label} does not exist.",
                )
            text = art_path.read_text(encoding="utf-8", errors="replace")

        if not compiled.search(text):
            return VerifyResult(
                passed=False,
                reason=f"Missing required pattern in {target_label}: {description}.",
            )
        return VerifyResult(passed=True, reason=f"Verified pattern: {description}")

    return _check


def auto_infer_verifiers_from_task(task: str) -> VerifierFn:
    """Infer sensible deterministic checks from any natural-language task prompt.

    Automatically detects:
    - Any `/artifacts/<name>.png` or `<name>.png` requested -> `require_png_screenshot`
    - Any `/artifacts/<name>.md` (or `.txt`/`.json`) requested -> `require_artifact_file` + `require_citations`
    - Live web/research keywords -> `require_live_grounding`
    - Always requires a non-empty final answer.
    """
    checks: list[VerifierFn] = [require_non_empty_answer()]
    lower = task.lower()

    if any(k in lower for k in ("http", "search", "research", "browser", "website", "hacker news", "pypi", "github", "live")):
        checks.append(require_live_grounding())

    # Detect explicit `/artifacts/<file>` mentions
    artifact_matches = re.findall(r"/artifacts/([A-Za-z0-9_.\-]+\.[A-Za-z0-9]+)", task)
    png_matches = re.findall(r"\b([A-Za-z0-9_.\-]+\.png)\b", task)

    seen_pngs: set[str] = set()
    for png in [*[m for m in artifact_matches if m.lower().endswith(".png")], *png_matches]:
        if png not in seen_pngs:
            seen_pngs.add(png)
            checks.append(require_png_screenshot(png))

    seen_docs: set[str] = set()
    for doc in [m for m in artifact_matches if not m.lower().endswith(".png")]:
        if doc not in seen_docs:
            seen_docs.add(doc)
            checks.append(require_artifact_file(doc))
            if doc.lower().endswith(".md") and any(k in lower for k in ("http", "cite", "url", "research", "source", "compare")):
                checks.append(require_citations(min_urls=1, check_artifact=doc))

    return combine_verifiers(*checks)
