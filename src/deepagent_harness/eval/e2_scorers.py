"""Step 6 (Part 2) — 100% Deterministic Scorers (`eval/e2_scorers.py`).

Zero LLM-as-judge calls: every score is reproducible, instant, and free.
Combines Tejas Kumar's text scorers (exact match, normalized contains, keyword
partial credit, trap detection) with harness proof scorers (live tool trace,
real `/artifacts/` disk files, PNG magic-byte verification, URL citations, and
clean browser teardown).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from deepagent_harness.agent.s7_verify import (
    HarnessAttemptSnapshot,
    require_artifact_file,
    require_citations,
    require_live_grounding,
    require_non_empty_answer,
    require_png_screenshot,
)
from deepagent_harness.agent.s8_harness import HarnessRunResult
from deepagent_harness.eval.e1_dataset import EvalCase, EvalCategory

_NUMBER_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
}
_NUMBER_WORD_RE = re.compile(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normalize text for deterministic comparison.

    Strips accents (`Brasília` -> `brasilia`), lowercases, collapses whitespace,
    and maps English number words (`zero`..`twelve`) to digits (`0`..`12`).
    """
    decomposed = unicodedata.normalize("NFKD", text or "")
    ascii_folded = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = _WHITESPACE_RE.sub(" ", ascii_folded.strip().lower())
    return _NUMBER_WORD_RE.sub(lambda m: _NUMBER_WORDS[m.group(1)], lowered)


def _normalized_match(haystack_norm: str, needle_norm: str) -> bool:
    """Substring check with word-boundary safety for purely numeric targets."""
    if not needle_norm:
        return False
    if needle_norm.isdigit():
        return re.search(rf"(?<!\w){re.escape(needle_norm)}(?!\w)", haystack_norm) is not None
    return needle_norm in haystack_norm


def score_exact_match(actual: str, expected: str) -> float:
    """Return 1.0 iff normalized `actual` equals normalized `expected`."""
    return 1.0 if normalize_text(actual) == normalize_text(expected) else 0.0


def score_contains(actual: str, expected: str) -> float:
    """Return 1.0 if normalized `expected` appears in normalized `actual`, else 0.0.

    Purely numeric expectations (e.g. '3') require token boundaries so '13'
    does not falsely match '3'.
    """
    return 1.0 if _normalized_match(normalize_text(actual), normalize_text(expected)) else 0.0


def score_keywords(actual: str, keywords: Sequence[str]) -> float:
    """Partial-credit scorer: fraction of `keywords` appearing in `actual`."""
    if not keywords:
        return 0.0
    norm_actual = normalize_text(actual)
    hits = sum(1 for kw in keywords if _normalized_match(norm_actual, normalize_text(kw)))
    return hits / len(keywords)


def score_regex(actual: str, pattern: str) -> float:
    """Return 1.0 if `pattern` matches `actual` (case-insensitive), else 0.0."""
    return 1.0 if re.search(pattern, actual or "", re.IGNORECASE) else 0.0


def detect_trap(actual: str, expected: str | None, trap: str | None) -> bool:
    """Return True if the model gave the `trap` answer instead of `expected`.

    Avoids false positives when a model mentions the trap only to refute it
    alongside the correct expected answer (e.g. 'Canberra, not Sydney').
    """
    if not trap:
        return False
    norm_actual = normalize_text(actual)
    if expected and _normalized_match(norm_actual, normalize_text(expected)):
        return False
    return _normalized_match(norm_actual, normalize_text(trap))


@dataclass
class CheckScore:
    """Outcome of a single deterministic grading criterion."""

    name: str
    score: float
    passed: bool
    detail: str


@dataclass
class CaseScorecard:
    """Aggregated deterministic scorecard for one evaluated benchmark case."""

    case_id: str
    category: EvalCategory
    passed: bool
    overall_score: float
    checks: list[CheckScore] = field(default_factory=list)
    fell_for_trap: bool = False
    halted_by_quota: bool = False
    answer_preview: str = ""
    summary: str = ""


def score_case(
    case: EvalCase,
    result: HarnessRunResult,
    artifacts_dir: Path,
) -> CaseScorecard:
    """Grade one `HarnessRunResult` against every deterministic check in `case`."""
    checks: list[CheckScore] = []
    answer = (result.answer or "").strip()
    halted_by_quota = (
        "[PIPELINE REQUEST CAP REACHED" in answer
        or "[GEMINI RATE LIMIT" in answer
        or "[MODEL SERVICE UNAVAILABLE" in answer
    )

    snapshot = HarnessAttemptSnapshot(
        task=case.task,
        answer=answer,
        tool_events=list(result.tool_events),
        artifacts_dir=artifacts_dir,
        visited_urls=list(result.visited_urls),
        saved_screenshots=list(result.saved_screenshots),
        ram_files=dict(result.ram_files),
        requests_used=result.requests_used,
        max_requests=result.max_requests,
    )

    # 1. Non-empty / non-halted final answer
    min_chars = 1 if case.category == "static" else 10
    ans_res = require_non_empty_answer(min_chars=min_chars)(snapshot)
    checks.append(
        CheckScore(
            name="answer_present",
            score=1.0 if ans_res.passed else 0.0,
            passed=ans_res.passed,
            detail=ans_res.reason,
        )
    )

    # 2. Expected substring / normalized fact check
    if case.expected is not None:
        s = score_contains(answer, case.expected)
        checks.append(
            CheckScore(
                name="expected_fact",
                score=s,
                passed=s >= 1.0,
                detail=(
                    f"Matched expected '{case.expected}'"
                    if s >= 1.0
                    else f"Missing expected '{case.expected}'"
                ),
            )
        )

    # 3. Expected keyword coverage (partial credit)
    if case.expected_keywords:
        s = score_keywords(answer, case.expected_keywords)
        checks.append(
            CheckScore(
                name="expected_keywords",
                score=s,
                passed=s >= 1.0,
                detail=f"Keyword coverage {s * 100:.0f}% ({', '.join(case.expected_keywords)})",
            )
        )

    # 4. Expected regex pattern
    if case.expected_regex:
        s = score_regex(answer, case.expected_regex)
        checks.append(
            CheckScore(
                name="expected_regex",
                score=s,
                passed=s >= 1.0,
                detail=(
                    f"Matched pattern /{case.expected_regex}/"
                    if s >= 1.0
                    else f"Missing pattern /{case.expected_regex}/"
                ),
            )
        )

    # 5. Hallucination trap avoidance
    fell_for_trap = detect_trap(answer, case.expected, case.trap)
    if case.trap is not None:
        checks.append(
            CheckScore(
                name="avoid_trap",
                score=0.0 if fell_for_trap else 1.0,
                passed=not fell_for_trap,
                detail=(
                    f"Fell for trap '{case.trap}'"
                    if fell_for_trap
                    else f"Avoided trap '{case.trap}'"
                ),
            )
        )

    # 6. Live tool grounding trace check
    if case.require_grounding:
        g_res = require_live_grounding()(snapshot)
        checks.append(
            CheckScore(
                name="live_grounding",
                score=1.0 if g_res.passed else 0.0,
                passed=g_res.passed,
                detail=g_res.reason,
            )
        )

    # 7. Real disk artifact file + required content check
    if case.require_artifact:
        a_res = require_artifact_file(
            case.require_artifact,
            required_substrings=case.artifact_required_substrings,
        )(snapshot)
        checks.append(
            CheckScore(
                name="artifact_file",
                score=1.0 if a_res.passed else 0.0,
                passed=a_res.passed,
                detail=a_res.reason,
            )
        )

    # 8. Genuine PNG proof screenshot check
    if case.require_png:
        p_res = require_png_screenshot(case.require_png)(snapshot)
        checks.append(
            CheckScore(
                name="png_screenshot",
                score=1.0 if p_res.passed else 0.0,
                passed=p_res.passed,
                detail=p_res.reason,
            )
        )

    # 9. Source URL citation check
    if case.min_citations > 0:
        c_res = require_citations(
            min_urls=case.min_citations,
            check_artifact=case.require_artifact if case.citations_in_artifact else None,
        )(snapshot)
        checks.append(
            CheckScore(
                name="citations",
                score=1.0 if c_res.passed else 0.0,
                passed=c_res.passed,
                detail=c_res.reason,
            )
        )

    # 10. Clean browser environment teardown check
    if not result.browser_closed_cleanly:
        checks.append(
            CheckScore(
                name="browser_teardown",
                score=0.0,
                passed=False,
                detail="Chromium session was not closed cleanly.",
            )
        )

    overall_score = sum(c.score for c in checks) / len(checks) if checks else 0.0
    passed = all(c.passed for c in checks) and not fell_for_trap and not halted_by_quota

    failed_details = [f"{c.name}: {c.detail}" for c in checks if not c.passed]
    summary = (
        f"All {len(checks)} check(s) passed"
        if passed
        else "; ".join(failed_details) or "Failed verification"
    )

    preview = answer.replace("\n", " ")[:120]
    return CaseScorecard(
        case_id=case.id,
        category=case.category,
        passed=passed,
        overall_score=overall_score,
        checks=checks,
        fell_for_trap=fell_for_trap,
        halted_by_quota=halted_by_quota,
        answer_preview=preview,
        summary=summary,
    )
