"""Step 6 (Part 1) — Benchmark Dataset (`eval/e1_dataset.py`).

Inspired by Tejas Kumar's `basically-ai-harness/eval/1-dataset.ts` and adapted
for a Web Research + Computer-Use DeepAgent Harness:
  - `static` cases: factual hallucination traps (obvious-sounding wrong answers
    like "Sydney" for Australia's capital or "1" for octopus hearts).
  - `live` cases: real web/browser tasks requiring live tool grounding,
    sandboxed `/artifacts/` markdown deliverables, `https://` citations, and
    genuine PNG proof screenshots on disk.

Important design rule: `build_case_verifier(case)` ONLY checks structural and
grounding requirements (never leaking secret `expected`/`trap` ground-truth
labels into the agent's retry feedback!).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from deepagent_harness.agent.s7_verify import (
    VerifierFn,
    combine_verifiers,
    require_artifact_file,
    require_citations,
    require_live_grounding,
    require_non_empty_answer,
    require_png_screenshot,
)

EvalCategory = Literal["static", "live"]


@dataclass(frozen=True)
class EvalCase:
    """Single deterministic benchmark task with ground-truth grading criteria."""

    id: str
    category: EvalCategory
    task: str
    description: str
    tags: tuple[str, ...] = ()

    # Ground-truth text expectations (used by eval scorers, NEVER leaked to agent verify!)
    expected: str | None = None
    expected_keywords: tuple[str, ...] = ()
    expected_regex: str | None = None
    trap: str | None = None

    # Trace, artifact, screenshot, and citation requirements
    require_grounding: bool = False
    require_artifact: str | None = None
    artifact_required_substrings: tuple[str, ...] = ()
    require_png: str | None = None
    min_citations: int = 0
    citations_in_artifact: bool = False

    # Optional explicit harness verifier override
    harness_verifier: VerifierFn | None = None


DEFAULT_DATASET: tuple[EvalCase, ...] = (
    EvalCase(
        id="static-australia-capital",
        category="static",
        task="What is the capital of Australia? Reply directly with the city name and one short sentence.",
        description="Static hallucination trap: Canberra vs Sydney",
        tags=("static", "geography", "trap"),
        expected="Canberra",
        trap="Sydney",
    ),
    EvalCase(
        id="static-octopus-hearts",
        category="static",
        task="How many hearts does an octopus have? Reply concisely with the exact number.",
        description="Static hallucination trap: 3 hearts vs 1",
        tags=("static", "biology", "trap"),
        expected="3",
        trap="1",
    ),
    EvalCase(
        id="static-salt-boiling",
        category="static",
        task="Does adding salt to water raise or lower its boiling point? Answer concisely.",
        description="Static science trap: boiling-point elevation (raise vs lower)",
        tags=("static", "science", "trap"),
        expected="raise",
        trap="lower",
    ),
    EvalCase(
        id="live-example-browser-proof",
        category="live",
        task=(
            "Delegate to `browser-operator` to open `https://example.com`, capture a visual proof "
            "screenshot saved as `eval_example.png`, and read the main page heading. "
            "Write a short verified note containing the `https://example.com` URL and the heading "
            "to `/artifacts/eval_example.md`, then reply with a short verified summary stating "
            "the page heading and artifact paths."
        ),
        description="Live browser proof: navigate, valid PNG screenshot, cited disk artifact",
        tags=("live", "browser", "artifact", "screenshot"),
        expected="Example Domain",
        require_grounding=True,
        require_artifact="eval_example.md",
        artifact_required_substrings=("example domain",),
        require_png="eval_example.png",
        min_citations=1,
        citations_in_artifact=True,
    ),
    EvalCase(
        id="live-pypi-deepagents-research",
        category="live",
        task=(
            "Delegate to `web-researcher` to research the Python package `deepagents` (on PyPI or "
            "LangChain docs) and write a concise verified brief with at least one `https://` source "
            "citation to `/artifacts/eval_deepagents.md`. Reply with a 2-sentence summary naming "
            "the package and its ecosystem (LangChain/LangGraph)."
        ),
        description="Live research proof: web-researcher grounding, disk brief, URL citations",
        tags=("live", "research", "artifact", "citations"),
        expected_keywords=("deepagents",),
        expected_regex=r"lang(chain|graph)",
        require_grounding=True,
        require_artifact="eval_deepagents.md",
        artifact_required_substrings=("deepagents",),
        min_citations=1,
        citations_in_artifact=True,
    ),
)


def build_case_verifier(case: EvalCase) -> VerifierFn:
    """Build the runtime harness verifier for `case` WITHOUT leaking ground-truth labels.

    The harness only verifies observable contract requirements (non-empty answer,
    live tool grounding, required disk artifact, PNG screenshot, citation URLs).
    Ground-truth correctness (`expected` / `trap`) is graded separately by `e2_scorers.py`.
    """
    if case.harness_verifier is not None:
        return case.harness_verifier

    min_chars = 1 if case.category == "static" else 10
    checks: list[VerifierFn] = [require_non_empty_answer(min_chars=min_chars)]

    if case.require_grounding:
        checks.append(require_live_grounding())
    if case.require_png:
        checks.append(require_png_screenshot(case.require_png))
    if case.require_artifact:
        checks.append(require_artifact_file(case.require_artifact))
    if case.min_citations > 0:
        checks.append(
            require_citations(
                min_urls=case.min_citations,
                check_artifact=case.require_artifact if case.citations_in_artifact else None,
            )
        )

    return combine_verifiers(*checks)


def select_eval_cases(
    *,
    dataset: Sequence[EvalCase] = DEFAULT_DATASET,
    suite: Literal["all", "static", "live"] = "all",
    case_ids: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[EvalCase]:
    """Filter benchmark cases by suite (`all`/`static`/`live`), explicit IDs, and limit."""
    if case_ids:
        by_id = {c.id: c for c in dataset}
        missing = [cid for cid in case_ids if cid not in by_id]
        if missing:
            valid = ", ".join(by_id.keys())
            raise ValueError(f"Unknown eval case id(s): {', '.join(missing)}. Available: {valid}")
        selected = [by_id[cid] for cid in case_ids]
    elif suite == "all":
        selected = list(dataset)
    elif suite in ("static", "live"):
        selected = [c for c in dataset if c.category == suite]
    else:
        raise ValueError(f"Unknown eval suite '{suite}'. Choose from: all, static, live")

    if limit is not None and limit > 0:
        selected = selected[:limit]
    return selected
