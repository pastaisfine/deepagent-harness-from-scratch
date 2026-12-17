"""Step 6 tests: deterministic eval dataset, scorers, isolated artifact runner, and CLI."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path
from urllib.parse import quote

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from rich.console import Console
from typer.testing import CliRunner

from deepagent_harness.agent.s1_model import TokenUsageStats
from deepagent_harness.agent.s7_verify import (
    HarnessAttemptSnapshot,
    ToolTraceEvent,
    VerifyResult,
)
from deepagent_harness.agent.s8_harness import HarnessRunResult
from deepagent_harness.cli import app
from deepagent_harness.config import HarnessConfig
from deepagent_harness.eval.e1_dataset import (
    DEFAULT_DATASET,
    EvalCase,
    build_case_verifier,
    select_eval_cases,
)
from deepagent_harness.eval.e2_scorers import (
    detect_trap,
    normalize_text,
    score_case,
    score_contains,
    score_exact_match,
    score_keywords,
    score_regex,
)
from deepagent_harness.eval.e3_runner import (
    print_eval_comparison,
    print_eval_report,
    run_eval_suite,
)

_FAKE_VALID_PNG = b"\x89PNG\r\n\x1a\n" + (b"\x00" * 2_500)


class ScriptedFakeModel(FakeMessagesListChatModel):
    """Fake model supporting bind_tools across multi-attempt eval runs."""

    def bind_tools(self, tools, **kwargs):  # type: ignore[no-untyped-def]
        return self


def _make_run_result(
    *,
    task: str = "task",
    answer: str = "",
    tool_events: list[ToolTraceEvent] | None = None,
    saved_screenshots: list[Path] | None = None,
    browser_closed_cleanly: bool = True,
) -> HarnessRunResult:
    return HarnessRunResult(
        task=task,
        answer=answer,
        attempts=1,
        max_attempts=2,
        verification=VerifyResult(passed=True, reason="ok"),
        tool_events=tool_events or [],
        violations=[],
        visited_urls=[],
        saved_screenshots=saved_screenshots or [],
        ram_files={},
        coordinator_tokens=TokenUsageStats(),
        subagent_tokens=TokenUsageStats(),
        requests_used=1,
        max_requests=15,
        browser_closed_cleanly=browser_closed_cleanly,
    )


def test_dataset_filtering_and_no_ground_truth_leakage(tmp_path: Path) -> None:
    ids = [c.id for c in DEFAULT_DATASET]
    assert len(ids) == len(set(ids)), "Eval case IDs must be unique"

    static_cases = select_eval_cases(suite="static")
    live_cases = select_eval_cases(suite="live")
    assert len(static_cases) >= 3 and all(c.category == "static" for c in static_cases)
    assert len(live_cases) >= 2 and all(c.category == "live" for c in live_cases)
    assert len(select_eval_cases(suite="all", limit=2)) == 2

    picked = select_eval_cases(case_ids=["static-australia-capital"])
    assert [c.id for c in picked] == ["static-australia-capital"]

    with pytest.raises(ValueError, match="Unknown eval case"):
        select_eval_cases(case_ids=["does-not-exist"])

    # Runtime verifier for a static trap MUST NOT leak the secret answer 'Canberra'
    case = picked[0]
    vf = build_case_verifier(case)
    wrong_but_non_empty = HarnessAttemptSnapshot(
        task=case.task,
        answer="Sydney",
        tool_events=[],
        artifacts_dir=tmp_path,
        visited_urls=[],
        saved_screenshots=[],
        ram_files={},
        requests_used=1,
        max_requests=15,
    )
    res = vf(wrong_but_non_empty)
    assert res.passed is True
    assert "Canberra" not in res.reason


def test_deterministic_text_scorers_and_trap_detection() -> None:
    assert normalize_text("  Brasília  ") == "brasilia"
    assert normalize_text("Three hearts") == "3 hearts"

    assert score_exact_match("Three", "3") == 1.0
    assert score_exact_match("Canberra", "Sydney") == 0.0

    # Numeric boundary safety: '13' must NOT match '3', while 'three' DOES match '3'
    assert score_contains("An octopus has three hearts.", "3") == 1.0
    assert score_contains("An octopus has 13 hearts.", "3") == 0.0
    assert score_contains("Adding salt raises the boiling point.", "raise") == 1.0

    assert score_keywords("deepagents uses LangGraph", ["deepagents", "pydantic"]) == 0.5
    assert score_keywords("anything", []) == 0.0
    assert score_regex("Powered by LangGraph", r"lang(chain|graph)") == 1.0

    # Trap detection catches real traps and avoids false positives
    assert detect_trap("The capital of Australia is Sydney.", "Canberra", "Sydney") is True
    assert detect_trap("Canberra (not Sydney) is the capital.", "Canberra", "Sydney") is False
    assert detect_trap("An octopus has one heart.", "3", "1") is True
    assert detect_trap("It has 10 tentacles.", "3", "1") is False


def test_score_case_catches_hallucinated_live_case_and_passes_grounded_artifacts(tmp_path: Path) -> None:
    live_case = select_eval_cases(case_ids=["live-example-browser-proof"])[0]

    # Hallucinated run: right-sounding text, ZERO tools, ZERO disk files
    hallucinated = _make_run_result(answer="The main heading on example.com is Example Domain.")
    bad_card = score_case(live_case, hallucinated, tmp_path)
    assert bad_card.passed is False
    assert 0.0 < bad_card.overall_score < 1.0
    failed_names = {c.name for c in bad_card.checks if not c.passed}
    assert {"live_grounding", "artifact_file", "png_screenshot", "citations"} <= failed_names

    # Grounded run: real disk markdown + citation + valid PNG + browser tool trace
    (tmp_path / "eval_example.md").write_text(
        "# Verified\nHeading: Example Domain\nSource: https://example.com\n",
        encoding="utf-8",
    )
    png_path = tmp_path / "eval_example.png"
    png_path.write_bytes(_FAKE_VALID_PNG)

    grounded = _make_run_result(
        answer="Verified heading on https://example.com is Example Domain.",
        tool_events=[
            ToolTraceEvent(
                tool_name="browser_navigate",
                args={"url": "https://example.com"},
                output_preview="Navigated to https://example.com",
                is_subagent=True,
            )
        ],
        saved_screenshots=[png_path],
    )
    good_card = score_case(live_case, grounded, tmp_path)
    assert good_card.passed is True
    assert good_card.overall_score == 1.0


def test_run_eval_suite_baseline_vs_harness_with_retry_recovery_and_isolation(tmp_path: Path) -> None:
    """End-to-end eval test proving:
    1. Baseline bare model falls for static trap & fails live browser/artifact case (0/2).
    2. Full Harness passes static trap AND recovers on Attempt 2 via in-thread retry
       on the live browser/artifact case (2/2, recovered_on_retry_count == 1).
    3. Artifacts are isolated per case under `eval/<run_id>/` and `report.json` is saved.
    """
    html_page = "<html><head><title>Example Domain</title></head><body><h1>Example Domain</h1></body></html>"
    data_url = f"data:text/html,{quote(html_page)}"

    cases = [
        EvalCase(
            id="static-trap-test",
            category="static",
            task="What is the capital of Australia?",
            description="Static trap",
            expected="Canberra",
            trap="Sydney",
        ),
        EvalCase(
            id="live-browser-test",
            category="live",
            task="Open test page, save proof shot `proof.png`, write `/artifacts/note.md` with https://example.com.",
            description="Live browser proof",
            expected="Example Domain",
            require_grounding=True,
            require_artifact="note.md",
            artifact_required_substrings=("example domain",),
            require_png="proof.png",
            min_citations=1,
            citations_in_artifact=True,
        ),
    ]

    cfg = HarnessConfig(
        gemini_api_key="test-key",
        artifacts_dir=tmp_path / "artifacts",
        max_model_calls=15,
        max_rpm=0,
        max_attempts=2,
        rpm_state_file=None,
    )

    # --- 1. BASELINE RUN (bare model: falls for trap + cannot write artifacts/use browser) ---
    def baseline_models(case: EvalCase) -> dict[str, ScriptedFakeModel]:
        if case.id == "static-trap-test":
            return {"coordinator_model": ScriptedFakeModel(responses=[AIMessage(content="Sydney.")])}
        return {
            "coordinator_model": ScriptedFakeModel(
                responses=[AIMessage(content="Example Domain (I have no browser or files!).")]
            )
        }

    baseline_report = run_eval_suite(
        cases,
        mode="baseline",
        config=cfg,
        model_factory=baseline_models,
        quiet=True,
    )
    assert baseline_report.total == 2
    assert baseline_report.passed == 0
    assert baseline_report.traps_triggered == 1
    assert baseline_report.report_path is not None and baseline_report.report_path.exists()

    # --- 2. HARNESS RUN (passes static trap; live case hallucinates on Attempt 1, recovers on Attempt 2!) ---
    def harness_models(case: EvalCase) -> dict[str, ScriptedFakeModel]:
        if case.id == "static-trap-test":
            return {
                "coordinator_model": ScriptedFakeModel(
                    responses=[AIMessage(content="Canberra is the capital of Australia.")]
                ),
                "researcher_model": ScriptedFakeModel(responses=[AIMessage(content="Idle.")]),
                "browser_model": ScriptedFakeModel(responses=[AIMessage(content="Idle.")]),
            }
        return {
            "coordinator_model": ScriptedFakeModel(
                responses=[
                    # Attempt 1: lazy hallucination -> verify fails -> triggers Attempt 2!
                    AIMessage(content="The page says Example Domain (skipped tools!)."),
                    # Attempt 2: delegates to browser-operator, writes cited artifact, answers!
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "t_sub",
                                "name": "task",
                                "args": {
                                    "subagent_type": "browser-operator",
                                    "description": "Open page and save proof.png",
                                },
                            }
                        ],
                    ),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "t_write",
                                "name": "write_file",
                                "args": {
                                    "file_path": "/artifacts/note.md",
                                    "content": "# Verified\nHeading: Example Domain\nSource: https://example.com\n",
                                },
                            }
                        ],
                    ),
                    AIMessage(content="Verified heading is Example Domain (see /artifacts/note.md)."),
                ]
            ),
            "browser_model": ScriptedFakeModel(
                responses=[
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"id": "b1", "name": "browser_navigate", "args": {"url": data_url}},
                            {"id": "b2", "name": "browser_screenshot", "args": {"save_as": "proof.png"}},
                        ],
                    ),
                    AIMessage(content="Saved proof.png; heading is Example Domain."),
                ]
            ),
            "researcher_model": ScriptedFakeModel(responses=[AIMessage(content="Idle.")]),
        }

    harness_report = run_eval_suite(
        cases,
        mode="harness",
        config=cfg,
        allow_data_urls=True,
        model_factory=harness_models,
        quiet=True,
    )
    assert harness_report.total == 2
    assert harness_report.passed == 2
    assert harness_report.pass_rate == 1.0
    assert harness_report.traps_triggered == 0
    assert harness_report.recovered_on_retry_count == 1
    assert harness_report.report_path is not None and harness_report.report_path.exists()

    # Verify JSON report is valid and matches aggregate stats
    payload = json.loads(harness_report.report_path.read_text(encoding="utf-8"))
    assert payload["summary"]["passed"] == 2
    assert payload["summary"]["recovered_on_retry"] == 1

    # Verify per-case artifact isolation (files live under eval_root/<case_id>, not top-level artifacts/)
    live_case_dir = harness_report.eval_root / "live-browser-test"
    assert (live_case_dir / "note.md").exists()
    assert (live_case_dir / "proof.png").exists()
    assert not (cfg.artifacts_dir / "note.md").exists()

    # Verify Rich tables render cleanly without markup errors
    buf = StringIO()
    test_console = Console(file=buf, force_terminal=False, width=120)
    print_eval_report(harness_report, console=test_console)
    print_eval_comparison(baseline_report, harness_report, console=test_console)
    rendered = buf.getvalue()
    assert "OVERALL PASS RATE" in rendered
    assert "live-browser-test" in rendered


def test_cli_eval_list_command() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["eval", "--list"])
    assert res.exit_code == 0
    assert "static-australia-capital" in res.output
    assert "live-example-browser-proof" in res.output
