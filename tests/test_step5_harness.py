"""Step 5 tests: deterministic verifiers, anti-hallucination catch, and in-thread feedback retry preserving /scratch/."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from deepagent_harness.agent.s7_verify import (
    HarnessAttemptSnapshot,
    auto_infer_verifiers_from_task,
    combine_verifiers,
    require_artifact_file,
    require_citations,
    require_live_grounding,
    require_regex_match,
)
from deepagent_harness.agent.s8_harness import run_harness
from deepagent_harness.config import HarnessConfig


class ScriptedFakeModel(FakeMessagesListChatModel):
    """Fake model supporting bind_tools across multi-attempt harness runs."""

    def bind_tools(self, tools, **kwargs):  # type: ignore[no-untyped-def]
        return self


def test_auto_infer_verifiers_detects_artifacts_pngs_and_grounding(tmp_path: Path) -> None:
    task = (
        "Research https://example.com, save a screenshot to proof_shot.png, "
        "and write a cited summary to /artifacts/summary.md."
    )
    vf = auto_infer_verifiers_from_task(task)

    empty_snap = HarnessAttemptSnapshot(
        task=task,
        answer="I totally checked it, trust me!",
        tool_events=[],
        artifacts_dir=tmp_path,
        visited_urls=[],
        saved_screenshots=[],
        ram_files={},
        requests_used=1,
        max_requests=15,
    )
    res = vf(empty_snap)
    assert res.passed is False
    # Caught ALL 3 missing requirements in a single pass!
    assert len(res.failed_checks) >= 3
    assert any("grounding" in c.lower() for c in res.failed_checks)
    assert any("proof_shot.png" in c for c in res.failed_checks)
    assert any("summary.md" in c for c in res.failed_checks)


def test_in_thread_retry_catches_hallucination_preserves_scratch_and_recovers(tmp_path: Path) -> None:
    """Proves Tejas Kumar's verify lesson + our stateful LangGraph twist:
    - Attempt 1: Coordinator writes `/scratch/plan_note.md`, then lazily hallucinates an answer
      WITHOUT calling any web/browser subagent or writing `/artifacts/hn.md`.
    - `verify` catches the failure (`passed=False`) and triggers Attempt 2 ON THE SAME THREAD.
    - Attempt 2: Coordinator reads its existing `/scratch/plan_note.md` from Attempt 1,
      delegates to `browser-operator` to inspect a real page, writes `/artifacts/hn.md` with
      citation + points, and passes verification (`attempts == 2`, `browser_closed_cleanly == True`)!
    """
    artifacts_dir = tmp_path / "artifacts"
    cfg = HarnessConfig(
        gemini_api_key="test-key",
        artifacts_dir=artifacts_dir,
        max_model_calls=15,
        max_rpm=0,
        max_attempts=2,
    )

    html_page = "<html><head><title>HN Test</title></head><body>#1 Story: DeepAgents 1.0 (342 points)</body></html>"
    data_url = f"data:text/html,{quote(html_page)}"

    coord_model = ScriptedFakeModel(
        responses=[
            # --- ATTEMPT 1: writes /scratch/plan_note.md, then hallucinates without grounding! ---
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c_scratch",
                        "name": "write_file",
                        "args": {
                            "file_path": "/scratch/plan_note.md",
                            "content": "Target story metric: exact point score",
                        },
                    }
                ],
            ),
            AIMessage(content="The #1 story is 'Some Hallucinated Story' (no tools used!)."),
            # --- ATTEMPT 2 (In-Thread Retry!): reads /scratch/plan_note.md from Attempt 1, delegates & saves artifact! ---
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c_read_scratch",
                        "name": "read_file",
                        "args": {"file_path": "/scratch/plan_note.md"},
                    },
                    {
                        "id": "c_delegate",
                        "name": "task",
                        "args": {
                            "subagent_type": "browser-operator",
                            "description": "Open test page and read top story points",
                        },
                    },
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c_save_art",
                        "name": "write_file",
                        "args": {
                            "file_path": "/artifacts/hn.md",
                            "content": "# Verified Top Story\nDeepAgents 1.0 — 342 points\nSource: https://news.ycombinator.com\n",
                        },
                    }
                ],
            ),
            AIMessage(content="Verified #1 story: DeepAgents 1.0 with 342 points (https://news.ycombinator.com)."),
        ]
    )

    browser_model = ScriptedFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "b_nav", "name": "browser_navigate", "args": {"url": data_url}},
                    {"id": "b_txt", "name": "browser_get_page_text", "args": {}},
                ],
            ),
            AIMessage(content="Page shows: #1 Story: DeepAgents 1.0 (342 points)."),
        ]
    )
    researcher_model = ScriptedFakeModel(responses=[AIMessage(content="Idle.")])

    verifier = combine_verifiers(
        require_live_grounding(),
        require_artifact_file("hn.md"),
        require_citations(min_urls=1, check_artifact="hn.md"),
        require_regex_match(r"\b\d+\s+points\b", "numeric point score"),
    )

    result = run_harness(
        "Check top story and write /artifacts/hn.md",
        config=cfg,
        verify=verifier,
        hitl_enabled=False,
        allow_data_urls=True,
        coordinator_model=coord_model,
        browser_model=browser_model,
        researcher_model=researcher_model,
        quiet=True,
    )

    assert result.attempts == 2
    assert result.verification.passed is True
    assert result.browser_closed_cleanly is True
    assert "/scratch/plan_note.md" in result.ram_files
    assert (artifacts_dir / "hn.md").exists()
    assert result.requests_used <= 15
