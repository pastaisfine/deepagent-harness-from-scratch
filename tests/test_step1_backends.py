"""Step 1 tests: config, Gemini model builder, and hybrid RAM/disk backend routing."""

from __future__ import annotations

from pathlib import Path

from deepagents import create_deep_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from deepagent_harness.agent.s1_model import (
    build_gemini_model,
    model_for_role,
    normalize_thinking_level,
    thinking_for_role,
)
from deepagent_harness.agent.s4_backends import build_hybrid_backend
from deepagent_harness.config import HarnessConfig


def test_role_thinking_levels() -> None:
    cfg = HarnessConfig(gemini_api_key="test-key")
    assert model_for_role("coordinator", cfg) == "gemini-3.5-flash-lite"
    assert model_for_role("browser", cfg) == "gemini-3.5-flash-lite"
    assert model_for_role("researcher", cfg) == "gemini-3.1-flash-lite"
    assert cfg.all_models == ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")

    assert thinking_for_role("coordinator", cfg) == "medium"
    assert thinking_for_role("browser", cfg) == "medium"
    assert thinking_for_role("researcher", cfg) == "minimal"

    # Model-specific thinking clamping prevents 400 INVALID_ARGUMENT errors:
    assert normalize_thinking_level("gemini-4-hydrogen", "minimal") == "low"
    assert normalize_thinking_level("gemini-3.8-flash", "minimal") == "low"
    assert normalize_thinking_level("gemma-4-31b-it", "low") == "minimal"
    assert normalize_thinking_level("gemma-4-31b-it", "medium") == "high"
    assert normalize_thinking_level("gemini-3.5-flash-lite", "minimal") == "minimal"
    assert normalize_thinking_level("gemini-3.1-flash-lite", "minimal") == "minimal"

    coord_model = build_gemini_model("coordinator", config=cfg)
    assert coord_model.model == "gemini-3.5-flash-lite"
    assert coord_model.reasoning_effort == "medium"
    assert coord_model.timeout == 45.0
    assert coord_model.max_retries == 1

    researcher_model = build_gemini_model("researcher", config=cfg)
    assert researcher_model.model == "gemini-3.1-flash-lite"
    assert researcher_model.reasoning_effort == "minimal"
    assert researcher_model.timeout == 45.0


def test_hybrid_backend_routes_scratch_to_ram_and_artifacts_to_disk(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    backend = build_hybrid_backend(artifacts_dir)

    # Simulate a 2-turn tool run using a deterministic fake model:
    # Turn 1: agent writes /scratch/notes.md (RAM) and /artifacts/final.md (Disk)
    # Turn 2: agent finishes
    responses = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call_1",
                    "name": "write_file",
                    "args": {
                        "file_path": "/scratch/notes.md",
                        "content": "ephemeral scratchpad note",
                    },
                },
                {
                    "id": "call_2",
                    "name": "write_file",
                    "args": {
                        "file_path": "/artifacts/final.md",
                        "content": "# Final Deliverable\nSaved on disk!",
                    },
                },
            ],
        ),
        AIMessage(content="Done!"),
    ]

    class ToolAwareFakeModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):  # type: ignore[no-untyped-def]
            return self

    agent = create_deep_agent(
        model=ToolAwareFakeModel(responses=responses),
        backend=backend,
        checkpointer=InMemorySaver(),
    )

    run_cfg = {"configurable": {"thread_id": "test-thread-1"}}
    agent.invoke({"messages": [{"role": "user", "content": "test routing"}]}, config=run_cfg)

    # 1. /artifacts/final.md MUST exist on real disk
    saved_artifact = artifacts_dir / "final.md"
    assert saved_artifact.exists()
    assert "Saved on disk!" in saved_artifact.read_text()

    # 2. /scratch/notes.md MUST NOT exist anywhere on real disk, only in LangGraph RAM state!
    assert not (tmp_path / "scratch" / "notes.md").exists()
    assert not (artifacts_dir / "scratch" / "notes.md").exists()

    state = agent.get_state(run_cfg)
    ram_files = state.values.get("files") or {}
    assert "/scratch/notes.md" in ram_files
