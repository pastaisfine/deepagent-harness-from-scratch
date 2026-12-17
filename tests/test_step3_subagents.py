"""Step 3 tests: two specialized subagents, AGENTS.md memory loading, and shared /scratch/ handoff."""

from __future__ import annotations

from pathlib import Path

from deepagents import create_deep_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from deepagent_harness.agent.s2_environment import ComputerBrowserSession
from deepagent_harness.agent.s4_backends import build_hybrid_backend
from deepagent_harness.agent.s5_subagents import build_context_middleware, build_subagents
from deepagent_harness.config import PROJECT_ROOT, HarnessConfig


class InspectingFakeModel(FakeMessagesListChatModel):
    """Deterministic fake model that records bound tool names."""

    bound_tool_names: list[str] = []

    def bind_tools(self, tools, **kwargs):  # type: ignore[no-untyped-def]
        names: list[str] = []
        for t in tools:
            name = getattr(t, "name", None) or (t.get("name") if isinstance(t, dict) else str(t))
            names.append(name)
        object.__setattr__(self, "bound_tool_names", names)
        return self


def test_subagent_tool_isolation_and_shared_scratch_handoff(tmp_path: Path) -> None:
    cfg = HarnessConfig(gemini_api_key="test-key", artifacts_dir=tmp_path / "artifacts")
    backend = build_hybrid_backend(cfg.artifacts_dir)
    session = ComputerBrowserSession(headless=True, artifacts_dir=cfg.artifacts_dir)

    # 1. Coordinator delegates to `web-researcher`, then reads `/scratch/sub_note.md` written by subagent!
    coord_model = InspectingFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_task_1",
                        "name": "task",
                        "args": {
                            "subagent_type": "web-researcher",
                            "description": "Research deepagents and save note to /scratch/sub_note.md",
                        },
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_read_1",
                        "name": "read_file",
                        "args": {"file_path": "/scratch/sub_note.md"},
                    }
                ],
            ),
            AIMessage(content="Synthesized report from subagent scratch file!"),
        ]
    )

    # 2. `web-researcher` writes to shared `/scratch/sub_note.md` in RAM StateBackend
    researcher_model = InspectingFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "sub_write_1",
                        "name": "write_file",
                        "args": {
                            "file_path": "/scratch/sub_note.md",
                            "content": "deepagents=0.7.53 (https://pypi.org/project/deepagents/)",
                        },
                    }
                ],
            ),
            AIMessage(content="Saved findings to /scratch/sub_note.md."),
        ]
    )
    browser_model = InspectingFakeModel(responses=[AIMessage(content="Browser idle.")])

    subagents = build_subagents(
        session,
        config=cfg,
        researcher_model=researcher_model,
        browser_model=browser_model,
    )
    assert [s["name"] for s in subagents] == ["web-researcher", "browser-operator"]

    context_mw = build_context_middleware(coord_model, backend, project_root=PROJECT_ROOT)
    agent = create_deep_agent(
        model=coord_model,
        tools=[],
        subagents=subagents,
        backend=backend,
        middleware=context_mw,
        checkpointer=InMemorySaver(),
    )

    run_cfg = {"configurable": {"thread_id": "test-step3"}}
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "Run research"}]},
        config=run_cfg,
    )

    # Coordinator has planning, compaction, and subagent delegation — NOT raw browser/search tools!
    assert "task" in coord_model.bound_tool_names
    assert "write_todos" in coord_model.bound_tool_names
    assert "compact_conversation" in coord_model.bound_tool_names
    assert "browser_screenshot" not in coord_model.bound_tool_names
    assert "web_search" not in coord_model.bound_tool_names

    # `web-researcher` had `web_search` and `read_webpage_markdown`, NOT `browser_screenshot`!
    assert "web_search" in researcher_model.bound_tool_names
    assert "read_webpage_markdown" in researcher_model.bound_tool_names
    assert "browser_screenshot" not in researcher_model.bound_tool_names

    # Shared `/scratch/sub_note.md` written inside subagent persisted to parent RAM state!
    state = agent.get_state(run_cfg)
    ram_files = state.values.get("files") or {}
    assert "/scratch/sub_note.md" in ram_files

    # AGENTS.md was loaded into memory_contents by MemoryMiddleware!
    memory_contents = state.values.get("memory_contents") or {}
    assert "/AGENTS.md" in memory_contents
    assert "Context Quarantine" in memory_contents["/AGENTS.md"]
    assert "Synthesized report" in result["messages"][-1].text
