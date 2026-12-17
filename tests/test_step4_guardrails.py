"""Step 4 tests: URL/SSRF guardrails, viewport coordinate bounds, call-limit middleware, and HITL approve/reject."""

from __future__ import annotations

from pathlib import Path

from deepagents import create_deep_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from deepagent_harness.agent.s2_environment import ComputerBrowserSession
from deepagent_harness.agent.s3_tools import create_browser_tools
from deepagent_harness.agent.s6_guardrails import (
    DomainAndBoundsMiddleware,
    GuardrailViolation,
    PipelineBudgetMiddleware,
    SharedPipelineBudget,
    build_resume_command,
    validate_url_safety,
    validate_xy_bounds,
)


class AlwaysLoopingFakeModel(FakeMessagesListChatModel):
    """Fake model that tries to call a tool endlessly unless stopped by a guardrail."""

    def bind_tools(self, tools, **kwargs):  # type: ignore[no-untyped-def]
        return self


def test_url_safety_blocks_ssrf_and_local_schemes() -> None:
    assert validate_url_safety("https://news.ycombinator.com") is None
    assert validate_url_safety("http://example.com/docs") is None

    # Dangerous schemes
    assert "blocked" in (validate_url_safety("file:///etc/passwd") or "")
    assert "blocked" in (validate_url_safety("javascript:alert(1)") or "")

    # Loopback, localhost, private LAN, cloud metadata SSRF
    assert "blocked" in (validate_url_safety("http://localhost:8080/admin") or "")
    assert "blocked" in (validate_url_safety("http://127.0.0.1:11434") or "")
    assert "blocked" in (validate_url_safety("http://192.168.1.10/router") or "")
    assert "blocked" in (validate_url_safety("http://169.254.169.254/latest/meta-data") or "")

    # Custom blocked domain
    assert "blocked-domains" in (
        validate_url_safety("https://sub.evil.example/x", blocked_domains={"evil.example"}) or ""
    )


def test_xy_bounds_guardrail() -> None:
    assert validate_xy_bounds(640, 400, viewport_width=1280, viewport_height=800) is None
    assert validate_xy_bounds(0, 800, viewport_width=1280, viewport_height=800) is None
    assert "outside" in (validate_xy_bounds(1500, 200) or "")
    assert "outside" in (validate_xy_bounds(200, -10) or "")


def test_domain_and_bounds_middleware_blocks_tool_execution() -> None:
    executed_calls: list[str] = []
    violations: list[GuardrailViolation] = []

    @tool
    def browser_navigate(url: str) -> str:
        """Open URL."""
        executed_calls.append(f"nav:{url}")
        return f"Opened {url}"

    @tool
    def browser_click_at(x: int, y: int) -> str:
        """Click XY."""
        executed_calls.append(f"click:{x},{y}")
        return f"Clicked {x},{y}"

    model = AlwaysLoopingFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "browser_navigate", "args": {"url": "file:///etc/passwd"}},
                    {"id": "c2", "name": "browser_click_at", "args": {"x": 9999, "y": 50}},
                    {"id": "c3", "name": "browser_navigate", "args": {"url": "https://example.com"}},
                ],
            ),
            AIMessage(content="Finished checking guardrails."),
        ]
    )

    agent = create_deep_agent(
        model=model,
        tools=[browser_navigate, browser_click_at],
        middleware=[DomainAndBoundsMiddleware(violations_sink=violations)],
    )
    res = agent.invoke({"messages": [{"role": "user", "content": "test"}]})

    # The 2 unsafe calls NEVER executed; only the safe https://example.com call ran!
    assert executed_calls == ["nav:https://example.com"]
    assert len(violations) == 2
    tool_msgs = [m for m in res["messages"] if isinstance(m, ToolMessage)]
    blocked_msgs = [m.text for m in tool_msgs if "[GUARDRAIL BLOCKED" in m.text]
    assert len(blocked_msgs) == 2


def test_model_call_limit_halts_runaway_loop() -> None:
    @tool
    def noop_tool() -> str:
        """Do nothing."""
        return "ok"

    # Provide 20 tool-calling turns, but cap ModelCallLimitMiddleware at run_limit=3
    spam_responses = [
        AIMessage(content="", tool_calls=[{"id": f"loop_{i}", "name": "noop_tool", "args": {}}])
        for i in range(20)
    ]
    agent = create_deep_agent(
        model=AlwaysLoopingFakeModel(responses=spam_responses),
        tools=[noop_tool],
        middleware=[ModelCallLimitMiddleware(run_limit=3, exit_behavior="end")],
    )
    res = agent.invoke({"messages": [{"role": "user", "content": "loop forever"}]})
    ai_turns = [m for m in res["messages"] if isinstance(m, AIMessage) and m.tool_calls]
    assert len(ai_turns) <= 3


def test_hitl_interrupt_approve_and_reject_inside_subagent(tmp_path: Path) -> None:
    submitted: list[str] = []

    @tool
    def browser_submit_or_confirm(x: int, y: int, action_summary: str) -> str:
        """Submit state-changing action."""
        submitted.append(action_summary)
        return f"Executed: {action_summary}"

    # Case A: Human REJECTS -> tool must NOT execute!
    coord_reject = AlwaysLoopingFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "t1", "name": "task", "args": {"subagent_type": "browser-operator", "description": "submit"}}
                ],
            ),
            AIMessage(content="Coordinator saw rejection."),
        ]
    )
    brow_reject = AlwaysLoopingFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "b1",
                        "name": "browser_submit_or_confirm",
                        "args": {"x": 200, "y": 150, "action_summary": "Delete account"},
                    }
                ],
            ),
            AIMessage(content="Aborted submit per user rejection."),
        ]
    )
    agent_reject = create_deep_agent(
        model=coord_reject,
        tools=[],
        subagents=[
            {
                "name": "browser-operator",
                "description": "browser",
                "model": brow_reject,
                "tools": [browser_submit_or_confirm],
                "interrupt_on": {"browser_submit_or_confirm": True},
            }
        ],
        checkpointer=InMemorySaver(),
    )
    cfg_r = {"configurable": {"thread_id": "hitl-reject"}}
    agent_reject.invoke({"messages": [{"role": "user", "content": "go"}]}, config=cfg_r)
    st = agent_reject.get_state(cfg_r)
    assert len(st.interrupts) == 1

    resume_reject = build_resume_command(st.interrupts, decider=lambda _req: (False, "Too risky!"))
    agent_reject.invoke(resume_reject, config=cfg_r)
    assert submitted == []  # Never executed!

    # Case B: Human APPROVES -> tool executes!
    coord_approve = AlwaysLoopingFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "t2", "name": "task", "args": {"subagent_type": "browser-operator", "description": "submit"}}
                ],
            ),
            AIMessage(content="Coordinator confirmed submit."),
        ]
    )
    brow_approve = AlwaysLoopingFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "b2",
                        "name": "browser_submit_or_confirm",
                        "args": {"x": 200, "y": 150, "action_summary": "Submit search query"},
                    }
                ],
            ),
            AIMessage(content="Submitted search query."),
        ]
    )
    agent_approve = create_deep_agent(
        model=coord_approve,
        tools=[],
        subagents=[
            {
                "name": "browser-operator",
                "description": "browser",
                "model": brow_approve,
                "tools": [browser_submit_or_confirm],
                "interrupt_on": {"browser_submit_or_confirm": True},
            }
        ],
        checkpointer=InMemorySaver(),
    )
    cfg_a = {"configurable": {"thread_id": "hitl-approve"}}
    agent_approve.invoke({"messages": [{"role": "user", "content": "go"}]}, config=cfg_a)
    st_a = agent_approve.get_state(cfg_a)
    assert len(st_a.interrupts) == 1

    resume_approve = build_resume_command(st_a.interrupts, decider=lambda _req: (True, ""))
    agent_approve.invoke(resume_approve, config=cfg_a)
    assert submitted == ["Submit search query"]


def test_proof_without_guardrail_chromium_reads_local_file_with_guardrail_blocked(tmp_path: Path) -> None:
    """Empirical proof: Chromium does NOT filter `file://` on its own — our guardrail does!"""
    secret_file = tmp_path / "private_keys.txt"
    secret_file.write_text("SUPER_SECRET_SSH_KEY_12345")
    file_url = f"file://{secret_file}"

    with ComputerBrowserSession(headless=True, artifacts_dir=tmp_path) as session:
        raw_tools = {t.name: t for t in create_browser_tools(session)}

        # 1. WITHOUT guardrail middleware: Chromium happily opens `file://` and leaks local disk data!
        raw_tools["browser_navigate"].invoke({"url": file_url})
        leaked_text = raw_tools["browser_get_page_text"].invoke({})
        assert "SUPER_SECRET_SSH_KEY_12345" in leaked_text

    # 2. WITH `DomainAndBoundsMiddleware`: even when the LLM outputs a `file://` tool call,
    #    Playwright NEVER visits the URL (`visited_urls == []`)!
    with ComputerBrowserSession(headless=True, artifacts_dir=tmp_path) as guarded_session:
        violations: list[GuardrailViolation] = []
        tricked_model = AlwaysLoopingFakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "leak1", "name": "browser_navigate", "args": {"url": file_url}},
                    ],
                ),
                AIMessage(content="Blocked as expected."),
            ]
        )
        guarded_agent = create_deep_agent(
            model=tricked_model,
            tools=create_browser_tools(guarded_session),
            middleware=[DomainAndBoundsMiddleware(violations_sink=violations)],
        )
        guarded_agent.invoke({"messages": [{"role": "user", "content": "read secret"}]})

        assert guarded_session.visited_urls == []
        assert len(violations) == 1
        assert "file://" in violations[0].reason


def test_shared_pipeline_budget_caps_total_requests_across_coordinator_and_subagent() -> None:
    """Proves Coordinator + Subagents share ONE global request limit (never `15 + 10 + 10 = 35`)."""
    actual_llm_calls = 0

    class CountingFakeModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):  # type: ignore[no-untyped-def]
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[no-untyped-def]
            nonlocal actual_llm_calls
            actual_llm_calls += 1
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    @tool
    def ping() -> str:
        """Ping."""
        return "pong"

    # Global budget = 4 total requests across BOTH Coordinator and Subagent!
    shared_budget = SharedPipelineBudget(max_requests=4, max_rpm=0)

    coord = CountingFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"id": "t1", "name": "task", "args": {"subagent_type": "worker", "description": "spam"}}],
            ),
            *[
                AIMessage(content="", tool_calls=[{"id": f"c_{i}", "name": "ping", "args": {}}])
                for i in range(10)
            ],
        ]
    )
    sub = CountingFakeModel(
        responses=[
            AIMessage(content="", tool_calls=[{"id": f"s_{i}", "name": "ping", "args": {}}])
            for i in range(10)
        ]
    )

    agent = create_deep_agent(
        model=coord,
        tools=[ping],
        middleware=[PipelineBudgetMiddleware(shared_budget, agent_label="coordinator")],
        subagents=[
            {
                "name": "worker",
                "description": "worker",
                "model": sub,
                "tools": [ping],
                "middleware": [PipelineBudgetMiddleware(shared_budget, agent_label="worker")],
            }
        ],
    )
    res = agent.invoke({"messages": [{"role": "user", "content": "run"}]})

    # Combined Coordinator + Subagent LLM calls NEVER exceeded 4!
    assert actual_llm_calls == 4
    assert shared_budget.used_requests == 4
    assert shared_budget.budget_exhausted_events >= 1
    assert "PIPELINE REQUEST CAP REACHED: 4/4" in res["messages"][-1].text


def test_rpm_pacer_sleeps_when_burst_exceeds_max_rpm() -> None:
    now = 100.0
    slept: list[float] = []

    def fake_clock() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        slept.append(round(seconds, 2))
        now += seconds

    budget = SharedPipelineBudget(
        max_requests=15,
        max_rpm=3,
        window_seconds=60.0,
        clock=fake_clock,
        sleeper=fake_sleep,
    )

    # First 3 requests at t=100, t=105, t=110 -> within 3 RPM, zero sleep!
    assert budget.try_acquire() == (True, 1)
    now += 5.0
    assert budget.try_acquire() == (True, 2)
    now += 5.0
    assert budget.try_acquire() == (True, 3)
    assert slept == []

    # 4th request at t=110 (only 10s since request #1 at t=100) -> sleeps 50.05s!
    assert budget.try_acquire() == (True, 4)
    assert slept == [50.05]

