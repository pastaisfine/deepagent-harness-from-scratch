"""Step 6 prep: quota protection — shared on-disk RPM window + Gemini 429 wait-and-retry."""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage

from deepagent_harness.agent.s6_guardrails import (
    PipelineBudgetMiddleware,
    SharedPipelineBudget,
    is_rate_limit_error,
    is_transient_server_error,
    parse_retry_delay,
)

_429_MSG = (
    "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota "
    "... Please retry in 2.5s.', 'details': [{'retryDelay': '2s'}]}}"
)


class FakeTime:
    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start
        self.slept: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(round(seconds, 2))
        self.now += seconds


class FakeClientError(Exception):
    code = 429


class FakeRateLimitError(Exception):
    """Mimics langchain_google_genai's GoogleRateLimitError wrapping a ClientError."""


def _budget(ft: FakeTime, state_file: Path | None, **kw) -> SharedPipelineBudget:  # type: ignore[no-untyped-def]
    return SharedPipelineBudget(
        max_requests=15,
        max_rpm=kw.pop("max_rpm", 3),
        state_file=state_file,
        clock=ft.clock,
        sleeper=ft.sleep,
        **kw,
    )


def test_rpm_window_is_shared_across_runs_via_state_file(tmp_path: Path) -> None:
    """Run A uses 3/3 RPM; Run B (a brand-new budget = a new process) must wait, not burst."""
    ft = FakeTime()
    state = tmp_path / "rpm.json"

    run_a = _budget(ft, state)
    for _ in range(3):
        assert run_a.try_acquire()[0]
    assert ft.slept == []

    ft.now += 10.0
    run_b = _budget(ft, state)  # fresh per-run counter, but same on-disk window
    assert run_b.try_acquire() == (True, 1)
    assert ft.slept == [50.05]  # waited for Run A's oldest call to leave the 60s window


def test_without_state_file_each_run_starts_blind(tmp_path: Path) -> None:
    """The old behaviour (what crashed `--demo compare`): a new run forgets prior calls."""
    ft = FakeTime()
    run_a = _budget(ft, None)
    for _ in range(3):
        run_a.try_acquire()
    run_b = _budget(ft, None)
    run_b.try_acquire()
    assert ft.slept == []


def test_rate_limit_detection_and_delay_parsing() -> None:
    wrapped = FakeRateLimitError("Error calling model (RESOURCE_EXHAUSTED)")
    wrapped.__cause__ = FakeClientError(_429_MSG)
    assert is_rate_limit_error(wrapped)
    assert is_rate_limit_error(FakeClientError("boom"))
    assert not is_rate_limit_error(ValueError("400 INVALID_ARGUMENT"))
    assert parse_retry_delay(FakeClientError(_429_MSG)) == 2.5


def test_middleware_waits_out_429_then_retries_successfully(tmp_path: Path) -> None:
    ft = FakeTime()
    budget = _budget(ft, tmp_path / "rpm.json", max_rpm=0)
    mw = PipelineBudgetMiddleware(budget, agent_label="coordinator")

    calls = {"n": 0}

    def handler(_req):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 1:
            raise FakeClientError(_429_MSG)
        return AIMessage(content="ok")

    result = mw.wrap_model_call(None, handler)
    assert isinstance(result, AIMessage) and result.content == "ok"
    assert calls["n"] == 2
    assert ft.slept == [3.5]  # Google's 2.5s retryDelay + 1s safety margin
    assert budget.rate_limit_hits == 1
    assert budget.used_requests == 2  # the 429'd call still counts against the run cap


def test_middleware_stops_gracefully_on_daily_quota_style_delay(tmp_path: Path) -> None:
    ft = FakeTime()
    budget = _budget(ft, tmp_path / "rpm.json", max_rpm=0, max_rate_limit_wait=90.0)
    mw = PipelineBudgetMiddleware(budget, agent_label="coordinator")

    def handler(_req):  # type: ignore[no-untyped-def]
        raise FakeClientError("429 RESOURCE_EXHAUSTED. Please retry in 3600s.")

    result = mw.wrap_model_call(None, handler)
    assert "[GEMINI RATE LIMIT" in result.content
    assert ft.slept == []  # did NOT sleep for an hour


def test_middleware_gives_up_after_max_retries(tmp_path: Path) -> None:
    ft = FakeTime()
    budget = _budget(ft, tmp_path / "rpm.json", max_rpm=0, max_rate_limit_retries=2)
    mw = PipelineBudgetMiddleware(budget, agent_label="worker")

    def handler(_req):  # type: ignore[no-untyped-def]
        raise FakeClientError(_429_MSG)

    result = mw.wrap_model_call(None, handler)
    assert "still rate-limited after 2 retries" in result.content
    assert ft.slept == [3.5, 3.5]


def test_non_rate_limit_errors_still_raise(tmp_path: Path) -> None:
    budget = _budget(FakeTime(), None, max_rpm=0)
    mw = PipelineBudgetMiddleware(budget)

    def handler(_req):  # type: ignore[no-untyped-def]
        raise ValueError("400 INVALID_ARGUMENT")

    try:
        mw.wrap_model_call(None, handler)
    except ValueError:
        pass
    else:
        raise AssertionError("non-429 errors must propagate")


def test_per_model_rpm_buckets_and_429_cooldown_are_isolated(tmp_path: Path) -> None:
    """Filling Gemma 4's RPM bucket or triggering a Gemma 429 must NOT slow down Gemini."""
    ft = FakeTime()
    budget = SharedPipelineBudget(
        max_requests=25,
        max_rpm=2,
        model_rpm_limits={"gemini-3.5-flash-lite": 2, "gemma-4-31b-it": 2},
        model_state_files={
            "gemini-3.5-flash-lite": tmp_path / "rpm-gemini.json",
            "gemma-4-31b-it": tmp_path / "rpm-gemma.json",
        },
        clock=ft.clock,
        sleeper=ft.sleep,
    )

    # Fill Gemma's 2-RPM bucket completely and even record a 30s 429 cooldown on Gemma
    assert budget.try_acquire("gemma-4-31b-it") == (True, 1)
    assert budget.try_acquire("gemma-4-31b-it") == (True, 2)
    budget.block_for(30.0, 1, model_name="gemma-4-31b-it")
    assert ft.slept == []

    # Gemini still has a fresh bucket -> 0 sleep!
    assert budget.try_acquire("gemini-3.5-flash-lite") == (True, 3)
    assert budget.try_acquire("gemini-3.5-flash-lite") == (True, 4)
    assert ft.slept == []
    assert budget.used_by_model == {"gemma-4-31b-it": 2, "gemini-3.5-flash-lite": 2}

    # Next Gemma call MUST honour its 30s cooldown (plus remaining window wait to 60.05s)
    assert budget.try_acquire("gemma-4-31b-it") == (True, 5)
    assert sum(ft.slept) >= 60.0


def test_middleware_retries_transient_503_then_succeeds() -> None:
    class Fake503Error(Exception):
        code = 503

    ft = FakeTime()
    budget = SharedPipelineBudget(
        max_requests=25,
        max_rpm=0,
        max_transient_retries=2,
        transient_backoff_seconds=5.0,
        clock=ft.clock,
        sleeper=ft.sleep,
    )
    mw = PipelineBudgetMiddleware(budget, agent_label="subagent:browser", model_name="gemma-4-31b-it")

    calls = {"n": 0}

    def handler(_req):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 1:
            raise Fake503Error("503 UNAVAILABLE. This model is currently experiencing high demand.")
        return AIMessage(content="recovered")

    assert is_transient_server_error(Fake503Error("503 UNAVAILABLE"))
    assert not is_transient_server_error(FakeClientError(_429_MSG))

    res = mw.wrap_model_call(None, handler)
    assert isinstance(res, AIMessage) and res.content == "recovered"
    assert calls["n"] == 2
    assert ft.slept == [5.0]
    assert budget.transient_error_hits == 1

