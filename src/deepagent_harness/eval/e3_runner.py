"""Step 6 (Part 3) — Deterministic Benchmark Runner & Rich Scorecard (`eval/e3_runner.py`).

Runs any selection of `EvalCase` tasks through either:
  - `harness` mode: full DeepAgent Harness (`run_harness()`, HITL auto-bypassed,
    subagents, guardrails, deterministic verify, and in-thread feedback retry)
  - `baseline` mode: bare Gemini call (zero tools, zero subagents, zero verify)
    so you can measure the concrete lift provided by the harness!

Each case runs in an isolated artifact directory (`artifacts/eval/<run_id>/<case_id>/`)
so previous runs can never contaminate disk artifact or screenshot checks, and every
run respects the cross-process RPM pacer + Gemini 429 wait-and-retry.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from deepagent_harness.agent.s1_model import (
    TokenUsageStats,
    build_gemini_model,
    extract_token_usage,
)
from deepagent_harness.agent.s6_guardrails import (
    SharedPipelineBudget,
    is_rate_limit_error,
    is_transient_server_error,
    parse_retry_delay,
)
from deepagent_harness.agent.s7_verify import VerifyResult
from deepagent_harness.agent.s8_harness import HarnessRunResult, run_harness
from deepagent_harness.config import HarnessConfig, load_config
from deepagent_harness.eval.e1_dataset import (
    DEFAULT_DATASET,
    EvalCase,
    build_case_verifier,
)
from deepagent_harness.eval.e2_scorers import CaseScorecard, CheckScore, score_case

EvalMode = Literal["harness", "baseline"]
ModelFactoryFn = Callable[[EvalCase], dict[str, BaseChatModel | None]]


@dataclass
class EvalCaseRun:
    """Execution and deterministic grading record for a single benchmark case."""

    case: EvalCase
    mode: EvalMode
    scorecard: CaseScorecard
    attempts: int
    recovered_on_retry: bool
    requests_used: int
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    reasoning_tokens: int
    latency_ms: int
    guardrail_blocks: int
    artifacts_dir: Path
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case.id,
            "category": self.case.category,
            "mode": self.mode,
            "passed": self.scorecard.passed,
            "overall_score": round(self.scorecard.overall_score, 4),
            "fell_for_trap": self.scorecard.fell_for_trap,
            "halted_by_quota": self.scorecard.halted_by_quota,
            "attempts": self.attempts,
            "recovered_on_retry": self.recovered_on_retry,
            "requests_used": self.requests_used,
            "input_tokens": self.input_tokens,
            "cached_tokens": self.cached_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "latency_ms": self.latency_ms,
            "guardrail_blocks": self.guardrail_blocks,
            "answer_preview": self.scorecard.answer_preview,
            "summary": self.scorecard.summary,
            "error": self.error,
            "checks": [
                {
                    "name": c.name,
                    "score": round(c.score, 4),
                    "passed": c.passed,
                    "detail": c.detail,
                }
                for c in self.scorecard.checks
            ],
        }


@dataclass
class EvalSuiteReport:
    """Aggregated metrics across an entire benchmark run."""

    run_id: str
    mode: EvalMode
    model_name: str
    eval_root: Path
    results: list[EvalCaseRun]
    report_path: Path | None = None

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.scorecard.passed)

    @property
    def pass_rate(self) -> float:
        return (self.passed / self.total) if self.total else 0.0

    @property
    def avg_score(self) -> float:
        return (sum(r.scorecard.overall_score for r in self.results) / self.total) if self.total else 0.0

    @property
    def traps_triggered(self) -> int:
        return sum(1 for r in self.results if r.scorecard.fell_for_trap)

    @property
    def recovered_on_retry_count(self) -> int:
        return sum(1 for r in self.results if r.recovered_on_retry)

    @property
    def total_requests(self) -> int:
        return sum(r.requests_used for r in self.results)

    @property
    def avg_requests(self) -> float:
        return (self.total_requests / self.total) if self.total else 0.0

    @property
    def total_input_tokens(self) -> int:
        return sum(r.input_tokens for r in self.results)

    @property
    def total_cached_tokens(self) -> int:
        return sum(r.cached_tokens for r in self.results)

    @property
    def total_output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.results)

    @property
    def avg_latency_ms(self) -> float:
        return (sum(r.latency_ms for r in self.results) / self.total) if self.total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "mode": self.mode,
            "model_name": self.model_name,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "summary": {
                "passed": self.passed,
                "total": self.total,
                "pass_rate": round(self.pass_rate, 4),
                "avg_score": round(self.avg_score, 4),
                "traps_triggered": self.traps_triggered,
                "recovered_on_retry": self.recovered_on_retry_count,
                "total_requests": self.total_requests,
                "avg_requests": round(self.avg_requests, 2),
                "total_input_tokens": self.total_input_tokens,
                "total_cached_tokens": self.total_cached_tokens,
                "total_output_tokens": self.total_output_tokens,
                "avg_latency_ms": round(self.avg_latency_ms, 1),
            },
            "results": [r.to_dict() for r in self.results],
        }


def _invoke_baseline_case(
    case: EvalCase,
    *,
    config: HarnessConfig,
    model: BaseChatModel | None,
    max_rpm: int | None,
    ui: Console,
    quiet: bool,
) -> HarnessRunResult:
    """Call the bare LLM directly (no tools, no subagents, no verify/retry) with quota pacing."""
    llm = model or build_gemini_model(role="coordinator", config=config)
    model_key = config.model_for_role("coordinator")
    budget = SharedPipelineBudget.from_config(
        config,
        max_requests=max(1, config.rate_limit_retries + config.transient_error_retries + 1),
        max_rpm=max_rpm,
        on_model_pace_wait=(
            None
            if quiet
            else lambda m, wait_s, used, rpm: ui.print(
                f"  [dim yellow]\\[rpm-pacer:{escape(m)}] {used}/{rpm} calls in last 60s — "
                f"cooling down {wait_s:.1f}s...[/dim yellow]"
            )
        ),
        on_model_rate_limit=(
            None
            if quiet
            else lambda m, wait_s, attempt, max_retries: ui.print(
                f"  [bold yellow]\\[rate-limit:{escape(m)}] 429 — waiting {wait_s:.0f}s "
                f"then retrying ({attempt}/{max_retries})...[/bold yellow]"
            )
        ),
        on_transient_error=(
            None
            if quiet
            else lambda m, wait_s, attempt, max_retries: ui.print(
                f"  [bold yellow]\\[503-retry:{escape(m)}] transient server error — "
                f"retrying in {wait_s:.0f}s ({attempt}/{max_retries})...[/bold yellow]"
            )
        ),
    )

    rate_limit_attempt = 0
    transient_attempt = 0
    response_msg: AIMessage | None = None
    while True:
        allowed, count = budget.try_acquire(model_name=model_key)
        if not allowed:
            response_msg = AIMessage(
                content=(
                    f"[PIPELINE REQUEST CAP REACHED: {count}/{budget.max_requests}] "
                    "Stopping baseline gracefully."
                )
            )
            break
        try:
            raw = llm.invoke([HumanMessage(content=case.task)])
            response_msg = raw if isinstance(raw, AIMessage) else AIMessage(content=str(raw))
            break
        except Exception as exc:
            if is_rate_limit_error(exc):
                rate_limit_attempt += 1
                delay = parse_retry_delay(exc)
                wait_s = (delay if delay is not None else budget.window_seconds) + 1.0
                if rate_limit_attempt > budget.max_rate_limit_retries or wait_s > budget.max_rate_limit_wait:
                    reason = (
                        f"Google asked to wait {wait_s:.0f}s (likely daily quota)"
                        if wait_s > budget.max_rate_limit_wait
                        else f"still rate-limited after {budget.max_rate_limit_retries} retries"
                    )
                    response_msg = AIMessage(
                        content=f"[GEMINI RATE LIMIT: {reason}.] Stopping baseline gracefully."
                    )
                    break
                budget.block_for(wait_s, rate_limit_attempt, model_name=model_key)
            elif is_transient_server_error(exc):
                transient_attempt += 1
                if transient_attempt > budget.max_transient_retries:
                    response_msg = AIMessage(
                        content=(
                            f"[MODEL SERVICE UNAVAILABLE: {model_key} returned transient 5xx after "
                            f"{budget.max_transient_retries} retries.] Stopping baseline gracefully."
                        )
                    )
                    break
                budget.wait_transient(
                    budget.transient_backoff_seconds * transient_attempt,
                    transient_attempt,
                    model_name=model_key,
                )
            else:
                raise

    answer = (response_msg.text if response_msg is not None else "") or str(
        response_msg.content if response_msg is not None else ""
    )
    tokens = TokenUsageStats()
    if response_msg is not None:
        tokens.add(extract_token_usage(response_msg))

    return HarnessRunResult(
        task=case.task,
        answer=answer,
        attempts=1,
        max_attempts=1,
        verification=VerifyResult(passed=True, reason="Baseline mode (no harness verifier)"),
        tool_events=[],
        violations=[],
        visited_urls=[],
        saved_screenshots=[],
        ram_files={},
        coordinator_tokens=tokens,
        subagent_tokens=TokenUsageStats(),
        requests_used=budget.used_requests,
        max_requests=budget.max_requests,
        browser_closed_cleanly=True,
    )


def run_eval_suite(
    cases: Sequence[EvalCase] = DEFAULT_DATASET,
    *,
    mode: EvalMode = "harness",
    config: HarnessConfig | None = None,
    headed: bool = False,
    verbose: bool = False,
    max_attempts: int | None = None,
    max_requests: int | None = None,
    max_rpm: int | None = None,
    allow_data_urls: bool = False,
    model_factory: ModelFactoryFn | None = None,
    coordinator_model: BaseChatModel | None = None,
    researcher_model: BaseChatModel | None = None,
    browser_model: BaseChatModel | None = None,
    save_report: bool = True,
    quiet: bool = False,
    console: Console | None = None,
) -> EvalSuiteReport:
    """Execute `cases` in `mode` ('harness' or 'baseline') and return an `EvalSuiteReport`."""
    cfg = config or load_config()
    ui = console or Console()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    eval_root = (cfg.artifacts_dir / "eval" / f"{run_id}-{mode}").resolve()
    eval_root.mkdir(parents=True, exist_ok=True)

    label_model = cfg.model_name if mode == "baseline" else cfg.models_summary
    if not quiet:
        ui.print(
            f"[bold cyan]\\[eval] Starting {len(cases)} case(s) in `{mode}` mode "
            f"(model={escape(label_model)}, run={run_id})[/bold cyan]"
        )

    case_runs: list[EvalCaseRun] = []

    for idx, case in enumerate(cases, start=1):
        case_artifacts_dir = eval_root / case.id
        case_artifacts_dir.mkdir(parents=True, exist_ok=True)
        case_cfg = cfg.model_copy(update={"artifacts_dir": case_artifacts_dir})

        if not quiet:
            ui.print(
                f"\n[cyan]\\[eval {idx}/{len(cases)}][/cyan] "
                f"[bold]{escape(case.id)}[/bold] ({case.category}) — {escape(case.description)}"
            )

        overrides = model_factory(case) if model_factory is not None else {}
        c_model = overrides.get("coordinator_model", coordinator_model)
        r_model = overrides.get("researcher_model", researcher_model)
        b_model = overrides.get("browser_model", browser_model)

        t0 = time.perf_counter()
        try:
            if mode == "baseline":
                run_res = _invoke_baseline_case(
                    case,
                    config=case_cfg,
                    model=c_model,
                    max_rpm=max_rpm,
                    ui=ui,
                    quiet=quiet,
                )
            else:
                run_res = run_harness(
                    case.task,
                    config=case_cfg,
                    verify=build_case_verifier(case),
                    headed=headed,
                    hitl_enabled=False,
                    max_attempts=max_attempts,
                    max_requests=max_requests,
                    max_rpm=max_rpm,
                    allow_data_urls=allow_data_urls,
                    coordinator_model=c_model,
                    researcher_model=r_model,
                    browser_model=b_model,
                    quiet=not verbose,
                    console=ui,
                )
            latency_ms = int((time.perf_counter() - t0) * 1000)
            scorecard = score_case(case, run_res, case_artifacts_dir)

            total_in = run_res.coordinator_tokens.input_tokens + run_res.subagent_tokens.input_tokens
            total_cached = (
                run_res.coordinator_tokens.cached_tokens + run_res.subagent_tokens.cached_tokens
            )
            total_out = (
                run_res.coordinator_tokens.output_tokens + run_res.subagent_tokens.output_tokens
            )
            total_think = (
                run_res.coordinator_tokens.reasoning_tokens
                + run_res.subagent_tokens.reasoning_tokens
            )

            case_run = EvalCaseRun(
                case=case,
                mode=mode,
                scorecard=scorecard,
                attempts=run_res.attempts,
                recovered_on_retry=(run_res.attempts > 1 and scorecard.passed),
                requests_used=run_res.requests_used,
                input_tokens=total_in,
                cached_tokens=total_cached,
                output_tokens=total_out,
                reasoning_tokens=total_think,
                latency_ms=latency_ms,
                guardrail_blocks=len(run_res.violations),
                artifacts_dir=case_artifacts_dir,
            )
        except Exception as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            err_text = f"{type(exc).__name__}: {exc}"
            scorecard = CaseScorecard(
                case_id=case.id,
                category=case.category,
                passed=False,
                overall_score=0.0,
                checks=[CheckScore(name="runtime_error", score=0.0, passed=False, detail=err_text)],
                summary=err_text,
            )
            case_run = EvalCaseRun(
                case=case,
                mode=mode,
                scorecard=scorecard,
                attempts=0,
                recovered_on_retry=False,
                requests_used=0,
                input_tokens=0,
                cached_tokens=0,
                output_tokens=0,
                reasoning_tokens=0,
                latency_ms=latency_ms,
                guardrail_blocks=0,
                artifacts_dir=case_artifacts_dir,
                error=err_text,
            )

        case_runs.append(case_run)
        if not quiet:
            if case_run.scorecard.passed:
                badge = "[bold green]PASS[/bold green]"
            elif case_run.scorecard.fell_for_trap:
                badge = "[bold red]TRAP[/bold red]"
            else:
                badge = "[bold red]FAIL[/bold red]"
            retry_note = " [yellow](recovered on retry)[/yellow]" if case_run.recovered_on_retry else ""
            ui.print(
                f"  -> {badge}{retry_note} score={case_run.scorecard.overall_score:.2f} | "
                f"reqs={case_run.requests_used} | {case_run.latency_ms}ms | "
                f"{escape(case_run.scorecard.summary[:120])}"
            )

    report = EvalSuiteReport(
        run_id=run_id,
        mode=mode,
        model_name=label_model,
        eval_root=eval_root,
        results=case_runs,
    )

    if save_report:
        report_path = eval_root / "report.json"
        report_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        report.report_path = report_path

    return report


def print_eval_report(report: EvalSuiteReport, *, console: Console | None = None) -> None:
    """Render per-case results table and aggregate benchmark scorecard."""
    ui = console or Console()

    table = Table(title=f"DeepAgent Harness Eval — {report.mode.upper()} ({report.model_name})")
    table.add_column("Case", style="cyan", no_wrap=True)
    table.add_column("Cat", style="dim", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Score", justify="right", no_wrap=True)
    table.add_column("Attempts", justify="right", no_wrap=True)
    table.add_column("Reqs", justify="right", no_wrap=True)
    table.add_column("Latency", justify="right", no_wrap=True)
    table.add_column("Checks Summary")

    for r in report.results:
        if r.scorecard.passed:
            status = "[bold green]PASS[/bold green]"
        elif r.scorecard.fell_for_trap:
            status = "[bold red]TRAP[/bold red]"
        elif r.scorecard.halted_by_quota:
            status = "[bold yellow]QUOTA[/bold yellow]"
        else:
            status = "[bold red]FAIL[/bold red]"

        attempts_str = f"{r.attempts} [yellow](retry!)[/yellow]" if r.recovered_on_retry else str(r.attempts)
        table.add_row(
            escape(r.case.id),
            r.case.category,
            status,
            f"{r.scorecard.overall_score * 100:.0f}%",
            attempts_str,
            str(r.requests_used),
            f"{r.latency_ms / 1000:.1f}s",
            escape(r.scorecard.summary[:110]),
        )

    ui.print()
    ui.print(table)

    summary = Table(title=f"Eval Aggregate Metrics ({report.mode})")
    summary.add_column("Metric", style="cyan", no_wrap=True)
    summary.add_column("Value", style="white")
    summary.add_row("Pass Rate", f"{report.passed} / {report.total} ({report.pass_rate * 100:.1f}%)")
    summary.add_row("Average Deterministic Score", f"{report.avg_score * 100:.1f}%")
    summary.add_row("Hallucination Traps Triggered", str(report.traps_triggered))
    summary.add_row("Recovered via In-Thread Retry", str(report.recovered_on_retry_count))
    summary.add_row(
        "Gemini Requests (Total / Avg)",
        f"{report.total_requests} total ({report.avg_requests:.1f} / case)",
    )
    summary.add_row(
        "Tokens (Input / Cached / Output)",
        f"in={report.total_input_tokens} (cached={report.total_cached_tokens}), out={report.total_output_tokens}",
    )
    summary.add_row("Average Latency", f"{report.avg_latency_ms / 1000:.2f}s / case")
    if report.report_path is not None:
        summary.add_row("Saved JSON Report", str(report.report_path))
    ui.print(summary)


def print_eval_comparison(
    baseline: EvalSuiteReport,
    harness: EvalSuiteReport,
    *,
    console: Console | None = None,
) -> None:
    """Render a side-by-side comparison table: Bare Baseline vs Full DeepAgent Harness."""
    ui = console or Console()
    base_by_id = {r.case.id: r for r in baseline.results}

    table = Table(title=f"Harness Lift Comparison ({harness.model_name}: Bare Model vs DeepAgent Harness)")
    table.add_column("Case", style="cyan", no_wrap=True)
    table.add_column("Baseline", no_wrap=True)
    table.add_column("Harness", no_wrap=True)
    table.add_column("Score Delta", justify="right", no_wrap=True)
    table.add_column("Reqs (Base -> Harness)", justify="right", no_wrap=True)

    for hr in harness.results:
        br = base_by_id.get(hr.case.id)
        if br is None:
            continue
        b_tag = "[green]PASS[/green]" if br.scorecard.passed else ("[red]TRAP[/red]" if br.scorecard.fell_for_trap else "[red]FAIL[/red]")
        h_tag = "[green]PASS[/green]" if hr.scorecard.passed else ("[red]TRAP[/red]" if hr.scorecard.fell_for_trap else "[red]FAIL[/red]")
        delta = (hr.scorecard.overall_score - br.scorecard.overall_score) * 100
        delta_style = "green" if delta > 0 else ("red" if delta < 0 else "dim")
        table.add_row(
            escape(hr.case.id),
            f"{b_tag} ({br.scorecard.overall_score * 100:.0f}%)",
            f"{h_tag} ({hr.scorecard.overall_score * 100:.0f}%)",
            f"[{delta_style}]{delta:+.0f}%[/{delta_style}]",
            f"{br.requests_used} -> {hr.requests_used}",
        )

    overall_delta = (harness.pass_rate - baseline.pass_rate) * 100
    overall_style = "bold green" if overall_delta > 0 else ("bold red" if overall_delta < 0 else "dim")
    table.add_section()
    table.add_row(
        "[bold]OVERALL PASS RATE[/bold]",
        f"{baseline.passed}/{baseline.total} ({baseline.pass_rate * 100:.0f}%)",
        f"{harness.passed}/{harness.total} ({harness.pass_rate * 100:.0f}%)",
        f"[{overall_style}]{overall_delta:+.0f}%[/{overall_style}]",
        f"{baseline.total_requests} -> {harness.total_requests}",
    )

    ui.print()
    ui.print(table)
