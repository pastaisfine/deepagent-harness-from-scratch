"""Pillar 5 — Outer Harness Lifecycle & In-Thread Retry Loop (`s8_harness.py`).

Unites all 6 pillars of Tejas Kumar's Harness Engineering model into a single
autonomous lifecycle:
  1. Opens isolated `ComputerBrowserSession` (`try / finally` clean teardown).
  2. Binds research & hybrid browser tools inside isolated subagents.
  3. Attaches `CompositeBackend` (`/scratch/` RAM + `/artifacts/` disk),
     `AGENTS.md` memory, compaction, guardrails, and ONE shared 15-request
     global pipeline cap + 12-RPM pacer.
  4. Streams the inner LangGraph loop (handling `[y/N]` HITL interrupts).
  5. Runs deterministic `s7_verify.py` checks on the output & real disk files.
  6. If `verify` fails (and quota remains), performs an **In-Thread Feedback
     Retry** on the SAME `thread_id`—preserving `/scratch/` notes, open browser
     state, and Gemini's Implicit Prefix Cache!
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deepagents import create_deep_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from deepagent_harness.agent.s1_model import (
    TokenUsageStats,
    build_gemini_model,
    extract_token_usage,
)
from deepagent_harness.agent.s2_environment import ComputerBrowserSession
from deepagent_harness.agent.s4_backends import build_hybrid_backend
from deepagent_harness.agent.s5_subagents import build_context_middleware, build_subagents
from deepagent_harness.agent.s6_guardrails import (
    ApprovalDecider,
    GuardrailViolation,
    SharedPipelineBudget,
    build_coordinator_guardrails,
    build_resume_command,
)
from deepagent_harness.agent.s7_verify import (
    HarnessAttemptSnapshot,
    ToolTraceEvent,
    VerifierFn,
    VerifyResult,
    auto_infer_verifiers_from_task,
)
from deepagent_harness.config import HarnessConfig, load_config


@dataclass
class HarnessRunResult:
    """Complete execution record returned by `run_harness()`."""

    task: str
    answer: str
    attempts: int
    max_attempts: int
    verification: VerifyResult
    tool_events: list[ToolTraceEvent]
    violations: list[GuardrailViolation]
    visited_urls: list[str]
    saved_screenshots: list[Path]
    ram_files: dict[str, Any]
    coordinator_tokens: TokenUsageStats
    subagent_tokens: TokenUsageStats
    requests_used: int
    max_requests: int
    browser_closed_cleanly: bool
    requests_by_model: dict[str, int] = field(default_factory=dict)


def _format_tool_msg_preview(msg: ToolMessage) -> tuple[str, str, bool]:
    """Return `(plain_preview, rich_preview, blocked_by_guardrail)`."""
    has_image = isinstance(msg.content, list) and any(
        isinstance(b, dict) and b.get("type") in ("image_url", "image")
        for b in msg.content
    )
    raw_text = (msg.text or "").strip()
    if not raw_text and not has_image:
        raw_text = str(msg.content).strip()
    plain = raw_text.replace("\n", " ")[:160]
    blocked = raw_text.startswith("[GUARDRAIL BLOCKED")

    escaped = escape(plain[:130])
    if blocked:
        rich_text = f"[bold red]{escaped}[/bold red]"
    elif has_image:
        rich_text = f"{escaped} [magenta][+ PNG image sent to Gemini][/magenta]"
    else:
        rich_text = escaped
    return plain, rich_text, blocked


def _build_retry_feedback_prompt(
    attempt: int,
    max_attempts: int,
    verification: VerifyResult,
) -> str:
    """Build an append-only user message for In-Thread Feedback Retry."""
    bullets = "\n".join(
        f"- {item}" for item in (verification.failed_checks or [verification.reason])
    )
    return (
        f"[HARNESS VERIFICATION FAILED — Attempt {attempt}/{max_attempts}]\n"
        f"Your previous output failed deterministic verification for the following reason(s):\n"
        f"{bullets}\n\n"
        "You are continuing on the SAME thread: your `/scratch/` notes and browser session "
        "are still intact. Fix ONLY the missing requirement(s) above and provide your updated final answer."
    )


def run_harness(
    task: str,
    *,
    config: HarnessConfig | None = None,
    verify: VerifierFn | None = None,
    headed: bool = False,
    hitl_enabled: bool = True,
    max_attempts: int | None = None,
    max_requests: int | None = None,
    max_rpm: int | None = None,
    allow_data_urls: bool = False,
    approval_decider: ApprovalDecider | None = None,
    coordinator_model: BaseChatModel | None = None,
    researcher_model: BaseChatModel | None = None,
    browser_model: BaseChatModel | None = None,
    quiet: bool = False,
    console: Console | None = None,
) -> HarnessRunResult:
    """Execute a complete autonomous task through the DeepAgent Harness lifecycle."""
    cfg = config or load_config()
    ui = console or Console()
    verifier = verify or auto_infer_verifiers_from_task(task)

    effective_attempts = max_attempts if max_attempts is not None else cfg.max_attempts
    effective_cap = max_requests if (max_requests is not None and max_requests > 0) else cfg.max_model_calls
    effective_rpm = max_rpm if max_rpm is not None else cfg.max_rpm

    coord_llm = coordinator_model or build_gemini_model(role="coordinator", config=cfg)
    backend = build_hybrid_backend(cfg.artifacts_dir)
    checkpointer = InMemorySaver()

    violations: list[GuardrailViolation] = []
    tool_events: list[ToolTraceEvent] = []
    pending_args_by_call_id: dict[str, tuple[str, dict[str, Any], bool]] = {}

    budget = SharedPipelineBudget.from_config(
        cfg,
        max_requests=effective_cap,
        max_rpm=max_rpm,
        on_model_pace_wait=(
            None
            if quiet
            else lambda model, wait_s, used, rpm: ui.print(
                f"  [dim yellow]\\[rpm-pacer:{escape(model)}] {used}/{rpm} calls in last 60s — "
                f"cooling down {wait_s:.1f}s...[/dim yellow]"
            )
        ),
        on_model_rate_limit=(
            None
            if quiet
            else lambda model, wait_s, attempt, max_retries: ui.print(
                f"  [bold yellow]\\[rate-limit:{escape(model)}] 429 — waiting {wait_s:.0f}s "
                f"then retrying ({attempt}/{max_retries})...[/bold yellow]"
            )
        ),
        on_transient_error=(
            None
            if quiet
            else lambda model, wait_s, attempt, max_retries: ui.print(
                f"  [bold yellow]\\[503-retry:{escape(model)}] transient server error — "
                f"retrying in {wait_s:.0f}s ({attempt}/{max_retries})...[/bold yellow]"
            )
        ),
    )

    coord_tokens = TokenUsageStats()
    sub_tokens = TokenUsageStats()
    coord_iter = 0
    sub_iter = 0

    mode_label = "headed" if headed else "headless"
    if not quiet:
        ui.print(
            f"[cyan]\\[harness] Opening Chromium ({mode_label}, "
            f"{cfg.viewport_width}x{cfg.viewport_height} | {escape(cfg.models_summary)} | "
            f"cap={effective_cap} reqs, max_attempts={effective_attempts})...[/cyan]"
        )

    final_answer = ""
    latest_verification = VerifyResult(passed=False, reason="Harness did not run.")
    attempts_used = 0
    ram_files: dict[str, Any] = {}
    visited_urls: list[str] = []
    saved_screenshots: list[Path] = []

    with ComputerBrowserSession(
        headless=not headed,
        viewport_width=cfg.viewport_width,
        viewport_height=cfg.viewport_height,
        artifacts_dir=cfg.artifacts_dir,
    ) as session:
        subagents = build_subagents(
            session,
            config=cfg,
            hitl_enabled=hitl_enabled,
            pipeline_budget=budget,
            allow_data_urls=allow_data_urls,
            violations_sink=violations,
            researcher_model=researcher_model,
            browser_model=browser_model,
        )
        middleware = [
            *build_context_middleware(coord_llm, backend, project_root=cfg.project_root),
            *build_coordinator_guardrails(cfg, pipeline_budget=budget, violations_sink=violations),
        ]

        agent = create_deep_agent(
            model=coord_llm,
            tools=[],
            subagents=subagents,
            backend=backend,
            middleware=middleware,
            checkpointer=checkpointer,
        )

        thread_id = f"harness-{uuid.uuid4().hex[:8]}"
        run_config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}

        if not quiet:
            ui.print(Panel(task, title=f"[bold cyan]Harness Task[/bold cyan] (thread={thread_id})"))

        prompt_for_attempt = task

        for attempt in range(1, effective_attempts + 1):
            attempts_used = attempt
            if attempt > 1 and not quiet:
                ui.print(
                    Panel(
                        escape(prompt_for_attempt),
                        title=f"[bold yellow]In-Thread Retry (Attempt {attempt}/{effective_attempts})[/bold yellow]",
                        border_style="yellow",
                    )
                )

            next_input: Any = {"messages": [{"role": "user", "content": prompt_for_attempt}]}

            while True:
                for namespace, chunk in agent.stream(
                    next_input,
                    config=run_config,
                    stream_mode="updates",
                    subgraphs=True,
                ):
                    is_subagent = len(namespace) > 0
                    for _node_name, update in chunk.items():
                        if not isinstance(update, dict):
                            continue
                        messages = update.get("messages") or []
                        if not isinstance(messages, list):
                            messages = [messages]

                        for msg in messages:
                            if isinstance(msg, AIMessage):
                                usage = extract_token_usage(msg)
                                cache_note = f", cached={usage.cached_tokens}" if usage.cached_tokens else ""
                                token_tag = (
                                    f"[dim](in={usage.input_tokens}{cache_note}, "
                                    f"out={usage.output_tokens}, think={usage.reasoning_tokens})[/dim]"
                                )

                                if msg.tool_calls:
                                    for tc in msg.tool_calls:
                                        pending_args_by_call_id[str(tc.get("id") or "")] = (
                                            str(tc.get("name") or ""),
                                            dict(tc.get("args") or {}),
                                            is_subagent,
                                        )

                                if is_subagent:
                                    sub_iter += 1
                                    sub_tokens.add(usage)
                                    if not quiet:
                                        if msg.tool_calls:
                                            ui.print(
                                                f"    [magenta]\\[subagent step {sub_iter}][/magenta] "
                                                f"{len(msg.tool_calls)} tool call(s) {token_tag}"
                                            )
                                            for tc in msg.tool_calls:
                                                ap = escape(str(tc["args"]))[:120]
                                                ui.print(f"      [magenta]-> {tc['name']}[/magenta]({ap})")
                                        else:
                                            ui.print(
                                                f"    [magenta]\\[subagent step {sub_iter}] returned brief[/magenta] {token_tag}"
                                            )
                                else:
                                    coord_iter += 1
                                    coord_tokens.add(usage)
                                    if msg.tool_calls:
                                        if not quiet:
                                            ui.print(
                                                f"[bold yellow]\\[iter {coord_iter}][/bold yellow] "
                                                f"{len(msg.tool_calls)} tool call(s) {token_tag}"
                                            )
                                            for tc in msg.tool_calls:
                                                ap = escape(str(tc["args"]))[:140]
                                                ui.print(f"  [cyan]-> {tc['name']}[/cyan]({ap})")
                                    else:
                                        final_answer = msg.text or str(msg.content)
                                        if not quiet:
                                            ui.print(
                                                f"[bold green]\\[iter {coord_iter}] final response[/bold green] {token_tag}"
                                            )

                            elif isinstance(msg, ToolMessage):
                                plain_prev, rich_prev, blocked = _format_tool_msg_preview(msg)
                                call_meta = pending_args_by_call_id.get(msg.tool_call_id or "")
                                t_name = str(msg.name or (call_meta[0] if call_meta else "tool"))
                                t_args = call_meta[1] if call_meta else {}
                                tool_events.append(
                                    ToolTraceEvent(
                                        tool_name=t_name,
                                        args=t_args,
                                        output_preview=plain_prev,
                                        is_subagent=is_subagent,
                                        blocked_by_guardrail=blocked,
                                    )
                                )
                                if not quiet:
                                    indent = "         " if is_subagent else "     "
                                    ui.print(f"{indent}[dim]<- {t_name}:[/dim] {rich_prev}")

                snapshot_state = agent.get_state(run_config)
                if not snapshot_state.interrupts:
                    ram_files = dict(snapshot_state.values.get("files") or {})
                    break

                next_input = build_resume_command(
                    snapshot_state.interrupts,
                    decider=approval_decider,
                    console=ui,
                )

            visited_urls = list(session.visited_urls)
            saved_screenshots = list(session.saved_screenshots)

            attempt_snapshot = HarnessAttemptSnapshot(
                task=task,
                answer=final_answer,
                tool_events=list(tool_events),
                artifacts_dir=cfg.artifacts_dir,
                visited_urls=visited_urls,
                saved_screenshots=saved_screenshots,
                ram_files=ram_files,
                requests_used=budget.used_requests,
                max_requests=budget.max_requests,
            )
            latest_verification = verifier(attempt_snapshot)

            if not quiet:
                badge = "[bold green]PASS[/bold green]" if latest_verification.passed else "[bold red]FAIL[/bold red]"
                ui.print(f"\n[cyan]\\[verify attempt {attempt}/{effective_attempts}][/cyan] {badge} — {escape(latest_verification.reason)}")

            if (
                latest_verification.passed
                or latest_verification.fatal
                or attempt >= effective_attempts
                or budget.used_requests >= budget.max_requests
            ):
                break

            prompt_for_attempt = _build_retry_feedback_prompt(
                attempt,
                effective_attempts,
                latest_verification,
            )

    closed_cleanly = not session.is_open
    if not quiet:
        ui.print(f"[cyan]\\[harness] Closed Chromium environment cleanly (closed={closed_cleanly}).[/cyan]\n")

    return HarnessRunResult(
        task=task,
        answer=final_answer,
        attempts=attempts_used,
        max_attempts=effective_attempts,
        verification=latest_verification,
        tool_events=tool_events,
        violations=violations,
        visited_urls=visited_urls,
        saved_screenshots=saved_screenshots,
        ram_files=ram_files,
        coordinator_tokens=coord_tokens,
        subagent_tokens=sub_tokens,
        requests_used=budget.used_requests,
        max_requests=budget.max_requests,
        browser_closed_cleanly=closed_cleanly,
        requests_by_model=dict(budget.used_by_model),
    )


def print_harness_result(
    result: HarnessRunResult,
    *,
    console: Console | None = None,
    show_scratch: bool = False,
) -> None:
    """Render `/scratch/` files (optional), final answer, and verification scorecard."""
    ui = console or Console()

    if show_scratch and result.ram_files:
        for path, entry in sorted(result.ram_files.items()):
            lines = entry.get("content", []) if isinstance(entry, dict) else [str(entry)]
            body = "\n".join(lines) if isinstance(lines, list) else str(lines)
            ui.print(Panel(body or "(empty)", title=f"[bold magenta]RAM Whiteboard: {escape(path)}[/bold magenta]"))

    ui.print(Panel(result.answer or "(no text reply)", title="[bold green]Final Answer[/bold green]"))

    status_str = (
        f"[bold green]PASS[/bold green] — {escape(result.verification.reason)}"
        if result.verification.passed
        else f"[bold red]FAIL[/bold red] — {escape(result.verification.reason)}"
    )

    table = Table(title="DeepAgent Harness Execution Scorecard")
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Result", style="white")
    table.add_row("Deterministic Verify", status_str)
    table.add_row("Attempts Used", f"{result.attempts} / {result.max_attempts}")
    req_detail = f"{result.requests_used} / {result.max_requests}"
    if result.requests_by_model:
        breakdown = ", ".join(f"{m}: {n}" for m, n in sorted(result.requests_by_model.items()))
        req_detail += f" ({breakdown})"
    table.add_row("Global API Requests", req_detail)
    table.add_row("Browser Closed Cleanly", str(result.browser_closed_cleanly))
    table.add_row("Guardrail Blocks", str(len(result.violations)))
    table.add_row("RAM `/scratch/` Files", ", ".join(sorted(result.ram_files.keys())) or "(none)")
    table.add_row("Proof Screenshots", ", ".join(p.name for p in result.saved_screenshots) or "(none)")
    table.add_row(
        "Coordinator Tokens",
        f"in={result.coordinator_tokens.input_tokens} (cached={result.coordinator_tokens.cached_tokens}), "
        f"out={result.coordinator_tokens.output_tokens}, think={result.coordinator_tokens.reasoning_tokens}",
    )
    table.add_row(
        "Subagent Tokens",
        f"in={result.subagent_tokens.input_tokens} (cached={result.subagent_tokens.cached_tokens}), "
        f"out={result.subagent_tokens.output_tokens}, think={result.subagent_tokens.reasoning_tokens}",
    )
    ui.print(table)
