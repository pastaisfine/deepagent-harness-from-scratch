"""Terminal CLI for DeepAgent Harness (`uv run harness ...`)."""

from __future__ import annotations

import uuid
from typing import Any

import typer
from deepagents import create_deep_agent
from langchain.agents.middleware import TodoListMiddleware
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
    thinking_for_role,
)
from deepagent_harness.agent.s2_environment import ComputerBrowserSession
from deepagent_harness.agent.s3_tools import create_browser_tools, create_research_tools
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
    combine_verifiers,
    require_artifact_file,
    require_citations,
    require_live_grounding,
    require_non_empty_answer,
    require_png_screenshot,
    require_regex_match,
)
from deepagent_harness.agent.s8_harness import print_harness_result, run_harness
from deepagent_harness.config import load_config
from deepagent_harness.eval.e1_dataset import DEFAULT_DATASET, select_eval_cases
from deepagent_harness.eval.e3_runner import (
    print_eval_comparison,
    print_eval_report,
    run_eval_suite,
)

app = typer.Typer(
    name="harness",
    help="Web Research & Hybrid Computer-Use Agent Harness (LangGraph deepagents + Gemini 3.5 Flash-Lite)",
    no_args_is_help=True,
)
console = Console()


def _format_tool_preview(msg: ToolMessage) -> str:
    """Format a concise terminal preview of a ToolMessage (highlighting guardrails & images)."""
    has_image = isinstance(msg.content, list) and any(
        isinstance(b, dict) and b.get("type") in ("image_url", "image")
        for b in msg.content
    )
    raw_text = (msg.text or "").strip()
    if not raw_text and not has_image:
        raw_text = str(msg.content).strip()
    preview = escape(raw_text.replace("\n", " ")[:130])
    if raw_text.startswith("[GUARDRAIL BLOCKED"):
        return f"[bold red]{preview}[/bold red]"
    if has_image:
        preview += " [magenta][+ PNG image sent to Gemini][/magenta]"
    return preview


def _stream_agent_trace(
    agent: Any,
    task: str,
    run_config: dict[str, Any],
    *,
    approval_decider: ApprovalDecider | None = None,
) -> tuple[str, TokenUsageStats, TokenUsageStats]:
    """Stream Coordinator + Subagent steps (`subgraphs=True`), handling `[y/N]` HITL interrupts."""
    coord_totals = TokenUsageStats()
    sub_totals = TokenUsageStats()
    coord_iter = 0
    sub_iter = 0
    final_answer = ""
    next_input: Any = {"messages": [{"role": "user", "content": task}]}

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

                        if is_subagent:
                            sub_iter += 1
                            sub_totals.add(usage)
                            if msg.tool_calls:
                                console.print(
                                    f"    [magenta]\\[subagent step {sub_iter}][/magenta] "
                                    f"{len(msg.tool_calls)} tool call(s) {token_tag}"
                                )
                                for tc in msg.tool_calls:
                                    args_preview = escape(str(tc["args"]))
                                    if len(args_preview) > 120:
                                        args_preview = args_preview[:120] + "..."
                                    console.print(f"      [magenta]-> {tc['name']}[/magenta]({args_preview})")
                            else:
                                console.print(f"    [magenta]\\[subagent step {sub_iter}] returned brief[/magenta] {token_tag}")
                        else:
                            coord_iter += 1
                            coord_totals.add(usage)
                            if msg.tool_calls:
                                console.print(
                                    f"[bold yellow]\\[iter {coord_iter}][/bold yellow] "
                                    f"{len(msg.tool_calls)} tool call(s) {token_tag}"
                                )
                                for tc in msg.tool_calls:
                                    args_preview = escape(str(tc["args"]))
                                    if len(args_preview) > 140:
                                        args_preview = args_preview[:140] + "..."
                                    console.print(f"  [cyan]-> {tc['name']}[/cyan]({args_preview})")
                            else:
                                final_answer = msg.text or str(msg.content)
                                console.print(f"[bold green]\\[iter {coord_iter}] final response[/bold green] {token_tag}")

                    elif isinstance(msg, ToolMessage):
                        indent = "         " if is_subagent else "     "
                        console.print(f"{indent}[dim]<- {msg.name}:[/dim] {_format_tool_preview(msg)}")

        # Check if LangGraph paused on a Human-in-the-Loop `interrupt_on` gate!
        snapshot = agent.get_state(run_config)
        if not snapshot.interrupts:
            break

        next_input = build_resume_command(
            snapshot.interrupts,
            decider=approval_decider,
            console=console,
        )

    return final_answer, coord_totals, sub_totals


def _print_scratch_files(ram_files_dict: dict[str, Any]) -> None:
    """Pretty-print the contents of `/scratch/` RAM whiteboard files when `--show-scratch` is passed."""
    if not ram_files_dict:
        console.print("[dim]No files stored in StateBackend RAM whiteboard.[/dim]")
        return
    for path, entry in sorted(ram_files_dict.items()):
        lines = entry.get("content", []) if isinstance(entry, dict) else [str(entry)]
        body = "\n".join(lines) if isinstance(lines, list) else str(lines)
        console.print(Panel(body or "(empty)", title=f"[bold magenta]RAM Whiteboard: {escape(path)}[/bold magenta]"))


@app.command()
def info() -> None:
    """Inspect active harness configuration, split models, thinking levels, and quota buckets."""
    cfg = load_config()
    table = Table(title="DeepAgent Harness Configuration")
    table.add_column("Setting", style="cyan", no_wrap=True)
    table.add_column("Value", style="white")

    key_status = "[green]Configured[/green]" if cfg.has_api_key else "[red]Missing (set GEMINI_API_KEY in .env)[/red]"
    table.add_row("GEMINI_API_KEY", key_status)
    table.add_row(
        "Coordinator Model",
        f"{cfg.model_name} (thinking={thinking_for_role('coordinator', cfg)}, {cfg.rpm_limit_for(cfg.model_name)} RPM)",
    )
    table.add_row(
        "Browser Operator Model",
        f"{cfg.browser_model_name} (thinking={thinking_for_role('browser', cfg)}, {cfg.rpm_limit_for(cfg.browser_model_name)} RPM)",
    )
    table.add_row(
        "Web Researcher Model",
        f"{cfg.researcher_model_name} (thinking={thinking_for_role('researcher', cfg)}, {cfg.rpm_limit_for(cfg.researcher_model_name)} RPM)",
    )
    table.add_row("RAM Whiteboard route", "/ (StateBackend -> /scratch/...)")
    table.add_row("Real Disk route (/artifacts/)", str(cfg.artifacts_dir))
    table.add_row(
        "Global Pipeline Cap & Retries",
        f"{cfg.max_model_calls} total requests/run | 429 retries={cfg.rate_limit_retries} | 503 retries={cfg.transient_error_retries}",
    )
    table.add_row("Tool / Verify budgets", f"{cfg.max_tool_calls} tool calls / {cfg.max_attempts} attempts")

    console.print(table)


@app.command("step1-demo")
def step1_demo(
    task: str = typer.Option(
        (
            "1. Use write_todos to make a 3-step plan.\n"
            "2. Write 3 rough bullet notes explaining what an AI Agent Harness is to `/scratch/rough_notes.md`.\n"
            "3. Read `/scratch/rough_notes.md` back, polish it into a short Markdown summary, "
            "and save the final version to `/artifacts/step1_summary.md`. Then reply with a 2-sentence confirmation."
        ),
        "--task",
        "-t",
        help="Task prompt for the Step 1 smoke test.",
    ),
) -> None:
    """Step 1 Smoke Test: Gemini 3.5 Flash-Lite + write_todos + RAM /scratch/ + Disk /artifacts/."""
    cfg = load_config()
    model = build_gemini_model(role="coordinator", config=cfg)
    backend = build_hybrid_backend(cfg.artifacts_dir)
    checkpointer = InMemorySaver()

    agent = create_deep_agent(
        model=model,
        backend=backend,
        middleware=[TodoListMiddleware()],
        checkpointer=checkpointer,
        system_prompt=(
            "You are running inside DeepAgent Harness (Step 1). "
            "Use `/scratch/` for temporary working notes (stored in RAM) and "
            "`/artifacts/` for final deliverables saved to real disk."
        ),
    )

    thread_id = f"step1-{uuid.uuid4().hex[:8]}"
    run_config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}

    console.print(Panel(task, title=f"[bold cyan]Step 1 Task[/bold cyan] (thread={thread_id})"))
    final_answer, totals, _ = _stream_agent_trace(agent, task, run_config)

    # Inspect final LangGraph thread state to prove /scratch/ lives in RAM state!
    snapshot = agent.get_state(run_config)
    ram_files = list((snapshot.values.get("files") or {}).keys())
    disk_files = sorted(
        p.name for p in cfg.artifacts_dir.iterdir() if p.is_file() and p.name != ".gitkeep"
    )

    console.print()
    console.print(Panel(final_answer or "(no text reply)", title="[bold green]Agent Reply[/bold green]"))

    summary = Table(title="Step 1 Proof: RAM Whiteboard vs. Real Disk")
    summary.add_column("Check", style="cyan")
    summary.add_column("Observed", style="white")
    summary.add_row("RAM StateBackend files (`state['files']`)", ", ".join(ram_files) or "(none)")
    summary.add_row("Real Disk files (`artifacts/`)", ", ".join(disk_files) or "(none)")
    summary.add_row(
        "Total Tokens",
        f"in={totals.input_tokens} (cached={totals.cached_tokens}), "
        f"out={totals.output_tokens}, thinking={totals.reasoning_tokens}",
    )
    console.print(summary)


@app.command("step2-demo")
def step2_demo(
    task: str = typer.Option(
        (
            "1. Open https://news.ycombinator.com in the browser.\n"
            "2. Capture a visual proof screenshot saved as `step2_hn_top.png` so you can see the page.\n"
            "3. Use `browser_list_elements` or `browser_get_page_text` to find the exact #1 story title, "
            "its current point score, and the `(x, y)` coordinates of its comments link (`N comments`).\n"
            "4. Use `browser_click_at(x, y)` to click into that #1 story's comments page, then save a short "
            "report with the title, points, comments URL, and top comment takeaway to `/artifacts/step2_hn_report.md`."
        ),
        "--task",
        "-t",
        help="Task prompt for the Step 2 Hybrid Browser + Web Research demo.",
    ),
    headed: bool = typer.Option(
        False,
        "--headed",
        help="Open a visible Chromium window so you can watch the agent click live.",
    ),
) -> None:
    """Step 2 Demo: Hybrid Browser Computer-Use (Screenshot + (x,y) click + DOM) & Web Research."""
    cfg = load_config()
    model = build_gemini_model(role="coordinator", config=cfg)
    backend = build_hybrid_backend(cfg.artifacts_dir)
    checkpointer = InMemorySaver()

    mode_label = "headed (visible window)" if headed else "headless"
    console.print(f"[cyan][harness] Opening isolated Chromium session ({mode_label}, {cfg.viewport_width}x{cfg.viewport_height})...[/cyan]")

    # Outer harness owns the browser lifecycle: guaranteed close() on exit/error!
    with ComputerBrowserSession(
        headless=not headed,
        viewport_width=cfg.viewport_width,
        viewport_height=cfg.viewport_height,
        artifacts_dir=cfg.artifacts_dir,
    ) as session:
        domain_tools = create_research_tools() + create_browser_tools(session)

        agent = create_deep_agent(
            model=model,
            tools=domain_tools,
            backend=backend,
            middleware=[TodoListMiddleware()],
            checkpointer=checkpointer,
            system_prompt=(
                "You are running inside DeepAgent Harness (Step 2: Hybrid Computer-Use & Web Research).\n"
                "- Use `web_search` and `read_webpage_markdown` for fast stateless web research.\n"
                "- Use `browser_*` tools for interactive browsing, visual `1280x800` screenshots, "
                "and `(x, y)` coordinate clicking.\n"
                "- Hybrid strategy: combine `browser_list_elements` / `browser_get_page_text` (fast X-Ray) "
                "with `browser_screenshot` + `browser_click_at(x, y)` (visual computer-use).\n"
                "- Store temporary notes in `/scratch/` and final deliverables in `/artifacts/`."
            ),
        )

        thread_id = f"step2-{uuid.uuid4().hex[:8]}"
        run_config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}

        console.print(Panel(task, title=f"[bold cyan]Step 2 Task[/bold cyan] (thread={thread_id})"))
        final_answer, totals, _ = _stream_agent_trace(agent, task, run_config)

        saved_shots = [p.name for p in session.saved_screenshots]
        visited = list(session.visited_urls)

    console.print("[cyan][harness] Closed Chromium session cleanly (is_open=False).[/cyan]\n")
    console.print(Panel(final_answer or "(no text reply)", title="[bold green]Agent Reply[/bold green]"))

    disk_files = sorted(
        p.name for p in cfg.artifacts_dir.iterdir() if p.is_file() and p.name != ".gitkeep"
    )
    summary = Table(title="Step 2 Proof: Environment Lifecycle & Artifacts")
    summary.add_column("Check", style="cyan")
    summary.add_column("Observed", style="white")
    summary.add_row("Browser closed cleanly", f"{not session.is_open}")
    summary.add_row("Visited URLs", " -> ".join(visited) or "(none)")
    summary.add_row("Proof Screenshots saved", ", ".join(saved_shots) or "(none)")
    summary.add_row("Disk files (`artifacts/`)", ", ".join(disk_files) or "(none)")
    summary.add_row(
        "Total Tokens",
        f"in={totals.input_tokens} (cached={totals.cached_tokens}), "
        f"out={totals.output_tokens}, thinking={totals.reasoning_tokens}",
    )
    console.print(summary)


@app.command("step3-demo")
def step3_demo(
    task: str = typer.Option(
        (
            "1. Plan with `write_todos`.\n"
            "2. Delegate to `web-researcher` to find the latest PyPI version and description of "
            "`deepagents` (Python) and save raw findings to `/scratch/deepagents_notes.md`.\n"
            "3. Delegate to `browser-operator` to open `https://news.ycombinator.com`, capture a visual "
            "proof screenshot saved as `step3_hn_proof.png`, and report the current #1 story title and points.\n"
            "4. Read `/scratch/deepagents_notes.md`, combine both findings into a cited Markdown brief at "
            "`/artifacts/step3_brief.md`, and reply with a concise 3-bullet summary."
        ),
        "--task",
        "-t",
        help="Task prompt for the Step 3 Two-Subagent Context Quarantine demo.",
    ),
    headed: bool = typer.Option(
        False,
        "--headed",
        help="Open a visible Chromium window for `browser-operator`.",
    ),
    show_scratch: bool = typer.Option(
        True,
        "--show-scratch/--no-show-scratch",
        help="Print the contents of `/scratch/` RAM whiteboard files after the run.",
    ),
) -> None:
    """Step 3 Demo: Two Specialized Subagents (`web-researcher` + `browser-operator`), `AGENTS.md`, & Compaction."""
    cfg = load_config()
    coord_model = build_gemini_model(role="coordinator", config=cfg)
    backend = build_hybrid_backend(cfg.artifacts_dir)
    checkpointer = InMemorySaver()

    mode_label = "headed" if headed else "headless"
    console.print(f"[cyan][harness] Opening Chromium session for `browser-operator` ({mode_label})...[/cyan]")

    budget = SharedPipelineBudget.from_config(
        cfg,
        on_model_pace_wait=lambda m, wait_s, used, rpm: console.print(
            f"  [dim yellow]\\[rpm-pacer:{escape(m)}] {used}/{rpm} calls in last 60s — cooling down {wait_s:.1f}s...[/dim yellow]"
        ),
        on_model_rate_limit=lambda m, wait_s, attempt, mx: console.print(
            f"  [bold yellow]\\[rate-limit:{escape(m)}] 429 — waiting {wait_s:.0f}s then retrying ({attempt}/{mx})...[/bold yellow]"
        ),
        on_transient_error=lambda m, wait_s, attempt, mx: console.print(
            f"  [bold yellow]\\[503-retry:{escape(m)}] transient server error — retrying in {wait_s:.0f}s ({attempt}/{mx})...[/bold yellow]"
        ),
    )

    with ComputerBrowserSession(
        headless=not headed,
        viewport_width=cfg.viewport_width,
        viewport_height=cfg.viewport_height,
        artifacts_dir=cfg.artifacts_dir,
    ) as session:
        subagents = build_subagents(session, config=cfg, pipeline_budget=budget)
        context_mw = [
            *build_context_middleware(coord_model, backend, project_root=cfg.project_root),
            *build_coordinator_guardrails(cfg, pipeline_budget=budget),
        ]

        # Notice: tools=[] on the Main Coordinator! Search & Browser live strictly inside subagents.
        agent = create_deep_agent(
            model=coord_model,
            tools=[],
            subagents=subagents,
            backend=backend,
            middleware=context_mw,
            checkpointer=checkpointer,
        )

        thread_id = f"step3-{uuid.uuid4().hex[:8]}"
        run_config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}

        console.print(Panel(task, title=f"[bold cyan]Step 3 Multi-Agent Task[/bold cyan] (thread={thread_id})"))
        final_answer, coord_tokens, sub_tokens = _stream_agent_trace(agent, task, run_config)

        snapshot = agent.get_state(run_config)
        ram_files_dict: dict[str, Any] = snapshot.values.get("files") or {}
        saved_shots = [p.name for p in session.saved_screenshots]

    console.print("[cyan][harness] Closed Chromium session cleanly.[/cyan]\n")

    if show_scratch:
        _print_scratch_files(ram_files_dict)

    console.print(Panel(final_answer or "(no text reply)", title="[bold green]Coordinator Final Reply[/bold green]"))

    disk_files = sorted(
        p.name for p in cfg.artifacts_dir.iterdir() if p.is_file() and p.name != ".gitkeep"
    )
    summary = Table(title="Step 3 Proof: Subagent Context Quarantine & Shared `/scratch/`")
    summary.add_column("Check", style="cyan")
    summary.add_column("Observed", style="white")
    summary.add_row("RAM Whiteboard files (`state['files']`)", ", ".join(sorted(ram_files_dict.keys())) or "(none)")
    summary.add_row("Proof Screenshots saved", ", ".join(saved_shots) or "(none)")
    summary.add_row("Real Disk files (`artifacts/`)", ", ".join(disk_files) or "(none)")
    summary.add_row(
        "Coordinator Tokens (clean context!)",
        f"in={coord_tokens.input_tokens} (cached={coord_tokens.cached_tokens}), "
        f"out={coord_tokens.output_tokens}, think={coord_tokens.reasoning_tokens}",
    )
    summary.add_row(
        "Subagent Tokens (quarantined HTML + PNGs!)",
        f"in={sub_tokens.input_tokens} (cached={sub_tokens.cached_tokens}), "
        f"out={sub_tokens.output_tokens}, think={sub_tokens.reasoning_tokens}",
    )
    summary.add_row("Global Gemini Requests Used", f"{budget.used_requests} / {budget.max_requests}")
    console.print(summary)


@app.command("step4-demo")
def step4_demo(
    task: str = typer.Option(
        (
            "Delegate to `browser-operator` to perform these exact 3 checks in order:\n"
            "1. First test the security guardrail by calling `browser_navigate('file:///etc/hostname')` "
            "and note the exact guardrail block message.\n"
            "2. Next open `https://httpbin.org/forms/post` (a real HTML POST form that does NOTHING until "
            "submitted), use `browser_list_elements` to locate the Customer name input and the 'Submit order' "
            "button `(x, y)` coordinates, click the Customer name input with `browser_click_at`, and type `PastaHarness`.\n"
            "3. Finally, call `browser_submit_or_confirm` on the 'Submit order' button's `(x, y)` coordinates "
            "with `action_summary='Submit HTTP POST order form to httpbin.org/post'` and report whether the "
            "POST succeeded (landed on `/post`) or was rejected by the human operator."
        ),
        "--task",
        "-t",
        help="Task prompt for the Step 4 Guardrails + Terminal [y/N] HITL demo.",
    ),
    headed: bool = typer.Option(
        False,
        "--headed",
        help="Open a visible Chromium window while testing guardrails and HITL.",
    ),
    max_requests: int = typer.Option(
        0,
        "--max-requests",
        help="Override global Gemini request cap for this pipeline run (0 = use config default 15).",
    ),
) -> None:
    """Step 4 Demo: Deterministic Guardrails (`file://` & bounds block) + Terminal (y/N) HITL Approval."""
    cfg = load_config()
    effective_cap = max_requests if max_requests > 0 else cfg.max_model_calls
    coord_model = build_gemini_model(role="coordinator", config=cfg)
    backend = build_hybrid_backend(cfg.artifacts_dir)
    checkpointer = InMemorySaver()
    violations: list[GuardrailViolation] = []
    budget = SharedPipelineBudget.from_config(
        cfg,
        max_requests=effective_cap,
        on_model_pace_wait=lambda m, wait_s, used, rpm: console.print(
            f"  [dim yellow]\\[rpm-pacer:{escape(m)}] {used}/{rpm} calls in last 60s — cooling down {wait_s:.1f}s...[/dim yellow]"
        ),
        on_model_rate_limit=lambda m, wait_s, attempt, mx: console.print(
            f"  [bold yellow]\\[rate-limit:{escape(m)}] 429 — waiting {wait_s:.0f}s then retrying ({attempt}/{mx})...[/bold yellow]"
        ),
        on_transient_error=lambda m, wait_s, attempt, mx: console.print(
            f"  [bold yellow]\\[503-retry:{escape(m)}] transient server error — retrying in {wait_s:.0f}s ({attempt}/{mx})...[/bold yellow]"
        ),
    )

    mode_label = "headed" if headed else "headless"
    console.print(
        f"[cyan][harness] Opening Chromium session ({mode_label} | global cap={effective_cap} reqs, pacer={cfg.max_rpm} RPM)...[/cyan]"
    )

    with ComputerBrowserSession(
        headless=not headed,
        viewport_width=cfg.viewport_width,
        viewport_height=cfg.viewport_height,
        artifacts_dir=cfg.artifacts_dir,
    ) as session:
        subagents = build_subagents(
            session,
            config=cfg,
            hitl_enabled=True,
            pipeline_budget=budget,
            violations_sink=violations,
        )
        middleware = [
            *build_context_middleware(coord_model, backend, project_root=cfg.project_root),
            *build_coordinator_guardrails(cfg, pipeline_budget=budget, violations_sink=violations),
        ]

        agent = create_deep_agent(
            model=coord_model,
            tools=[],
            subagents=subagents,
            backend=backend,
            middleware=middleware,
            checkpointer=checkpointer,
        )

        thread_id = f"step4-{uuid.uuid4().hex[:8]}"
        run_config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}

        console.print(Panel(task, title=f"[bold cyan]Step 4 Guardrails & HITL Task[/bold cyan] (thread={thread_id})"))
        final_answer, coord_tokens, sub_tokens = _stream_agent_trace(agent, task, run_config)

    console.print("[cyan][harness] Closed Chromium session cleanly.[/cyan]\n")
    console.print(Panel(final_answer or "(no text reply)", title="[bold green]Coordinator Final Reply[/bold green]"))

    summary = Table(title="Step 4 Proof: Deterministic Guardrails & HITL")
    summary.add_column("Check", style="cyan")
    summary.add_column("Observed", style="white")
    summary.add_row("Global Gemini Requests Used", f"{budget.used_requests} / {budget.max_requests}")
    summary.add_row("Guardrail blocks recorded", str(len(violations)))
    for idx, v in enumerate(violations, start=1):
        summary.add_row(f"  Violation #{idx} (`{v.tool_name}`)", v.reason)
    summary.add_row(
        "Coordinator / Subagent Tokens",
        f"coord_in={coord_tokens.input_tokens} (cached={coord_tokens.cached_tokens}) | "
        f"sub_in={sub_tokens.input_tokens} (cached={sub_tokens.cached_tokens})",
    )
    console.print(summary)


_PRESET_DEMOS: dict[str, tuple[str, Any]] = {
    "hn": (
        (
            "Delegate to `browser-operator` to open `https://news.ycombinator.com`, save a visual "
            "proof screenshot to `demo1_hn_top.png`, and read the exact title, URL, and current point "
            "score (e.g. '142 points') of the #1 story right now. Write a short verified note to "
            "`/artifacts/demo1_hn.md` (including the https:// link and exact point score) and reply "
            "with the #1 story title and points."
        ),
        combine_verifiers(
            require_non_empty_answer(),
            require_live_grounding(),
            require_png_screenshot("demo1_hn_top.png"),
            require_artifact_file("demo1_hn.md"),
            require_regex_match(r"\b\d+\s+points?\b", "numeric point score (e.g. '123 points')"),
        ),
    ),
    "compare": (
        (
            "Compare two Python AI agent libraries: `deepagents` (LangGraph Deep Agents) and `pydantic-ai`.\n"
            "1. Use `web-researcher` to gather key features and official PyPI/docs URLs for both, saving "
            "intermediate notes in `/scratch/`.\n"
            "2. Use `browser-operator` to open `https://pypi.org/project/deepagents/` and capture a visual "
            "proof screenshot saved as `demo2_deepagents_pypi.png`.\n"
            "3. Synthesize a concise comparison report with `https://` source citations into `/artifacts/demo2_comparison.md` "
            "and reply with a 3-bullet executive summary."
        ),
        combine_verifiers(
            require_non_empty_answer(),
            require_live_grounding(),
            require_png_screenshot("demo2_deepagents_pypi.png"),
            require_artifact_file("demo2_comparison.md", required_substrings=("deepagents", "pydantic")),
            require_citations(min_urls=2, check_artifact="demo2_comparison.md"),
        ),
    ),
}


@app.command("run")
def run_cmd(
    task: str = typer.Argument(
        "",
        help="Open-ended research / computer-use task (or omit when using --demo).",
    ),
    demo: str = typer.Option(
        "",
        "--demo",
        "-d",
        help="Run a built-in verified flagship demo: 'hn' (Demo 1) or 'compare' (Demo 2).",
    ),
    headed: bool = typer.Option(
        False,
        "--headed",
        help="Open a visible Chromium window so you can watch `browser-operator` live.",
    ),
    show_scratch: bool = typer.Option(
        False,
        "--show-scratch",
        help="Print `/scratch/` RAM whiteboard files before the final scorecard.",
    ),
    max_requests: int = typer.Option(
        0,
        "--max-requests",
        help="Override global API request cap across the entire run + retries (0 = default 25).",
    ),
    max_attempts: int = typer.Option(
        0,
        "--max-attempts",
        help="Override max verification attempts (0 = default 2).",
    ),
    no_hitl: bool = typer.Option(
        False,
        "--no-hitl",
        help="Disable interactive terminal (y/N) approval prompts.",
    ),
) -> None:
    """Primary Command (Step 5): Run any task through the full DeepAgent Harness + Verify + Retry loop."""
    verifier = None
    chosen_task = task.strip()

    if demo:
        key = demo.strip().lower()
        if key not in _PRESET_DEMOS:
            raise typer.BadParameter(f"Unknown --demo '{demo}'. Choose from: {', '.join(_PRESET_DEMOS)}")
        chosen_task, verifier = _PRESET_DEMOS[key]
    elif not chosen_task:
        raise typer.BadParameter("Provide a TASK argument or pass `--demo hn` / `--demo compare`.")

    result = run_harness(
        chosen_task,
        verify=verifier,
        headed=headed,
        hitl_enabled=not no_hitl,
        max_requests=max_requests if max_requests > 0 else None,
        max_attempts=max_attempts if max_attempts > 0 else None,
        console=console,
    )
    print_harness_result(result, console=console, show_scratch=show_scratch)


@app.command("eval")
def eval_cmd(
    suite: str = typer.Option(
        "all",
        "--suite",
        "-s",
        help="Benchmark subset to run: 'all', 'static' (hallucination traps), or 'live' (browser/artifact proof).",
    ),
    case: str = typer.Option(
        "",
        "--case",
        "-c",
        help="Comma-separated case IDs to run (overrides --suite). Use --list to see IDs.",
    ),
    mode: str = typer.Option(
        "harness",
        "--mode",
        "-m",
        help="Evaluation mode: 'harness' (full DeepAgent Harness), 'baseline' (bare LLM), or 'compare' (both).",
    ),
    limit: int = typer.Option(
        0,
        "--limit",
        help="Optional maximum number of selected cases to run (0 = all).",
    ),
    headed: bool = typer.Option(
        False,
        "--headed",
        help="Open visible Chromium windows during live browser eval cases.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Stream inner coordinator/subagent steps while running each case.",
    ),
    max_requests: int = typer.Option(
        0,
        "--max-requests",
        help="Override per-case global API request cap (0 = default 25).",
    ),
    max_attempts: int = typer.Option(
        0,
        "--max-attempts",
        help="Override per-case max verification attempts (0 = default 2).",
    ),
    list_cases: bool = typer.Option(
        False,
        "--list",
        help="List all benchmark cases and their deterministic criteria without making API calls.",
    ),
) -> None:
    """Step 6 Benchmark Command: Run deterministic eval suite (static traps + live proof cases)."""
    if list_cases:
        table = Table(title="DeepAgent Harness Eval Dataset (100% Deterministic)")
        table.add_column("Case ID", style="cyan", no_wrap=True)
        table.add_column("Cat", style="magenta", no_wrap=True)
        table.add_column("Description")
        table.add_column("Deterministic Checks", style="dim")
        for c in DEFAULT_DATASET:
            criteria: list[str] = []
            if c.expected:
                criteria.append(f"expected='{c.expected}'")
            if c.trap:
                criteria.append(f"trap!='{c.trap}'")
            if c.expected_keywords:
                criteria.append(f"keywords={list(c.expected_keywords)}")
            if c.expected_regex:
                criteria.append(f"regex=/{c.expected_regex}/")
            if c.require_grounding:
                criteria.append("live_grounding")
            if c.require_artifact:
                criteria.append(f"artifact={c.require_artifact}")
            if c.require_png:
                criteria.append(f"png={c.require_png}")
            if c.min_citations:
                criteria.append(f"citations>={c.min_citations}")
            table.add_row(c.id, c.category, c.description, ", ".join(criteria))
        console.print(table)
        return

    norm_mode = mode.strip().lower()
    if norm_mode not in ("harness", "baseline", "compare"):
        raise typer.BadParameter("Invalid --mode. Choose from: harness, baseline, compare.")

    norm_suite = suite.strip().lower()
    if norm_suite not in ("all", "static", "live"):
        raise typer.BadParameter("Invalid --suite. Choose from: all, static, live.")

    parsed_ids = [cid.strip() for cid in case.split(",") if cid.strip()] if case.strip() else None
    try:
        selected = select_eval_cases(
            suite=norm_suite,  # type: ignore[arg-type]
            case_ids=parsed_ids,
            limit=limit if limit > 0 else None,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    common_kwargs: dict[str, Any] = {
        "headed": headed,
        "verbose": verbose,
        "max_requests": max_requests if max_requests > 0 else None,
        "max_attempts": max_attempts if max_attempts > 0 else None,
        "console": console,
    }

    if norm_mode == "compare":
        baseline_report = run_eval_suite(selected, mode="baseline", **common_kwargs)
        print_eval_report(baseline_report, console=console)
        harness_report = run_eval_suite(selected, mode="harness", **common_kwargs)
        print_eval_report(harness_report, console=console)
        print_eval_comparison(baseline_report, harness_report, console=console)
    else:
        report = run_eval_suite(selected, mode=norm_mode, **common_kwargs)  # type: ignore[arg-type]
        print_eval_report(report, console=console)


if __name__ == "__main__":
    app()
