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
)
from deepagent_harness.agent.s2_environment import ComputerBrowserSession
from deepagent_harness.agent.s3_tools import create_browser_tools, create_research_tools
from deepagent_harness.agent.s4_backends import build_hybrid_backend
from deepagent_harness.config import load_config

app = typer.Typer(
    name="harness",
    help="Web Research & Hybrid Computer-Use Agent Harness (LangGraph deepagents + Gemini 3.5 Flash-Lite)",
    no_args_is_help=True,
)
console = Console()


def _format_tool_preview(msg: ToolMessage) -> str:
    """Format a concise terminal preview of a ToolMessage (highlighting multimodal images)."""
    has_image = isinstance(msg.content, list) and any(
        isinstance(b, dict) and b.get("type") in ("image_url", "image")
        for b in msg.content
    )
    raw_text = (msg.text or "").strip()
    if not raw_text and not has_image:
        raw_text = str(msg.content).strip()
    preview = escape(raw_text.replace("\n", " ")[:110])
    if has_image:
        preview += " [magenta][+ PNG image sent to Gemini][/magenta]"
    return preview


def _stream_agent_trace(
    agent: Any,
    task: str,
    run_config: dict[str, Any],
) -> tuple[str, TokenUsageStats]:
    """Stream a Deep Agent run to the terminal and return `(final_answer, token_totals)`."""
    totals = TokenUsageStats()
    step_num = 0
    final_answer = ""

    for chunk in agent.stream(
        {"messages": [{"role": "user", "content": task}]},
        config=run_config,
        stream_mode="updates",
    ):
        for _node_name, update in chunk.items():
            if not isinstance(update, dict):
                continue
            messages = update.get("messages") or []
            if not isinstance(messages, list):
                messages = [messages]

            for msg in messages:
                if isinstance(msg, AIMessage):
                    step_num += 1
                    usage = extract_token_usage(msg)
                    totals.add(usage)
                    cache_note = f", cached={usage.cached_tokens}" if usage.cached_tokens else ""
                    token_tag = (
                        f"[dim](in={usage.input_tokens}{cache_note}, "
                        f"out={usage.output_tokens}, think={usage.reasoning_tokens})[/dim]"
                    )

                    if msg.tool_calls:
                        console.print(
                            f"[bold yellow]\\[iter {step_num}][/bold yellow] "
                            f"{len(msg.tool_calls)} tool call(s) {token_tag}"
                        )
                        for tc in msg.tool_calls:
                            args_preview = escape(str(tc["args"]))
                            if len(args_preview) > 140:
                                args_preview = args_preview[:140] + "..."
                            console.print(f"  [cyan]-> {tc['name']}[/cyan]({args_preview})")
                    else:
                        final_answer = msg.text or str(msg.content)
                        console.print(f"[bold green]\\[iter {step_num}] final response[/bold green] {token_tag}")

                elif isinstance(msg, ToolMessage):
                    console.print(f"     [dim]<- {msg.name}:[/dim] {_format_tool_preview(msg)}")

    return final_answer, totals


@app.command()
def info() -> None:
    """Inspect active harness configuration, thinking levels, and paths."""
    cfg = load_config()
    table = Table(title="DeepAgent Harness Configuration (Step 1)")
    table.add_column("Setting", style="cyan", no_wrap=True)
    table.add_column("Value", style="white")

    key_status = "[green]Configured[/green]" if cfg.has_api_key else "[red]Missing (set GEMINI_API_KEY in .env)[/red]"
    table.add_row("GEMINI_API_KEY", key_status)
    table.add_row("Model", cfg.model_name)
    table.add_row("Coordinator thinking_level", cfg.coordinator_thinking)
    table.add_row("Browser thinking_level", cfg.browser_thinking)
    table.add_row("Researcher thinking_level", cfg.researcher_thinking)
    table.add_row("RAM Whiteboard route", "/ (StateBackend -> /scratch/...)")
    table.add_row("Real Disk route (/artifacts/)", str(cfg.artifacts_dir))
    table.add_row("Guardrail budgets", f"{cfg.max_model_calls} model calls / {cfg.max_tool_calls} tool calls / {cfg.max_attempts} attempts")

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
    final_answer, totals = _stream_agent_trace(agent, task, run_config)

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
        final_answer, totals = _stream_agent_trace(agent, task, run_config)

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


if __name__ == "__main__":
    app()
