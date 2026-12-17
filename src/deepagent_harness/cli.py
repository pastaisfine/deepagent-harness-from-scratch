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
from deepagent_harness.agent.s4_backends import build_hybrid_backend
from deepagent_harness.config import load_config

app = typer.Typer(
    name="harness",
    help="Web Research & Hybrid Computer-Use Agent Harness (LangGraph deepagents + Gemini 3.5 Flash-Lite)",
    no_args_is_help=True,
)
console = Console()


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

    totals = TokenUsageStats()
    step_num = 0
    final_answer = ""

    for chunk in agent.stream(
        {"messages": [{"role": "user", "content": task}]},
        config=run_config,
        stream_mode="updates",
    ):
        for node_name, update in chunk.items():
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
                    preview = escape((msg.text or str(msg.content)).replace("\n", " ")[:110])
                    console.print(f"     [dim]<- {msg.name}: {preview}[/dim]")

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


if __name__ == "__main__":
    app()
