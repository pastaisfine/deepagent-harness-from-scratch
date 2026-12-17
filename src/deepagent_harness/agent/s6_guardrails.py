"""Pillar 4 — Guardrails & Terminal Human-in-the-Loop (`s6_guardrails.py`).

Deterministic constraints the LLM cannot talk its way around:
  1. `ModelCallLimitMiddleware` & `ToolCallLimitMiddleware`: hard caps on LLM
     iterations and tool invocations (for both Coordinator and Subagents).
  2. `DomainAndBoundsMiddleware` (`wrap_tool_call`):
     - Blocks `file://`, `javascript:`, `localhost`, loopback, cloud-metadata,
       and private LAN IPs (`127.*`, `10.*`, `172.16-31.*`, `192.168.*`) to
       prevent SSRF and local file snooping.
     - Enforces `0 <= x <= 1280` and `0 <= y <= 800` on coordinate click tools.
  3. Terminal Human-in-the-Loop (`interrupt_on` + `Command(resume=...)`):
     pauses the LangGraph loop in your terminal for `[y/N]` confirmation whenever
     a state-changing action (`browser_submit_or_confirm`) is requested.
"""

from __future__ import annotations

import ipaddress
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import urlparse

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm

from deepagent_harness.config import HarnessConfig, load_config

_URL_TOOLS = {"browser_navigate", "read_webpage_markdown"}
_XY_TOOLS = {"browser_click_at", "browser_submit_or_confirm"}
_BLOCKED_HOSTNAMES = {"localhost", "localhost.localdomain", "metadata.google.internal"}


@dataclass
class GuardrailViolation:
    """Record of a deterministic guardrail block during a harness run."""

    tool_name: str
    reason: str
    args: dict[str, Any]


class SharedPipelineBudget:
    """Thread-safe global Gemini request cap + sliding-window RPM pacer.

    Shared across the Main Coordinator AND all parallel Subagents so a single
    pipeline run NEVER exceeds `max_requests` (default 15) in total, and paces
    bursts to stay under Google AI Studio Free Tier's 15 RPM quota.
    """

    def __init__(
        self,
        *,
        max_requests: int = 15,
        max_rpm: int = 12,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        on_pace_wait: Callable[[float, int, int], None] | None = None,
    ) -> None:
        self.max_requests = max_requests
        self.max_rpm = max_rpm
        self.window_seconds = window_seconds
        self._clock = clock
        self._sleep = sleeper
        self._on_pace_wait = on_pace_wait

        self._lock = threading.Lock()
        self.used_requests = 0
        self.budget_exhausted_events = 0
        self.total_paced_seconds = 0.0
        self._timestamps: deque[float] = deque()

    def try_acquire(self) -> tuple[bool, int]:
        """Atomically reserve 1 Gemini API call slot (pacing for RPM if needed).

        Returns `(allowed, request_number)`. If `allowed` is `False`, the global
        pipeline cap (`max_requests`) has been reached and no API call should fire.
        """
        with self._lock:
            if self.used_requests >= self.max_requests:
                self.budget_exhausted_events += 1
                return False, self.used_requests

            if self.max_rpm > 0:
                now = self._clock()
                while self._timestamps and (now - self._timestamps[0]) >= self.window_seconds:
                    self._timestamps.popleft()

                if len(self._timestamps) >= self.max_rpm:
                    wait_sec = self.window_seconds - (now - self._timestamps[0]) + 0.05
                    if wait_sec > 0:
                        if self._on_pace_wait is not None:
                            self._on_pace_wait(wait_sec, len(self._timestamps), self.max_rpm)
                        self._sleep(wait_sec)
                        self.total_paced_seconds += wait_sec
                    now = self._clock()
                    while self._timestamps and (now - self._timestamps[0]) >= self.window_seconds:
                        self._timestamps.popleft()

                self._timestamps.append(self._clock())

            self.used_requests += 1
            return True, self.used_requests


class PipelineBudgetMiddleware(AgentMiddleware[Any, Any, Any]):
    """Enforces `SharedPipelineBudget` across Coordinator and Subagent model calls."""

    def __init__(self, budget: SharedPipelineBudget, *, agent_label: str = "agent") -> None:
        super().__init__()
        self.budget = budget
        self.agent_label = agent_label

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        allowed, count = self.budget.try_acquire()
        if not allowed:
            return AIMessage(
                content=(
                    f"[PIPELINE REQUEST CAP REACHED: {count}/{self.budget.max_requests} "
                    f"total Gemini requests used across pipeline.] Stopping `{self.agent_label}` "
                    "gracefully so your API quota does not error."
                )
            )
        return handler(request)


def validate_url_safety(
    url: str,
    *,
    allow_data_urls: bool = False,
    blocked_domains: set[str] | None = None,
) -> str | None:
    """Return an error reason if `url` violates scheme/SSRF rules, else `None`."""
    raw = (url or "").strip()
    if not raw:
        return "URL cannot be empty."

    parsed = urlparse(raw)
    scheme = (parsed.scheme or "").lower()

    if allow_data_urls and scheme == "data":
        return None

    if scheme not in ("http", "https"):
        return f"Scheme '{scheme or '(none)'}://' is blocked. Only http:// and https:// URLs are permitted."

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return f"URL '{raw}' is missing a valid hostname."

    if host in _BLOCKED_HOSTNAMES or host.endswith(".local") or host.endswith(".internal"):
        return f"Host '{host}' is blocked by local/internal network policy."

    if blocked_domains:
        for domain in blocked_domains:
            d = domain.lower().lstrip(".")
            if host == d or host.endswith(f".{d}"):
                return f"Domain '{host}' is on the blocked-domains list."

    # Block literal loopback, private LAN, link-local (169.254.169.254), or reserved IPs
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None

    if ip is not None and (
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    ):
        return f"IP address '{host}' is blocked (private/loopback/link-local SSRF protection)."

    return None


def validate_xy_bounds(
    x: Any,
    y: Any,
    *,
    viewport_width: int = 1280,
    viewport_height: int = 800,
) -> str | None:
    """Return an error reason if `(x, y)` lies outside the viewport, else `None`."""
    try:
        ix, iy = int(x), int(y)
    except (TypeError, ValueError):
        return f"Coordinates ({x!r}, {y!r}) must be integers."

    if not (0 <= ix <= viewport_width and 0 <= iy <= viewport_height):
        return (
            f"Coordinates (x={ix}, y={iy}) are outside the "
            f"0..{viewport_width} x 0..{viewport_height} viewport."
        )
    return None


class DomainAndBoundsMiddleware(AgentMiddleware[Any, Any, Any]):
    """Intercepts tool calls to enforce URL SSRF safety and viewport click bounds."""

    def __init__(
        self,
        *,
        viewport_width: int = 1280,
        viewport_height: int = 800,
        allow_data_urls: bool = False,
        blocked_domains: set[str] | None = None,
        violations_sink: list[GuardrailViolation] | None = None,
    ) -> None:
        super().__init__()
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self.allow_data_urls = allow_data_urls
        self.blocked_domains = blocked_domains or set()
        self.violations: list[GuardrailViolation] = (
            violations_sink if violations_sink is not None else []
        )

    def _check_request(self, tool_name: str, args: dict[str, Any]) -> str | None:
        if tool_name in _URL_TOOLS or "url" in args:
            url_val = args.get("url")
            if isinstance(url_val, str):
                err = validate_url_safety(
                    url_val,
                    allow_data_urls=self.allow_data_urls,
                    blocked_domains=self.blocked_domains,
                )
                if err:
                    return err

        if tool_name in _XY_TOOLS:
            err = validate_xy_bounds(
                args.get("x"),
                args.get("y"),
                viewport_width=self.viewport_width,
                viewport_height=self.viewport_height,
            )
            if err:
                return err

        if tool_name == "browser_scroll":
            try:
                delta = abs(int(args.get("delta_y", 0)))
            except (TypeError, ValueError):
                return "Scroll delta_y must be an integer."
            if delta > 5_000:
                return f"Scroll delta_y ({args.get('delta_y')}) exceeds max single-step scroll of +/-5000px."

        return None

    def wrap_tool_call(
        self,
        request: Any,
        handler: Callable[[Any], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        tc = request.tool_call
        tool_name = str(tc.get("name") or "")
        args = dict(tc.get("args") or {})

        reason = self._check_request(tool_name, args)
        if reason is not None:
            self.violations.append(
                GuardrailViolation(tool_name=tool_name, reason=reason, args=args)
            )
            return ToolMessage(
                content=f"[GUARDRAIL BLOCKED `{tool_name}`] {reason}",
                name=tool_name,
                tool_call_id=str(tc.get("id") or ""),
            )

        return handler(request)


def build_coordinator_guardrails(
    config: HarnessConfig | None = None,
    *,
    pipeline_budget: SharedPipelineBudget | None = None,
    violations_sink: list[GuardrailViolation] | None = None,
) -> list[AgentMiddleware[Any, Any, Any]]:
    """Build global pipeline budget + iteration/tool budget + policy middlewares."""
    cfg = config or load_config()
    middlewares: list[AgentMiddleware[Any, Any, Any]] = []
    if pipeline_budget is not None:
        middlewares.append(PipelineBudgetMiddleware(pipeline_budget, agent_label="coordinator"))
    middlewares.extend(
        [
            ModelCallLimitMiddleware(run_limit=cfg.max_model_calls, exit_behavior="end"),
            ToolCallLimitMiddleware(run_limit=cfg.max_tool_calls, exit_behavior="continue"),
            DomainAndBoundsMiddleware(
                viewport_width=cfg.viewport_width,
                viewport_height=cfg.viewport_height,
                violations_sink=violations_sink,
            ),
        ]
    )
    return middlewares


def build_subagent_guardrails(
    role: str,
    config: HarnessConfig | None = None,
    *,
    pipeline_budget: SharedPipelineBudget | None = None,
    allow_data_urls: bool = False,
    blocked_domains: set[str] | None = None,
    violations_sink: list[GuardrailViolation] | None = None,
) -> list[AgentMiddleware[Any, Any, Any]]:
    """Build shared pipeline budget + call-limit + URL/coordinate guardrails for a subagent."""
    cfg = config or load_config()
    middlewares: list[AgentMiddleware[Any, Any, Any]] = []
    if pipeline_budget is not None:
        middlewares.append(PipelineBudgetMiddleware(pipeline_budget, agent_label=f"subagent:{role}"))
    middlewares.extend(
        [
            ModelCallLimitMiddleware(run_limit=8, exit_behavior="end"),
            ToolCallLimitMiddleware(run_limit=10, exit_behavior="continue"),
            DomainAndBoundsMiddleware(
                viewport_width=cfg.viewport_width,
                viewport_height=cfg.viewport_height,
                allow_data_urls=allow_data_urls,
                blocked_domains=blocked_domains,
                violations_sink=violations_sink,
            ),
        ]
    )
    if role == "researcher":
        middlewares.append(
            ToolCallLimitMiddleware(tool_name="web_search", run_limit=5, exit_behavior="continue")
        )
    return middlewares


# ======================================================================
# Terminal Human-in-the-Loop (`interrupt_on` Pause & Resume)
# ======================================================================

ApprovalDecider = Callable[[dict[str, Any]], tuple[bool, str]]


def terminal_approval_prompt(
    action_request: dict[str, Any],
    *,
    console: Console | None = None,
) -> tuple[bool, str]:
    """Display a Rich approval panel in the terminal and ask `[y/N]`."""
    ui = console or Console()
    tool_name = action_request.get("name", "unknown_tool")
    args = action_request.get("args", {})
    summary = args.get("action_summary") or action_request.get("description") or str(args)

    body = (
        f"[bold yellow]Tool:[/bold yellow] {tool_name}\n"
        f"[bold yellow]Args:[/bold yellow] {args}\n"
        f"[bold yellow]Intent:[/bold yellow] {summary}"
    )
    ui.print()
    ui.print(
        Panel(
            body,
            title="[bold red]HUMAN-IN-THE-LOOP APPROVAL REQUIRED[/bold red]",
            border_style="red",
        )
    )
    approved = Confirm.ask("[bold cyan]Approve this state-changing action?[/bold cyan]", default=False, console=ui)
    if approved:
        ui.print("[green]-> Approved! Resuming LangGraph thread...[/green]\n")
        return True, ""
    ui.print("[red]-> Rejected by user. Sending rejection back to agent...[/red]\n")
    return False, "User rejected this state-changing action in terminal."


def build_resume_command(
    interrupts: tuple[Any, ...] | list[Any],
    *,
    decider: ApprovalDecider | None = None,
    console: Console | None = None,
) -> Command[Any]:
    """Convert pending LangGraph HITL interrupt(s) into a `Command(resume=...)`."""
    decide_fn = decider or (lambda req: terminal_approval_prompt(req, console=console))

    if len(interrupts) == 1:
        action_requests = interrupts[0].value.get("action_requests", [])
        decisions = [_to_decision(*decide_fn(req)) for req in action_requests]
        return Command(resume={"decisions": decisions})

    keyed_resume: dict[str, Any] = {}
    for intr in interrupts:
        action_requests = intr.value.get("action_requests", [])
        decisions = [_to_decision(*decide_fn(req)) for req in action_requests]
        keyed_resume[intr.id] = {"decisions": decisions}
    return Command(resume=keyed_resume)


def _to_decision(approved: bool, message: str) -> dict[str, Any]:
    if approved:
        return {"type": "approve"}
    return {"type": "reject", "message": message or "Action rejected by human operator."}
