# DeepAgent Harness — Master Plan & Learning Guide

A domain-specific **Web Research & Computer-Use Agent Harness** built in Python using **LangGraph `deepagents`** and **Gemini 3.5 Flash-Lite** (`gemini-3.5-flash-lite` via Google AI Studio), inspired by Tejas Kumar's *Harness Engineering* architecture (`basically-ai-harness`).

---

## 1. Mental Model: Tejas Kumar's 6 Pillars Mapped to Our Codebase

In `basically-ai-harness`, every piece was written from scratch on top of a raw chat-completions API. In our project, **`deepagents` + LangGraph** provides the heavy internal machinery, while **our harness** owns the environment lifecycle, domain tools, guardrails, and post-run verification:

| # | Tejas Kumar Pillar (`basically-ai-harness`) | How LangGraph `deepagents` Handles It | Where It Lives in `deepagent-harness` |
|---|---|---|---|
| **1** | **Tool Registry** (`1-tools.ts`) | Built-in virtual filesystem tools (`ls`, `read_file`, `write_file`, `edit_file`, `glob`, `grep`), `write_todos`, and `task` (subagents) + custom LangChain `@tool` functions bound to an active session | `src/deepagent_harness/agent/s2_environment.py`<br>`src/deepagent_harness/agent/s3_tools.py` |
| **2** | **Model** (`2-model.ts`) | `ChatGoogleGenerativeAI` (`gemini-3.5-flash-lite`) with multimodal screenshot support & per-role `thinking_level` (`medium` for coordinator, `low`/`minimal` for subagents) | `src/deepagent_harness/agent/s1_model.py` |
| **3** | **Context Management** (`3-context.ts`) | **4 layers:**<br>1. `CompositeBackend` (`StateBackend` RAM whiteboard `/scratch/...` + `FilesystemBackend` `/artifacts/`)<br>2. `SummarizationMiddleware` (auto-compaction + file offloading)<br>3. **Two specialized subagents** (`web-researcher` for stateless search/reading + `browser-operator` quarantining heavy Playwright base64 screenshots)<br>4. Gemini automatic Implicit Prefix Caching | `src/deepagent_harness/agent/s4_backends.py`<br>`src/deepagent_harness/agent/s5_subagents.py` |
| **4** | **Guardrails** (`4-guardrails.ts`) | Composable `AgentMiddleware` hooks (`ModelCallLimitMiddleware`, `ToolCallLimitMiddleware`, custom `wrap_tool_call` URL/coordinate policy) + `interrupt_on` terminal `[y/N]` approval on state-changing `browser_submit_or_confirm` (auto-bypassed in `eval`) | `src/deepagent_harness/agent/s6_guardrails.py` |
| **5** | **Agent Loop** (`5-loop.ts`) | **Inner loop:** Compiled LangGraph `StateGraph` (`create_deep_agent`) with `InMemorySaver` checkpointer (supports streaming + pause/resume interrupts).<br>**Outer loop:** Single-shot autonomous lifecycle with **in-thread feedback retry** (`max_attempts=2`, preserving `/scratch/` notes) | `src/deepagent_harness/agent/s8_harness.py` |
| **6** | **Verify (+ Eval)** (`6-harness.ts` & `eval/`) | Deterministic post-run checks (trace, `/artifacts/` files & PNG screenshots, citations) + reproducible `eval/` benchmark suite using **100% deterministic scorers** (static-fact trap cases + live artifact/trace proof cases) | `src/deepagent_harness/agent/s7_verify.py`<br>`src/deepagent_harness/eval/e1_dataset.py`<br>`src/deepagent_harness/eval/e2_scorers.py`<br>`src/deepagent_harness/eval/e3_runner.py` |

---

## 2. How the Agent Loop Works (Inner Graph + Outer Harness)

```text
Terminal CLI (`uv run harness run "..."`)
  │
  ▼
s8_harness.py :: run_harness(task)                 <── OUTER HARNESS LIFECYCLE
  ├── 1. Open ComputerBrowserSession (Playwright)  <── Harness owns environment
  ├── 2. Bind session tools + research tools
  ├── 3. Build create_deep_agent(...)              <── INNER LANGGRAPH LOOP
  │        │
  │        ├── [before_model middleware]  (check call limits, compaction trigger)
  │        ├── [Gemini 3.5 Flash-Lite]    (plans via write_todos, reads prefix cache)
  │        ├── [interrupt_on check]       (pauses in terminal for [y/N] if sensitive tool)
  │        ├── [wrap_tool_call guardrail] (validates URL domain & x/y bounds)
  │        └── [Execute Tool or Subagent] (search, browser click/screenshot, RAM file)
  │                 └── loops back to before_model until final answer or limit
  │
  ├── 4. Run s7_verify.py deterministic checks     <── CATCHES SEMANTIC FAILURES
  │        └── If FAIL & attempts < max_attempts: retry with structured feedback
  └── 5. Always close BrowserSession (`finally:`)  <── Clean teardown, zero zombie procs
```

---

## 3. Context Compaction & Prompt Caching in `deepagents` + Gemini

1. **Offloading (Preventing bloat early):** Large web pages aren't dumped into the main chat. Subagents (`s5_subagents.py`) read messy HTML and return concise summaries, or write raw notes to the `StateBackend` virtual RAM whiteboard (`/scratch/...`). `deepagents` also auto-offloads huge tool outputs into virtual files.
2. **Compaction (`SummarizationMiddleware`):** When conversation tokens cross a threshold, `deepagents` summarizes older turns and saves the full raw transcript to the backend filesystem so the agent can still `read_file` details later if needed.
3. **Prompt Caching (Claude `cache_control` vs. Gemini):**
   - Claude requires `cache_control: {"type": "ephemeral"}` breakpoints (handled automatically for Claude by `deepagents`).
   - **Gemini 3.5 Flash-Lite uses Implicit Context Caching automatically**: because `deepagents` keeps static instructions, tool schemas, and `AGENTS.md` at the *prefix* (top) of every call, Google AI Studio automatically reuses the cached KV prefix across loop iterations with zero config and reports cache hits in `usage_metadata` (which our CLI trace displays).

---

## 4. Guardrails We Enforce (`s6_guardrails.py`)

1. **Max Model Turns (`ModelCallLimitMiddleware`):** Hard cap on LLM calls per run (e.g., `run_limit=15`) so an agent stuck clicking never burns tokens endlessly.
2. **Per-Tool Budgets (`ToolCallLimitMiddleware`):** Caps heavy operations (e.g., max 8 browser actions or 6 web searches per run).
3. **URL & Coordinate Safety (`DomainAndBoundsMiddleware` via `wrap_tool_call`):**
   - Blocks `file://`, `localhost`, and private LAN IPs (`127.0.0.1`, `192.168.*`) to prevent SSRF / local file snooping.
   - Validates `(x, y)` mouse click coordinates stay inside the viewport (`1280x800`).
4. **Human-in-the-Loop Gate (`interrupt_on`):** Pauses execution in your terminal and asks for `[y/N]` confirmation before high-impact actions (e.g., `browser_submit_form` or optional OS desktop actions).

---

## 5. Domain Demos We Will Run

Our domain is **Verified Live Technical & Web Research**:

- **Demo 1 — Live Hacker News Visual Verifier (Quick smoke test):** Open Hacker News in Playwright, inspect/screenshot the #1 live story into `/artifacts/hn_top.png`, extract exact title + points, and pass deterministic verification.
- **Demo 2 — Multi-Agent Technical Research Brief (Flagship demo):** Given a comparison prompt (e.g., *"Compare the latest releases of LangGraph `deepagents` and `pydantic-ai`"*), spawn `web-researcher` subagents for fast docs/GitHub search, use Browser Computer-Use to capture visual proof screenshots of official pages, draft notes in `StateBackend` (`/scratch/`), and write a cited Markdown report to `/artifacts/report.md`—verified for real citations and non-empty artifacts.
- **Demo 3 — Interactive Visual Search & Filter (Computer-Use + HITL demo):** Visually inspect a search UI via screenshot coordinates, click & type into a filter bar, and trigger terminal human approval before submitting.

---

## 6. Planned File Tree

```text
deepagent-harness/
├── PLAN.md                         # This master architecture & step checklist
├── README.md                       # Quickstart & usage commands
├── pyproject.toml                  # uv project config & dependencies
├── .env.example                    # GEMINI_API_KEY & harness tunables
├── .gitignore                      # Ignore .venv, .env, artifacts/*
├── AGENTS.md                       # Persistent memory/persona loaded into Deep Agent
├── artifacts/                      # Real disk outputs (verified reports & screenshots)
│
├── src/deepagent_harness/
│   ├── __init__.py
│   ├── config.py                   # Typed settings (model, thinking_level, limits, viewport)
│   ├── cli.py                      # Terminal CLI (`run`, `eval`, Rich trace + cache stats)
│   │
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── s1_model.py             # Gemini 3.5 Flash-Lite factory + thinking_level config
│   │   ├── s2_environment.py       # Playwright ComputerBrowserSession (DOM + visual x/y/screenshot)
│   │   ├── s3_tools.py             # Fast research tools (ddgs, trafilatura) + session browser tools
│   │   ├── s4_backends.py          # CompositeBackend: StateBackend (RAM) + FilesystemBackend (/artifacts)
│   │   ├── s5_subagents.py         # Isolated "web-researcher" subagent config
│   │   ├── s6_guardrails.py        # Call-limit middlewares, URL/bounds middleware, interrupt_on rules
│   │   ├── s7_verify.py            # Deterministic post-run verifiers (trace, citations, artifacts)
│   │   └── s8_harness.py           # Lifecycle manager: open env -> deep agent -> verify/retry -> close
│   │
│   └── eval/
│       ├── __init__.py
│       ├── e1_dataset.py           # Benchmark cases (live facts, research tasks, hallucination traps)
│       ├── e2_scorers.py           # Deterministic scorers (keywords, regex, artifact & tool checks)
│       └── e3_runner.py            # Runs dataset & prints Rich pass/fail comparison table
│
└── tests/
    └── test_verify_and_scorers.py  # Unit tests for guardrails, verifiers, and scorers
```

---

## 7. Step-by-Step Build Checklist

We build and test one layer at a time so every concept clicks:

- [x] **Step 1 — Project Scaffold & Model + Virtual Whiteboard (`s1_model.py`, `s4_backends.py`)**
  - Initialize `uv` project, `.env`, and `config.py`.
  - Connect `gemini-3.5-flash-lite` to a minimal `create_deep_agent` with `StateBackend` + `/artifacts/` `CompositeBackend`.
  - Run a first terminal test to watch `write_todos`, RAM files, and Gemini cached token stats.
- [x] **Step 2 — Domain Tools: Fast Web Research + Hybrid Browser Computer-Use (`s2_environment.py`, `s3_tools.py`)**
  - Build `ComputerBrowserSession` in **Hybrid mode** (multimodal screenshots + `click_at(x, y)`, `type_text`, `press_key`, `scroll` + fast DOM helpers `navigate`, `get_page_text`, `list_interactive_elements`).
  - Build zero-key `web_search` (`ddgs`) and `read_webpage_markdown` (`httpx` + `trafilatura`).
  - Test visual screenshot + coordinate clicking in terminal (`--headed` and headless).
- [x] **Step 3 — Context Engineering: Two Specialized Subagents & Compaction (`s5_subagents.py`, `AGENTS.md`)**
  - Add `web-researcher` (`thinking_level="low"`, stateless search/markdown reading) and `browser-operator` (`thinking_level="medium"`, stateful Playwright actions, quarantining heavy base64 screenshots out of main coordinator context).
  - Configure `SummarizationMiddleware` compaction thresholds.
- [x] **Step 4 — Guardrails & Terminal Human-in-the-Loop (`s6_guardrails.py`)**
  - Add `ModelCallLimitMiddleware`, `ToolCallLimitMiddleware`, and custom `DomainAndBoundsMiddleware` (`wrap_tool_call` blocking `file://`/private IPs & checking `1280x800` viewport bounds).
  - Wire `interrupt_on` on state-changing `browser_submit_or_confirm` with `InMemorySaver` so terminal `[y/N]` pauses and resumes cleanly (auto-bypassed in `eval`).
- [x] **Step 5 — Outer Harness Lifecycle, Verification & In-Thread Retry (`s7_verify.py`, `s8_harness.py`, `cli.py`)**
  - Assemble single-shot `run_harness()` lifecycle (`try / finally` browser teardown, Rich iteration & token/cache trace, post-run deterministic `verify`, and **in-thread feedback retry** `max_attempts=2` preserving `/scratch/` notes).
  - Run Demo 1 & Demo 2 end-to-end.
- [ ] **Step 6 — The `eval/` Benchmark Suite (`e1_dataset.py`, `e2_scorers.py`, `e3_runner.py`, `tests/`)**
  - Build 100% deterministic scorers across static-fact hallucination trap cases and live artifact/trace proof cases + `uv run harness eval` Rich table + `pytest` unit tests.
- [ ] **Step 7 (Optional Bonus) — Docker Virtual Desktop Computer-Use Container**
  - Implement a sandboxed `DockerDesktopSession` (`Xvfb` + lightweight Linux window manager inside Docker) behind a shared `ComputerSession` interface (`--env desktop`) so OS-level computer-use cannot touch your live Hyprland desktop.
