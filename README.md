# DeepAgent Harness

A domain-specific **Web Research & Hybrid Computer-Use Agent Harness** built in Python with **LangGraph `deepagents`** and **Gemini 3.5 Flash-Lite**.

See [PLAN.md](./PLAN.md) for the full architecture and step-by-step build guide.

## Quickstart (Steps 1–3)

```bash
cd deepagent-harness
cp .env.example .env
# Add your GEMINI_API_KEY from Google AI Studio to .env

uv sync
uv run harness info
uv run harness step1-demo

# Step 2: Hybrid Browser Computer-Use + Web Research
uv run harness step2-demo            # headless Chromium
uv run harness step2-demo --headed   # watch Chromium click live on your screen!

# Step 3: Two Subagents (`web-researcher` + `browser-operator`), AGENTS.md & Compaction
uv run harness step3-demo --headed   # prints live subagent steps + /scratch/ RAM notes!

# Step 4: Deterministic Guardrails + Terminal [y/N] Human-in-the-Loop Approval
uv run harness step4-demo --headed   # blocks file:///etc/hostname & pauses for [y/n] approval!
```
