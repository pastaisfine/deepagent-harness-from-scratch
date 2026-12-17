# DeepAgent Harness

A domain-specific **Web Research & Hybrid Computer-Use Agent Harness** built in Python with **LangGraph `deepagents`** and **Gemini 3.5 Flash-Lite**.

See [PLAN.md](./PLAN.md) for the full architecture and step-by-step build guide.

## Quickstart (Steps 1–5)

```bash
cd deepagent-harness
cp .env.example .env
# Add your GEMINI_API_KEY from Google AI Studio to .env

uv sync
uv run harness info

# Primary Autonomous Harness Command (Step 5: Full Lifecycle + Verify + In-Thread Retry!)
uv run harness run --demo hn --headed                  # Demo 1: Live Hacker News Visual Verifier
uv run harness run --demo compare --show-scratch       # Demo 2: Multi-Agent Framework Comparison Brief
uv run harness run "Research Python PEP 723 inline script metadata and write a cited summary to /artifacts/pep723.md"

# Earlier Step-by-Step Learning Demos
uv run harness step1-demo
uv run harness step2-demo --headed
uv run harness step3-demo --headed
uv run harness step4-demo --headed
```
