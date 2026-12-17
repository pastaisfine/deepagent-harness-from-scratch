# DeepAgent Harness

A domain-specific **Web Research & Hybrid Computer-Use Agent Harness** built in Python with **LangGraph `deepagents`** and **Gemini 3.5 Flash-Lite**.

See [PLAN.md](./PLAN.md) for the full architecture and step-by-step build guide.

## Quickstart (Steps 1–6)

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

# Step 6: Deterministic Eval Benchmark Suite (Static Traps + Live Browser/Artifact Proofs)
uv run harness eval --list                             # inspect dataset & deterministic checks (0 API calls)
uv run harness eval --suite static                     # fast 3-case static hallucination trap suite
uv run harness eval --suite live --headed              # 2-case live browser & research proof suite
uv run harness eval --mode compare --suite static      # side-by-side: Bare Gemini vs DeepAgent Harness
uv run harness eval                                    # full 5-case benchmark + saved JSON report

# Earlier Step-by-Step Learning Demos
uv run harness step1-demo
uv run harness step2-demo --headed
uv run harness step3-demo --headed
uv run harness step4-demo --headed
```
