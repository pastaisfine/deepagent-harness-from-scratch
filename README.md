# DeepAgent Harness

A domain-specific **Web Research & Hybrid Computer-Use Agent Harness** built in Python with **LangGraph `deepagents`** and **Gemini 3.5 Flash-Lite**.

See [PLAN.md](./PLAN.md) for the full architecture and step-by-step build guide.

## Quickstart (Step 1)

```bash
cd deepagent-harness
cp .env.example .env
# Add your GEMINI_API_KEY from Google AI Studio to .env

uv sync
uv run harness step1-demo
```
