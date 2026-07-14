# Design: Cross-framework agents (ADK ⇄ LangChain) over A2A, shared MCP DB tools, MLflow-traced, Chainlit UI

**Date:** 2026-07-14
**Status:** Approved (architecture) — pending spec review

## Goal

Build a learning/reference project that demonstrates two agent frameworks —
**Google ADK** and **LangChain** — each doing multi-agent + tool-calling work,
made to interoperate through the **A2A (Agent2Agent) protocol**, sharing a single
DB tool layer via the **MCP Toolbox for Databases**, with **per-agent MLflow
tracing** and a single **Chainlit** UI. Each agent must also run fully in
isolation; A2A composition is additive.

## Framework roles (play to strengths)

- **Google ADK** — the *orchestrator / workflow host*. Native A2A support
  (consume via `RemoteA2aAgent`; expose via `to_a2a()`), plus workflow primitives
  (`SequentialAgent`). It is the A2A **client** in combined mode.
- **LangChain** — the *data-query specialist*. Large tool ecosystem; a
  tool-calling agent (LangGraph `create_react_agent`) over DB tools. No native
  A2A, so it is wrapped as an A2A **server** using the `a2a` SDK.

## Components (processes)

1. **MCP Toolbox server** (`genai-toolbox`) — connects to **Northwind SQLite**,
   exposes parameterized, **read-only** SQL tools defined in `tools.yaml`
   (e.g. `search-products`, `get-order-details`, `list-customers-by-country`,
   `run-readonly-sql`). Single source of DB truth, consumed by BOTH frameworks.
   Docs: https://adk.dev/integrations/mcp-toolbox-for-databases/index.md and
   https://docs.langchain.com/oss/python/integrations/tools/mcp_toolbox
2. **LangChain data-query agent** — LangGraph `create_react_agent` loading Toolbox
   tools via `toolbox-langchain`. Runs **standalone**, and is also wrapped as an
   **A2A server** (`a2a` SDK + AgentExecutor adapter).
3. **ADK workflow orchestrator** — a `SequentialAgent`:
   `plan → fetch-data → analyze → format`. The `fetch-data` node is a
   `RemoteA2aAgent` → the LangChain A2A server (combined mode), OR a local ADK
   agent using `ToolboxToolset` directly (standalone mode). `analyze`/`format`
   are local `LlmAgent`s. Docs: A2A consuming
   https://adk.dev/a2a/quickstart-consuming/index.md , exposing
   https://adk.dev/a2a/quickstart-exposing/index.md , Sequential
   https://adk.dev/agents/workflow-agents/sequential-agents/index.md
4. **Chainlit UI** — one app, a **Chat Profile selector**:
   `ADK Workflow` · `LangChain Data-Query` · `Combined (A2A)`.
5. **MLflow** at `http://127.0.0.1:5001` — per-agent experiments (see below).

## Model assignment

- `gemini-3.5-flash` → reasoning-heavy roles: ADK orchestrator/`analyze`,
  LangChain agent.
- `gemini-3.1-flash-lite` → cheap roles: ADK `plan`/`format`.

Exact model ID strings validated against the live Gemini API during
implementation (LangChain docs currently use `google_genai:gemini-3.5-flash` /
`gemini-3.1-flash-lite`, which corroborates the requested IDs).

## MLflow tracing (per-agent, caller-owned)

Follows the user's supplied patterns. **Agent definition files contain NO MLflow
code**; tracing is enabled only in the runner/caller layer (remove it → clean
baseline). See memory `mlflow-tracing-prefs`.

- Experiment **`data-query-langchain`** — `mlflow.langchain.autolog()`.
- Experiment **`workflow-adk`** — set `MLFLOW_USE_DEFAULT_TRACER_PROVIDER=false`
  (before `import mlflow`) + `mlflow.tracing.set_destination(
  MlflowExperimentLocation(exp_id))`. OTLP-exporter variant documented as the
  docs-canonical alternative.
- **Do NOT use `mlflow.google_adk.autolog()`** — it does not exist.
- **No gateway cost-span-processor** — we call Gemini directly with real model
  IDs, so MLflow prices tokens natively.
- **Combined (A2A) mode → two separate traces per turn**, one per process
  (ADK orchestrator in `workflow-adk`, LangChain work in `data-query-langchain`).
  Correlate by session id / timestamp. No cross-process OTel context propagation.
- Chainlit's runner layer applies the same per-agent tracing setup, so UI turns
  are traced identically to CLI runs.

## Isolation guarantee

Each agent is a self-contained package with its own entrypoint and runs without
the other:

- `langchain_agent/` → standalone runner (direct Toolbox tools) OR A2A server.
- `adk_agent/` → standalone runner (local Toolbox sub-agent) OR combined mode
  (A2A remote sub-agent). Combined mode is purely additive config.

## Repo shape

```
src/
  toolbox/tools.yaml          # shared MCP DB tool defs (Northwind SQLite)
  langchain_agent/
    agent.py                  # build_agent() — NO mlflow
    run_traced.py             # standalone runner + autolog
    a2a_server.py             # wrap agent as A2A server
  adk_agent/
    agent.py                  # SequentialAgent + sub-agents — NO mlflow
    run_traced.py             # standalone runner + set_destination
    remote.py                 # RemoteA2aAgent wiring for combined mode
  shared/
    mlflow_setup.py           # per-agent tracing helpers
    gemini.py                 # model config
    db.py                     # Northwind bootstrap
  chainlit_app/app.py         # one UI, 3 chat profiles
data/northwind.sqlite
scripts/                      # run_toolbox, run_a2a_server, run_mlflow, run_all
docs/superpowers/specs/       # this doc
```

## Data flow — Combined mode

`Chainlit → ADK orchestrator → [plan] → [RemoteA2aAgent → LangChain A2A server →
Toolbox → SQLite] → [analyze] → [format] → Chainlit`. Two traces emitted (one per
process).

## Error handling

- A2A server down → ADK orchestrator surfaces a clear "data specialist
  unavailable" message; standalone ADK still works via local Toolbox.
- Toolbox tools are **read-only**, parameterized SQL → no injection/mutation.
- Model/tool errors bubble up as trace-visible spans + a friendly Chainlit
  message.

## Testing

- **Unit:** Toolbox tool contracts (params → expected SQL/rows); each agent built
  with a mocked model.
- **Integration:** LangChain agent answers a known Northwind query; ADK standalone
  workflow end-to-end; A2A round-trip (spin server, call, assert).
- **Manual:** Chainlit smoke test of all 3 profiles; confirm MLflow shows traces
  in both experiments.

## Open items to confirm during implementation

1. Exact A2A-wrapping code for the LangGraph agent (`a2a` SDK AgentExecutor) —
   verify against current A2A samples.
2. Exact `genai-toolbox` install/run method (binary vs Docker) and SQLite source
   config in `tools.yaml`.
3. Chainlit + ADK `Runner` streaming integration details.
4. Final Gemini model ID strings via live API listing.
```
