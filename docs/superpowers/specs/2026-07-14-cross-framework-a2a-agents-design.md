# Design: MLflow tracing patterns for ADK & LangChain agents (learning-first, layered), shared MCP DB tools, Chainlit UI, optional A2A interop

**Date:** 2026-07-14
**Status:** Approved — re-scoped 2026-07-14 to a learning-first, three-component deliverable.

> **⚠️ Component B re-scoped (2026-07-15):** the "Chainlit UI" described below was
> **not** built. Component B shipped instead as ADK's built-in `adk web` + a
> small LangChain Rich terminal chat (each framework in its own local interface;
> Chainlit dropped, LangGraph Studio avoided because it needs a LangSmith login).
> See [`docs/learning/component-b-ui.md`](../../learning/component-b-ui.md).

## What we are shipping (authoritative)

A **teaching artifact** that shows a code-literate colleague — who uses **neither**
Google ADK nor LangChain today — how to add **MLflow tracing** to an agent in each
framework, and lets them **try it in conversation** and **watch the mechanics**
(tool calling and sub-agent delegation) happen, both live and in the trace.

**Success =** the colleague can (1) run it easily, (2) understand the tracing setup
pattern for each framework, and (3) see *how* an agent calls a tool and delegates to
a sub-agent. Impressiveness is explicitly secondary to understanding.

Because the audience knows neither framework, **learning is a first-class, shipped
deliverable**: every component ships with a README that explains, in plain terms,
what an agent / tool call / sub-agent is and how *that framework* expresses it — with
real, copyable code. No framework knowledge is assumed; programming fluency is.

## The three components (build order = priority, each independently shippable)

We build **A → B → C** as stackable layers. Every layer runs and teaches on its own;
we ship whatever we reach. Nothing already built (config, DB bootstrap, the
`mlflow_setup.py` tracing helpers, the MCP Toolbox tool layer) is specific to any one
layer — it is shared foundation.

### Component A — Traced standalone agents (the lesson core)

Two isolated, standalone-runnable agents over the shared Northwind tools:

- **LangChain** data-query agent — LangGraph `create_react_agent`, demonstrates
  **tool calling**. Traced via one line: `mlflow.langchain.autolog()`.
- **ADK** workflow agent — `SequentialAgent` (plan → fetch → analyze → format),
  demonstrates **sub-agent calling**. Traced via
  `set_destination(MlflowExperimentLocation(exp_id))` after
  `MLFLOW_USE_DEFAULT_TRACER_PROVIDER=false`.

Each runs from the CLI (`python -m ...run_traced "question"`), prints an answer, and
emits a trace to its **own** MLflow experiment. The learner opens MLflow and sees the
tool-call spans (LangChain) and the four sub-agent spans (ADK) directly in the trace.

**The teaching centerpiece:** the *same* Northwind question, answered by both
frameworks, with the two traces shown **side by side** in the README. Same task, two
tracing patterns — the clearest possible contrast.

### Component B — Conversational UI (try-it + watch the mechanics)

A single **Chainlit** app with **two** chat profiles (`LangChain Data-Query`,
`ADK Workflow`). The colleague picks a profile, chats, and — crucially — **each tool
call and sub-agent step is surfaced as a visible step in the chat** (`cl.Step`), while
the same run is traced to MLflow. This is the "run easily + see how it works" layer:
observing the mechanics live is a learning feature, not a side effect. Per-profile
tracing is applied once per session (mirrors the exact same helper calls as the CLI
runners, so the pattern the learner saw in Component A reappears unchanged).

### Component C — A2A interop (advanced showcase, optional top layer)

The "cool" layer, deliberately last because it is least essential to the learning goal
and heaviest to run. LangChain is wrapped as an **A2A server**; ADK calls it via
`RemoteA2aAgent` (combined mode); a third `Combined (A2A)` Chainlit profile is added.
Combined mode emits **two traces per turn** (one per process). Teaches how two
frameworks interoperate while **each still traces independently**.

## Framework roles (play to strengths)

- **Google ADK** — orchestrator / workflow host. `SequentialAgent` primitive;
  native A2A (`RemoteA2aAgent` to consume, `to_a2a()`/executor to expose). In
  Component C combined mode it is the A2A **client**.
- **LangChain** — data-query specialist. `create_react_agent` over DB tools. No native
  A2A, so in Component C it is wrapped as an A2A **server** using the `a2a` SDK.

## Shared foundation (already built, Tasks 1–5)

1. **MCP Toolbox server** (`toolbox` binary v1.6.0, self-bootstrapped by
   `scripts/run_toolbox.sh` into gitignored `bin/`) over **Northwind SQLite**,
   exposing parameterized, **read-only** SQL tools from `src/toolbox/tools.yaml`
   (`search-products`, `list-customers-by-country`, `get-order-details`). Single source
   of DB truth, consumed by both frameworks. Live-verified over `/mcp` JSON-RPC.
2. `src/shared/config.py` — model ids, ports, uris, per-agent experiment names.
3. `src/shared/db.py` — Northwind bootstrap.
4. `src/shared/mlflow_setup.py` — `trace_langchain()` / `trace_adk()`. **This is the
   core lesson in code form.**

## Model assignment

- `gemini-3.5-flash` → reasoning-heavy roles: LangChain agent, ADK `analyze`/`fetch`.
- `gemini-3.1-flash-lite` → cheap roles: ADK `plan`/`format`.

Exact model IDs validated against the live Gemini API before the first real agent run.

## MLflow tracing (per-agent, caller-owned) — the thing being taught

- **Agent definition files (`*/agent.py`) contain NO MLflow code.** Tracing lives only
  in the runner/caller layer (CLI runner, Chainlit session start, A2A server startup).
  Remove it → clean baseline. This separation *is* the lesson.
- Experiment **`data-query-langchain`** — `mlflow.langchain.autolog()`.
- Experiment **`workflow-adk`** — `MLFLOW_USE_DEFAULT_TRACER_PROVIDER=false` (before
  `import mlflow`) + `mlflow.tracing.set_destination(MlflowExperimentLocation(exp_id))`.
- **Do NOT use `mlflow.google_adk.autolog()`** — it does not exist.
- No gateway cost-span-processor — Gemini is called directly with real model IDs.
- Component C combined mode → **two separate traces per turn**, correlated by session
  id / timestamp. No cross-process OTel propagation.

## Observability of mechanics (learning requirement)

- In **traces** (all components): tool-call spans and ADK sub-agent spans must be
  visible — this is inherent to autolog / ADK instrumentation.
- In the **Chainlit UI** (Component B/C): each tool call and each sub-agent step is
  rendered as a `cl.Step` so the learner watches the reasoning/delegation unfold in the
  conversation, not just the final answer.
- Note: the Toolbox tools carry default MCP annotations `readOnlyHint:false,
  destructiveHint:true` for the `sqlite-sql` kind. All statements are SELECT-only and
  parameterized, so they are read-only in practice; acceptable for this learning app.
  If a framework surfaces `destructiveHint` as a confirmation prompt that harms the
  demo, override the annotation — otherwise leave it and note it in the README.

## Isolation guarantee

Each agent is a self-contained package with its own entrypoint and runs without the
other: `langchain_agent/` (standalone runner, later also A2A server) and `adk_agent/`
(standalone runner, later also combined mode). Combined mode (Component C) is purely
additive config.

## Repo shape

```
src/
  toolbox/tools.yaml          # shared MCP DB tools (Northwind SQLite) — DONE
  shared/                     # config, db, mlflow_setup — DONE
  langchain_agent/
    agent.py                  # build_agent() — NO mlflow            [Component A]
    run_traced.py             # standalone runner + autolog          [Component A]
    a2a_server.py             # wrap agent as A2A server             [Component C]
  adk_agent/
    agent.py                  # SequentialAgent + sub-agents — NO mlflow  [Component A]
    run_traced.py             # standalone runner + set_destination  [Component A]
    remote.py                 # RemoteA2aAgent wiring for combined   [Component C]
  chainlit_app/app.py         # 2 profiles (A/B), +1 Combined (C)    [Component B/C]
data/northwind.sqlite         # generated, gitignored
scripts/                      # run_toolbox(DONE), run_mlflow(DONE), run_chainlit,
                              # run_a2a_server, run_all
docs/superpowers/specs/       # this doc
README.md                     # top-level "start here" for the colleague
```

## Data flow

- **Component A (standalone):** `CLI → agent → Toolbox → SQLite`; one trace per run.
- **Component B (UI):** `Chainlit → agent (steps surfaced) → Toolbox → SQLite`;
  one trace per turn in the chosen experiment.
- **Component C (combined):** `Chainlit → ADK orchestrator → [RemoteA2aAgent →
  LangChain A2A server → Toolbox → SQLite] → analyze → format`; two traces per turn.

## Error handling

- A2A server down (Component C) → ADK surfaces a clear "data specialist unavailable"
  message; standalone ADK still works via local Toolbox.
- Toolbox tools are read-only, parameterized SQL → no injection/mutation.
- Model/tool errors surface as trace-visible spans + a friendly Chainlit message.

## Testing

- **Unit/contract:** Toolbox tool contract; each agent built (mocked model where
  possible).
- **Integration:** LangChain answers a known Northwind query with a visible trace; ADK
  standalone workflow end-to-end (4-step trace); A2A round-trip (Component C).
- **Manual:** Chainlit smoke test of each profile; confirm MLflow shows traces in the
  correct experiment(s), and that tool/sub-agent steps render in the UI.

## Learning deliverables (first-class)

- **Top-level `README.md`** — "start here": what this teaches, prerequisites, and the
  fastest path to seeing a trace.
- **Component A README section** — the two tracing patterns side by side, same question
  both frameworks, annotated traces; a plain-language "what is a tool call / sub-agent"
  primer for a non-framework user.
- **Component B README section** — run the UI, pick a profile, watch the steps.
- **Component C README section** — how A2A ties them together while each still traces.

## Out of scope (YAGNI)

- Production auth, non-SQLite databases, LiteLLM gateway / cost pricing, cross-process
  OTel context propagation, deployment/CI.
