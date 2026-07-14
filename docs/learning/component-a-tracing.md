# Component A: Side-by-Side Tracing — LangChain vs. ADK

This is the detailed walkthrough behind the top-level README's "fastest
path" commands. It assumes you've already run:

```bash
uv run python -m src.langchain_agent.run_traced "How many customers are in Germany?"
uv run python -m src.adk_agent.run_traced   "Which country has the most customers?"
```

and have the MLflow UI open at `http://127.0.0.1:5001`. If not, see the
[README](../../README.md) first.

Both commands ask a "customers by country" question over the same Northwind
SQLite database, through the same underlying database tool
(`list-customers-by-country`, served by the MCP Toolbox on port 5000). The
interesting part isn't the answer — it's that the two frameworks produce
**differently shaped traces** for essentially the same kind of task:
LangChain does flat tool-calling, ADK does sub-agent delegation.

## The answers (observed, live run)

- LangChain (`data-query-langchain` experiment): asked *"How many customers
  are in Germany?"* → **"There are 11 customers in Germany."**
- ADK (`workflow-adk` experiment): asked *"Which country has the most
  customers?"* → **"the country with the most customers is the USA, with 13
  customers."** (Wording may vary slightly run to run since it's LLM-generated;
  the fact — USA, 13 — is stable.)

## Why `agent.py` has no MLflow, and the runner does

In both frameworks, the agent definition file is tracing-free:

- `src/langchain_agent/agent.py` builds a LangChain agent (`create_agent`)
  over a Gemini model and the Toolbox's `northwind` toolset. No `import
  mlflow` anywhere in it.
- `src/adk_agent/agent.py` builds an ADK `SequentialAgent` workflow
  (`plan -> fetch_data -> analyze -> format`). Its own docstring says: *"No
  MLflow tracing here — that is added by a later task's runner."* No
  `import mlflow` anywhere in it either.

Tracing is instead turned on by the **runner** (`run_traced.py` in each
package) before it builds/invokes the agent:

- `src/langchain_agent/run_traced.py` calls `trace_langchain()` as its first
  line inside `main()`, then builds and invokes the agent.
- `src/adk_agent/run_traced.py` sets `MLFLOW_USE_DEFAULT_TRACER_PROVIDER`
  *before any other imports*, then calls `trace_adk()` as the first line of
  `main()`, then runs the agent.

This separation is deliberate: the agent code is a clean baseline you can
run, test, or reuse with or without observability. Tracing is an
orchestration concern the *caller* opts into, not something baked into the
agent's definition.

## The tracing pattern per framework (verbatim from `src/shared/mlflow_setup.py`)

### LangChain: one line

```python
def trace_langchain() -> None:
    import mlflow
    mlflow.set_tracking_uri(config.TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_LANGCHAIN)
    mlflow.langchain.autolog()
```

The key line is `mlflow.langchain.autolog()`. Once called, MLflow patches
LangChain's internals so every graph node, LLM call, and tool call is
captured automatically — no manual span creation.

### ADK: an env var before the import, then `set_destination`

```python
def trace_adk() -> str:
    # MUST be set before importing mlflow so MLflow claims the OTel provider.
    os.environ.setdefault("MLFLOW_USE_DEFAULT_TRACER_PROVIDER", "false")
    import mlflow
    from mlflow.entities import MlflowExperimentLocation
    mlflow.set_tracking_uri(config.TRACKING_URI)
    exp = mlflow.set_experiment(config.EXPERIMENT_ADK)
    mlflow.tracing.set_destination(MlflowExperimentLocation(exp.experiment_id))
    return exp.experiment_id
```

ADK instruments itself with OpenTelemetry, and by default MLflow installs
its *own* OTel tracer provider — which would collide with ADK's. Setting
`MLFLOW_USE_DEFAULT_TRACER_PROVIDER=false` before `import mlflow` tells
MLflow not to claim that global provider, so it can coexist with ADK's own
OTel setup. `mlflow.tracing.set_destination(MlflowExperimentLocation(...))`
then explicitly routes the resulting spans to the right experiment. (There
is no `mlflow.google_adk.autolog()` — ADK tracing goes through this
env-var + `set_destination` pattern, not a one-line autolog call.)

Same idea (turn on tracing, target an experiment), two different
mechanisms, because the two frameworks instrument themselves differently
under the hood. One line for LangChain; an env var plus an explicit
destination for ADK.

## Tool calling (LangChain) vs. sub-agent calling (ADK)

This is the core lesson: the same "answer a question about
customers-by-country" task looks structurally different in each trace.

### LangChain trace: flat tool-calling

`src/langchain_agent/agent.py` builds a single LangGraph-based agent
(`create_agent`) with one tool available: `list-customers-by-country`. In
the MLflow trace for the `data-query-langchain` experiment, the model
decides on its own to call that tool, and you see:

- The LangGraph agent graph as the outer structure.
- A span named **`list-customers-by-country`**, type **TOOL**, nested under
  the graph's `tools` node — this is the actual database call, with its
  input (the country) and output (the row count) visible.

One agent, one decision point, one tool span. Nothing is nested inside
another agent — the LLM call and the tool call are siblings/children within
the same flat graph.

### ADK trace: nested sub-agent delegation

`src/adk_agent/agent.py` builds a `SequentialAgent` named `orchestrator`
with four sub-agents run in a fixed order: `plan -> fetch_data -> analyze ->
format`. In the MLflow trace for the `workflow-adk` experiment, the
structure is nested by design:

- root span **`invocation`**
  - **`invoke_agent orchestrator`** (type AGENT — the `SequentialAgent` itself)
    - **`invoke_agent plan`** (AGENT, model `gemini-3.1-flash-lite`) — restates the question as a fetch plan; no tools.
    - **`invoke_agent fetch_data`** (AGENT, model `gemini-3.5-flash`) — the only sub-agent with tools. Under its `generate_content` LLM span sit **`execute_tool list-customers-by-country`** (type TOOL) spans. This sub-agent can loop, calling the tool multiple times (in one observed run it probed per-country and produced dozens of tool-call spans) — expect `fetch_data` to be the "busy" part of an ADK trace.
    - **`invoke_agent analyze`** (AGENT, model `gemini-3.5-flash`) — reasons over the fetched data; no tools.
    - **`invoke_agent format`** (AGENT, model `gemini-3.1-flash-lite`) — turns the analysis into a short final answer; no tools.
  - Each `invoke_agent *` span has its own `call_llm` (LLM) -> `generate_content <model>` (LLM) children showing that stage's model call.

Four agents hand off in sequence; only one of them (`fetch_data`) ever
touches the database tool. The trace nesting mirrors the workflow structure
directly — you can read the pipeline stages off the span tree.

### The contrast in one sentence

LangChain here is **one agent deciding when to call a tool** (a flat tool
span under the agent); ADK here is **a fixed pipeline of sub-agents**, where
delegation itself is the structure and only one stage happens to call a
tool. Same underlying database, same kind of question, structurally
different traces because the two frameworks (and this workflow's design)
solve the problem differently.

## Per-agent experiments, and why

`src/shared/config.py` defines two separate experiment names:

```python
EXPERIMENT_LANGCHAIN = "data-query-langchain"
EXPERIMENT_ADK = "workflow-adk"
```

Each runner sets its own experiment (`trace_langchain()` sets
`data-query-langchain`; `trace_adk()` sets `workflow-adk`) before running.
Keeping them separate means the two traces never mix in the MLflow UI — you
can browse `data-query-langchain` to see only flat tool-calling runs, and
`workflow-adk` to see only sub-agent-pipeline runs, without filtering one
out of the other. This also matches how you'd run these in a real project:
each agent/service typically gets its own experiment so its trace history
stays independently searchable.

## Other config values used by both agents

From `src/shared/config.py`:

- `MODEL_REASONING = "gemini-3.5-flash"` — used by the LangChain agent's LLM
  and by ADK's `fetch_data` / `analyze` sub-agents.
- `MODEL_LITE = "gemini-3.1-flash-lite"` — used by ADK's `plan` / `format`
  sub-agents (both are simple restate/format steps, not full reasoning).
- `TRACKING_URI = "http://127.0.0.1:5001"` — the MLflow server both runners
  log traces to.
- `TOOLBOX_URL = "http://127.0.0.1:5000"` — the MCP Toolbox server providing
  `list-customers-by-country` (and other Northwind tools) to both agents.

## Running it yourself

```bash
bash scripts/run_mlflow.sh      # MLflow UI at http://127.0.0.1:5001
bash scripts/run_toolbox.sh     # DB tools at http://127.0.0.1:5000 (self-installs binary)
uv run python -m src.langchain_agent.run_traced "How many customers are in Germany?"
uv run python -m src.adk_agent.run_traced   "Which country has the most customers?"
```

Then open `http://127.0.0.1:5001`, switch between the `data-query-langchain`
and `workflow-adk` experiments, and open the most recent trace in each to
see the structures described above.
