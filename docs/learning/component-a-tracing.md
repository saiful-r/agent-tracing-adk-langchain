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
- `src/adk_agent/run_traced.py` calls `setup_adk_tracing()` (from
  `src/shared/otel_setup.py`) as the first line of `main()` — this sets the
  `MLFLOW_USE_DEFAULT_TRACER_PROVIDER` env var, the OTel tracer provider, and
  the OpenInference instrumentor *before* the deferred `google.adk` imports
  inside `_run()` execute — then runs the agent, then flushes/shuts down the
  tracer provider.

This separation is deliberate: the agent code is a clean baseline you can
run, test, or reuse with or without observability. Tracing is an
orchestration concern the *caller* opts into, not something baked into the
agent's definition.

## The tracing pattern per framework

### LangChain: one line (verbatim from `src/shared/mlflow_setup.py`)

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

### ADK: OTLP + OpenInference instrumentation (verbatim from `src/shared/otel_setup.py`)

```python
import os
os.environ.setdefault("MLFLOW_USE_DEFAULT_TRACER_PROVIDER", "false")
import mlflow
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from openinference.instrumentation.google_adk import GoogleADKInstrumentor
from src.shared import config

def setup_adk_tracing() -> str:
    """Route Google ADK spans to MLflow via OTLP + OpenInference instrumentation.
    Populates the trace Request/Response columns (unlike set_destination/native OTLP).
    MUST be called before importing/constructing any google.adk component."""
    mlflow.set_tracking_uri(config.TRACKING_URI)
    exp = mlflow.set_experiment(config.EXPERIMENT_ADK)
    exporter = OTLPSpanExporter(
        endpoint=f"{config.TRACKING_URI.rstrip('/')}/v1/traces",
        headers={"x-mlflow-experiment-id": exp.experiment_id},
    )
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    GoogleADKInstrumentor().instrument(tracer_provider=provider)
    return exp.experiment_id
```

`src/adk_agent/run_traced.py` calls `setup_adk_tracing()` first thing in
`main()`, then runs the agent, then flushes:

```python
from opentelemetry import trace
provider = trace.get_tracer_provider()
provider.force_flush()
provider.shutdown()
```

Why each piece:

- `MLFLOW_USE_DEFAULT_TRACER_PROVIDER=false` **before** `import mlflow` tells
  MLflow not to claim the global OTel tracer provider on import — OTel
  forbids overriding an already-set provider, and we need *our* `provider`
  (below) to end up as the global one.
- A plain OTel `TracerProvider` + `OTLPSpanExporter` posts spans straight to
  MLflow's `/v1/traces` ingestion endpoint over HTTP, tagged to the right
  experiment via the `x-mlflow-experiment-id` header — no MLflow-specific
  ADK glue needed on the export side.
- `SimpleSpanProcessor` (not `BatchSpanProcessor`) exports each span
  synchronously as it ends. This CLI process is short-lived; a batch
  processor's background thread can get killed before it flushes, silently
  dropping spans. `force_flush()` + `shutdown()` after the run is the belt
  to `SimpleSpanProcessor`'s suspenders.
- `GoogleADKInstrumentor().instrument(tracer_provider=provider)` is the
  actual instrumentation — OpenInference monkey-patches ADK's internals to
  emit spans (with real `inputs`/`outputs`) onto our provider. This **must**
  run before any `google.adk` import/construction, which is why ADK imports
  stay deferred inside `_run()` and `setup_adk_tracing()` is called first in
  `main()`.
- There is still no `mlflow.google_adk.autolog()` one-liner — ADK tracing
  goes through this OTLP + OpenInference setup, not a one-line autolog call.

Same idea (turn on tracing, target an experiment), two very different
mechanisms, because the two frameworks instrument themselves differently
under the hood. One line for LangChain; an explicit OTel provider +
OpenInference instrumentor for ADK.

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
format`. With the OpenInference `GoogleADKInstrumentor`, the trace's root
span now carries the actual request/response (unlike the older
`set_destination`/native-OTLP paths — see "Other approaches" below), and the
nesting looks like this (observed live, `workflow-adk` experiment, ~21-22
spans total):

- root span **`invocation [workflow]`** (type **CHAIN** — Request/Response
  now **populated**: inputs are the ADK `RunConfig`/user message, outputs
  are the final model response)
  - **`agent_run [orchestrator]`** (AGENT — the `SequentialAgent` itself)
    - **`agent_run [plan]`** (AGENT, model `gemini-3.1-flash-lite`) — restates the question as a fetch plan; no tools.
      - **`call_llm`** (LLM) — that stage's model call.
    - **`agent_run [fetch_data]`** (AGENT, model `gemini-3.5-flash`) — the only sub-agent with tools. It loops: each iteration is its own **`call_llm`** (LLM) span, and the tool call for that iteration — **`execute_tool list-customers-by-country`** (type TOOL) — nests directly *under that `call_llm` span*, not under a `generate_content` wrapper. In one observed run this produced 6 `call_llm`/tool pairs.
    - **`agent_run [analyze]`** (AGENT, model `gemini-3.5-flash`) — reasons over the fetched data; no tools.
      - **`call_llm`** (LLM).
    - **`agent_run [format]`** (AGENT, model `gemini-3.1-flash-lite`) — turns the analysis into a short final answer; no tools.
      - **`call_llm`** (LLM).

Four agents hand off in sequence; only one of them (`fetch_data`) ever
touches the database tool. The trace nesting mirrors the workflow structure
directly — you can read the pipeline stages off the span tree. Compared to
the pre-OpenInference span names (`invoke_agent *`, `generate_content
<model>`), OpenInference's names are shorter (`agent_run [*]`, `call_llm`)
and the tool spans sit one level shallower (under `call_llm`, not under a
`generate_content` grandchild) — total span count for a run was observed at
22 vs. ~77 for the native-OTel path on the same question, because
OpenInference doesn't emit the extra `generate_content` wrapper span per
`call_llm`.

### The contrast in one sentence

LangChain here is **one agent deciding when to call a tool** (a flat tool
span under the agent); ADK here is **a fixed pipeline of sub-agents**, where
delegation itself is the structure and only one stage happens to call a
tool. Same underlying database, same kind of question, structurally
different traces because the two frameworks (and this workflow's design)
solve the problem differently.

### Other approaches (and why not)

Two other ways to get ADK spans into MLflow were tried before landing on
OpenInference, and both leave the trace's Request/Response columns **empty**:

- **`set_destination`** — still present as `trace_adk()` in
  `src/shared/mlflow_setup.py` (kept, unused by the runner, as a documented
  alternative): set `MLFLOW_USE_DEFAULT_TRACER_PROVIDER=false`, then call
  `mlflow.tracing.set_destination(MlflowExperimentLocation(exp.experiment_id))`.
  This routes ADK's own native OTel spans to the right MLflow experiment,
  but ADK's native root span (type `None`) carries no `inputs`/`outputs` —
  so Request/Response stay empty no matter which experiment they land in.
- **Native OTLP export** — same idea as `setup_adk_tracing()` above (an
  explicit `TracerProvider` + `OTLPSpanExporter` posting to `/v1/traces`)
  but *without* `GoogleADKInstrumentor().instrument(...)`. ADK's built-in
  OTel instrumentation still produces a root span with no I/O, so this also
  leaves Request/Response empty — it just changes the transport, not the
  span shape.

Both approaches were verified live in a throwaway spike:
`docs/reference/adk-tracing-spikes/otlp_spike.py` (modes `builtin` and
`openinference`) and `docs/reference/adk-tracing-spikes/otlp_inspect.py`, on
branch `reference/adk-set-destination`. Only the OpenInference
`GoogleADKInstrumentor` path — what `setup_adk_tracing()` uses — replaces
ADK's root span with one that actually carries the request and response, at
the cost of adopting an extra third-party instrumentation library instead
of ADK's own OTel output.

## Per-agent experiments, and why

`src/shared/config.py` defines two separate experiment names:

```python
EXPERIMENT_LANGCHAIN = "data-query-langchain"
EXPERIMENT_ADK = "workflow-adk"
```

Each runner sets its own experiment (`trace_langchain()` sets
`data-query-langchain`; `setup_adk_tracing()` sets `workflow-adk`) before
running.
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
