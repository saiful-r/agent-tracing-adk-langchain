# ADK → MLflow tracing: approach spikes (reference snapshot)

Preserved on branch `reference/adk-set-destination`. These are the throwaway
scripts used (2026-07-15) to compare three ways of getting Google ADK spans
into MLflow, after we found that ADK traces showed **empty Request/Response**
columns in the MLflow UI while LangChain traces did not.

MLflow derives the trace-level **Request/Response** columns from the **root
span's inputs/outputs**. The three approaches differ in what root span they
produce:

| Approach | Setup | Root span | Request/Response |
|---|---|---|---|
| **A. `set_destination`** (what `src/shared/mlflow_setup.py::trace_adk` does on this branch) | `MLFLOW_USE_DEFAULT_TRACER_PROVIDER=false` + `mlflow.tracing.set_destination(...)` | `invocation` (type None) | **empty** |
| **B. native OTLP** (`otlp_spike.py builtin`) | ADK's own OTel spans → `OTLPSpanExporter` → `/v1/traces` | `invocation` (type None) | **empty** |
| **C. OpenInference** (`otlp_spike.py openinference`) | `GoogleADKInstrumentor().instrument()` → OTLP → `/v1/traces` | `invocation [<app>]` (type CHAIN, has inputs/outputs) | **populated** ✅ |

Key finding: **transport (A vs B) doesn't matter** — both use ADK's native
instrumentation, whose root span carries no I/O. Only **OpenInference (C)**
re-instruments ADK with semantic conventions that set `input.value` /
`output.value` on a real root span, which MLflow maps to Request/Response —
achieving parity with LangChain's `autolog()`. C is also cleaner (~21 spans
vs ~77): tools nest under `call_llm`, no redundant `generate_content` wrapper.

The main working branch migrates ADK tracing to approach **C**. Approaches
A and B are preserved here (runnable) plus described in
`docs/learning/component-a-tracing.md`.

## Running (from repo root, MLflow on :5001 + Toolbox on :5000 up)

```bash
# Path B — native ADK spans over OTLP
uv run --with opentelemetry-exporter-otlp-proto-http --with opentelemetry-sdk \
    python docs/reference/adk-tracing-spikes/otlp_spike.py builtin

# Path C — OpenInference instrumentor over OTLP
uv run --with opentelemetry-exporter-otlp-proto-http --with opentelemetry-sdk \
    --with openinference-instrumentation-google-adk \
    python docs/reference/adk-tracing-spikes/otlp_spike.py openinference

# Inspect Request/Response + span shape of the latest trace
uv run python docs/reference/adk-tracing-spikes/otlp_inspect.py adk-otlp-spike-openinference
```
