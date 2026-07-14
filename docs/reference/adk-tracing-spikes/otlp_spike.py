"""Throwaway spike: ADK -> MLflow tracing over OTLP.

Usage:
  uv run --with opentelemetry-exporter-otlp-proto-http --with opentelemetry-sdk \
      python otlp_spike.py builtin "Which country has the most customers?"

  uv run --with opentelemetry-exporter-otlp-proto-http --with opentelemetry-sdk \
      --with openinference-instrumentation-google-adk \
      python otlp_spike.py openinference "Which country has the most customers?"

MODE = builtin        -> ADK's native OTel spans, exported via OTLP (the doc version, Path B)
MODE = openinference  -> OpenInference GoogleADKInstrumentor spans, via OTLP (Path C)

Writes to experiment  adk-otlp-spike-<MODE>  (NOT the committed workflow-adk).
"""
import os
import sys

# MUST be set before importing mlflow so MLflow does NOT claim the global OTel
# tracer provider on import -- OTel forbids overriding an already-set provider,
# and we need OUR provider (below) to be the global one.
os.environ.setdefault("MLFLOW_USE_DEFAULT_TRACER_PROVIDER", "false")

MODE = sys.argv[1] if len(sys.argv) > 1 else "builtin"
QUESTION = " ".join(sys.argv[2:]) or "Which country has the most customers?"

import mlflow
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from src.shared import config

EXP_NAME = f"adk-otlp-spike-{MODE}"
mlflow.set_tracking_uri(config.TRACKING_URI)
exp = mlflow.set_experiment(EXP_NAME)

# OTLP HTTP exporter -> MLflow's trace-ingestion endpoint, tagged with the
# target experiment id via the documented header.
exporter = OTLPSpanExporter(
    endpoint=f"{config.TRACKING_URI.rstrip('/')}/v1/traces",
    headers={"x-mlflow-experiment-id": exp.experiment_id},
)
provider = TracerProvider()
# SimpleSpanProcessor exports synchronously -> a short-lived CLI won't drop
# spans the way an unflushed BatchSpanProcessor can.
provider.add_span_processor(SimpleSpanProcessor(exporter))
trace.set_tracer_provider(provider)

if MODE == "openinference":
    from openinference.instrumentation.google_adk import GoogleADKInstrumentor
    GoogleADKInstrumentor().instrument(tracer_provider=provider)

# --- ADK imported ONLY AFTER the global tracer provider is live ---
import asyncio
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from src.adk_agent.agent import root_agent


async def go() -> str:
    svc = InMemorySessionService()
    runner = Runner(agent=root_agent, app_name="spike", session_service=svc)
    sess = await svc.create_session(app_name="spike", user_id="u")
    answer = ""
    # SequentialAgent emits one final-response per sub-agent: keep the LAST.
    async for ev in runner.run_async(
        user_id="u", session_id=sess.id,
        new_message=types.Content(role="user", parts=[types.Part.from_text(text=QUESTION)]),
    ):
        if ev.is_final_response() and ev.content and ev.content.parts:
            answer = (ev.content.parts[0].text or "").strip()
    return answer


ans = asyncio.run(go())
print("=" * 60)
print("MODE:", MODE)
print("EXPERIMENT:", EXP_NAME, "id:", exp.experiment_id)
print("ANSWER:", ans)
print("=" * 60)

# Make sure every span is flushed to MLflow before the process exits.
provider.force_flush()
provider.shutdown()
