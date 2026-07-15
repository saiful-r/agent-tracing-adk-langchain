import os
# Set BEFORE `import mlflow`: tells MLflow NOT to claim the global OpenTelemetry
# tracer provider on import, so our own provider (built in setup_adk_tracing)
# can become the global one. OTel forbids overriding an already-set provider,
# so if MLflow grabbed it first, GoogleADKInstrumentor would have nowhere to
# attach. Must be a string env var, and must precede the mlflow import below.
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
