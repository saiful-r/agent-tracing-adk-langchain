import os
from src.shared import config


# This module has the LangChain tracing helper (used) and the ADK
# set_destination helper (NOT used — see the note on trace_adk below).


def trace_langchain() -> None:
    """Turn on MLflow tracing for the LangChain agent. Used by the LangChain
    runner and TUI. One line does it: mlflow.langchain.autolog()."""
    import mlflow
    mlflow.set_tracking_uri(config.TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_LANGCHAIN)
    mlflow.langchain.autolog()


def trace_adk() -> str:
    """DEPRECATED / UNUSED — kept on purpose as a documented alternative.

    This is the older `set_destination` way of routing ADK spans to MLflow. It
    works, but it leaves the trace's Request/Response columns EMPTY (ADK's native
    root span carries no inputs/outputs). The app does NOT call this — the ADK
    runner/TUI use `setup_adk_tracing()` in `src/shared/otel_setup.py`, which
    routes ADK spans via OpenInference/OTLP and DOES populate Request/Response.
    Kept here (and on the `reference/adk-set-destination` branch) so the two
    approaches can be compared; see docs/learning/component-a-tracing.md
    ("Other approaches"). Nothing imports this function.
    """
    # MUST be set before importing mlflow so MLflow claims the OTel provider.
    os.environ.setdefault("MLFLOW_USE_DEFAULT_TRACER_PROVIDER", "false")
    import mlflow
    from mlflow.entities import MlflowExperimentLocation
    mlflow.set_tracking_uri(config.TRACKING_URI)
    exp = mlflow.set_experiment(config.EXPERIMENT_ADK)
    mlflow.tracing.set_destination(MlflowExperimentLocation(exp.experiment_id))
    return exp.experiment_id
