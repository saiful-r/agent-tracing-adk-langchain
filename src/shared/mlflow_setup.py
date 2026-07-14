import os
from src.shared import config


def trace_langchain() -> None:
    import mlflow
    mlflow.set_tracking_uri(config.TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_LANGCHAIN)
    mlflow.langchain.autolog()


def trace_adk() -> str:
    # MUST be set before importing mlflow so MLflow claims the OTel provider.
    os.environ.setdefault("MLFLOW_USE_DEFAULT_TRACER_PROVIDER", "false")
    import mlflow
    from mlflow.entities import MlflowExperimentLocation
    mlflow.set_tracking_uri(config.TRACKING_URI)
    exp = mlflow.set_experiment(config.EXPERIMENT_ADK)
    mlflow.tracing.set_destination(MlflowExperimentLocation(exp.experiment_id))
    return exp.experiment_id
