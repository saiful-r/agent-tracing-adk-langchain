from src.shared import config


def test_config_values():
    assert config.TRACKING_URI == "http://127.0.0.1:5001"
    assert config.EXPERIMENT_LANGCHAIN == "data-query-langchain"
    assert config.EXPERIMENT_ADK == "workflow-adk"
    assert "flash" in config.MODEL_REASONING
    assert "lite" in config.MODEL_LITE
    assert config.DB_PATH.name == "northwind.sqlite"


def test_mlflow_helpers_importable():
    from src.shared import mlflow_setup
    assert callable(mlflow_setup.trace_langchain)
    assert callable(mlflow_setup.trace_adk)
