import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

MODEL_REASONING = os.getenv("MODEL_REASONING", "gemini-3.5-flash")
MODEL_LITE = os.getenv("MODEL_LITE", "gemini-3.1-flash-lite")

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
EXPERIMENT_LANGCHAIN = "data-query-langchain"
EXPERIMENT_ADK = "workflow-adk"

TOOLBOX_URL = os.getenv("TOOLBOX_URL", "http://127.0.0.1:5000")
A2A_SERVER_URL = os.getenv("A2A_SERVER_URL", "http://127.0.0.1:9999")

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "northwind.sqlite"
