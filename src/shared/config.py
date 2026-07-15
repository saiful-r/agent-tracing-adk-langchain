import os
from pathlib import Path

from dotenv import load_dotenv

# Repo root = two levels up from src/shared/. Load the single project-root .env
# by explicit path so it works no matter the current working directory (e.g.
# when `adk web` launches the ADK agent, or pytest runs from a subdir).
# override=False keeps any variables already set in the real environment.
ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env", override=False)

# --- Gemini models (env-overridable) ---
MODEL_REASONING = os.getenv("MODEL_REASONING", "gemini-3.5-flash")
MODEL_LITE = os.getenv("MODEL_LITE", "gemini-3.1-flash-lite")

# --- MLflow tracking ---
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
EXPERIMENT_LANGCHAIN = "data-query-langchain"
EXPERIMENT_ADK = "workflow-adk"

# --- Service URLs ---
TOOLBOX_URL = os.getenv("TOOLBOX_URL", "http://127.0.0.1:5000")
A2A_SERVER_URL = os.getenv("A2A_SERVER_URL", "http://127.0.0.1:9999")

DB_PATH = ROOT / "data" / "northwind.sqlite"

# Note: the Gemini API key (GOOGLE_API_KEY) is read directly by the
# google-genai client from the environment; loading the .env above is what
# makes it available. GEMINI_API_KEY also works but is redundant with
# GOOGLE_API_KEY (google-genai prefers GOOGLE_API_KEY and warns if both set).
