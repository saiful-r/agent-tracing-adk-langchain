import os
from pathlib import Path
from google.adk.models.lite_llm import LiteLlm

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
# MCP Toolbox server (Northwind DB tools). The port here (5000) must match the
# port run_toolbox.sh serves on — override both together via TOOLBOX_URL +
# TOOLBOX_PORT if 5000 is taken. See the README "Ports" note.
TOOLBOX_URL = os.getenv("TOOLBOX_URL", "http://127.0.0.1:5000")

# RESERVED FOR COMPONENT C (A2A interop), which is NOT built yet. No code reads
# this today; it's the address the future LangChain-as-A2A-server will listen on
# and the ADK combined-mode client will call. Kept here so the config surface is
# stable when Component C lands. Safe to ignore for Components A and B.
A2A_SERVER_URL = os.getenv("A2A_SERVER_URL", "http://127.0.0.1:9999")

DB_PATH = ROOT / "data" / "northwind.sqlite"

# Note: the Gemini API key (GOOGLE_API_KEY) is read directly by the
# google-genai client from the environment; loading the .env above is what
# makes it available. GEMINI_API_KEY also works but is redundant with
# GOOGLE_API_KEY (google-genai prefers GOOGLE_API_KEY and warns if both set).

LITELLM_MASTER_KEY = os.getenv("LITELLM_MASTER_KEY")
LITELLM_BASE_URL = os.getenv("LITELLM_BASE_URL")

# --- LiteLLM Model Gateway ---
def gw(route: str) -> LiteLlm:
    return LiteLlm(
        model=f"litellm_proxy/{route}",
        api_base=LITELLM_BASE_URL,
        api_key=LITELLM_MASTER_KEY
    )

MODEL_LITE_GW = gw("gemini-3.1-flash-lite")
MODEL_REASONING_GW = gw("gemini-3.5-flash")
