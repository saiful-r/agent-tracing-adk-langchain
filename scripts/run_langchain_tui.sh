#!/usr/bin/env bash
# Interactive terminal chat for the LangChain data-query agent.
# Needs MLflow (:5001) and Toolbox (:5000) running:
#   bash scripts/run_mlflow.sh   &
#   bash scripts/run_toolbox.sh  &
set -euo pipefail
exec uv run python -m src.langchain_agent.tui
