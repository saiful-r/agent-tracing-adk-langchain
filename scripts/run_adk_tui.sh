#!/usr/bin/env bash
# Interactive terminal chat for the ADK sequential-workflow agent, WITH MLflow
# tracing (the piece `adk web` doesn't do — it uses its own trace panel).
# Traces land in the `workflow-adk` experiment via OpenInference/OTLP.
# Needs MLflow (:5001) and Toolbox (:5000) running:
#   bash scripts/run_mlflow.sh   &
#   bash scripts/run_toolbox.sh  &
set -euo pipefail
exec uv run python -m src.adk_agent.tui
