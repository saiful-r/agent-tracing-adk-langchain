#!/usr/bin/env bash
# ADK's built-in developer web UI for the sequential workflow agent.
# `adk web` discovers agent packages under a directory (each with agent.py +
# __init__.py). Our agent lives at src/adk_agent, so we point it at src/ and
# pick the "adk_agent" app in the UI dropdown. (langchain_agent also appears
# but isn't an ADK agent — ignore it.)
#
# Opens a chat UI with a built-in Events/Trace panel that shows the
# plan -> fetch_data -> analyze -> format sub-agent hand-offs and tool calls.
# Needs Toolbox (:5000) running:  bash scripts/run_toolbox.sh &
#
# `adk web src` puts src/ on sys.path and imports adk_agent as a top-level
# package, but adk_agent/agent.py does `from src.shared import config`, which
# needs the REPO ROOT on the path too. So we add it via PYTHONPATH; otherwise
# ADK fails with "No module named 'src'" when it loads the agent.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
exec uv run adk web "${ROOT}/src" --port "${ADK_WEB_PORT:-8000}"
