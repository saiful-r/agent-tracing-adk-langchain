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
set -euo pipefail
exec uv run adk web src --port "${ADK_WEB_PORT:-8000}"
