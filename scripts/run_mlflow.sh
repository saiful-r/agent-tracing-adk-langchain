#!/usr/bin/env bash
set -euo pipefail
exec uv run mlflow server --host 127.0.0.1 --port 5001
