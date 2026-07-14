#!/usr/bin/env bash
set -euo pipefail

# Self-bootstrapping MCP Toolbox runner.
# Downloads the `toolbox` binary (Linux amd64) into bin/ on first run, then
# starts the server against src/toolbox/tools.yaml on port 5000.
#
# Health check: no dedicated /health path. A GET to the root
#   http://127.0.0.1:5000/
# returns HTTP 200 once the server is ready. Tools are exposed over the MCP
# JSON-RPC endpoint at http://127.0.0.1:5000/mcp (POST tools/list, tools/call).
# The legacy /api endpoints are disabled unless started with --enable-api.

VERSION=1.6.0
BIN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/bin"
BIN_PATH="${BIN_DIR}/toolbox"
DOWNLOAD_URL="https://storage.googleapis.com/mcp-toolbox-for-databases/v${VERSION}/linux/amd64/toolbox"

mkdir -p "${BIN_DIR}"

if [ ! -x "${BIN_PATH}" ]; then
  echo "Downloading toolbox v${VERSION} to ${BIN_PATH}..." >&2
  # -f: fail (nonzero exit) on HTTP errors so a 404/5xx never writes an error
  # page to BIN_PATH and poisons the cache. Remove a partial file on failure.
  if ! curl -fsSL -o "${BIN_PATH}" "${DOWNLOAD_URL}"; then
    rm -f "${BIN_PATH}"
    echo "Failed to download toolbox binary from ${DOWNLOAD_URL}" >&2
    exit 1
  fi
  chmod +x "${BIN_PATH}"
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${BIN_PATH}" --config src/toolbox/tools.yaml --port 5000
