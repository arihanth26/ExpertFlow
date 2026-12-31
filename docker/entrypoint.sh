#!/bin/sh
# Refuse to start the HTTP server without an API key. Other commands (expertflow version, ef --help) run unchanged.
set -eu
if [ "${1:-}" = "expertflow" ] && [ "${2:-}" = "serve" ] && [ -z "${EXPERTFLOW_API_KEY:-}" ]; then
    echo "expertflow-entrypoint: set EXPERTFLOW_API_KEY before starting the server (for example: docker run -e EXPERTFLOW_API_KEY=...)" >&2
    exit 64
fi
exec "$@"
