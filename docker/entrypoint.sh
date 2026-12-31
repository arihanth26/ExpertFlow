#!/bin/sh
# Container entrypoint for `expertflow serve`:
#  - refuses to start the HTTP server without EXPERTFLOW_API_KEY (the server reads the key from that variable);
#  - appends `--model "$EXPERTFLOW_MODEL"` when the command names no model, so the default CMD works with -e EXPERTFLOW_MODEL=...
# Any other command (expertflow version, ef --help, python ...) runs unchanged.
set -eu
if [ "${1:-}" = "expertflow" ] && [ "${2:-}" = "serve" ]; then
    if [ -z "${EXPERTFLOW_API_KEY:-}" ]; then
        echo "expertflow-entrypoint: set EXPERTFLOW_API_KEY before starting the server (docker run -e EXPERTFLOW_API_KEY=...)" >&2
        exit 64
    fi
    has_model=0
    for a in "$@"; do
        case "$a" in --model|--model=*|--fake) has_model=1 ;; esac
    done
    if [ "$has_model" = 0 ]; then
        if [ -z "${EXPERTFLOW_MODEL:-}" ]; then
            echo "expertflow-entrypoint: pass --model <id or path> or set EXPERTFLOW_MODEL" >&2
            exit 64
        fi
        set -- "$@" --model "$EXPERTFLOW_MODEL"
    fi
fi
exec "$@"
