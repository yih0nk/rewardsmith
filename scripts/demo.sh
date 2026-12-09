#!/usr/bin/env bash
# The no-GPU demo in one command: installs what is missing, builds the board, opens it.
# Needs Python 3.10+ and Node 18+. Extra arguments go to `python -m rewardsmith.demo` (--port, --no-browser).
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -x .venv/bin/python ]; then
  if command -v uv >/dev/null; then uv venv --python 3.11 .venv; else python3 -m venv .venv; fi
fi
if ! .venv/bin/python -c "import rewardsmith, fastapi, uvicorn, anthropic" 2>/dev/null; then
  if command -v uv >/dev/null; then uv pip install --python .venv/bin/python -e .; else .venv/bin/pip install -e .; fi
fi
if [ ! -f web/dist/index.html ] || [ -n "$(find web/src web/index.html -newer web/dist/index.html -print -quit)" ]; then
  (cd web && npm ci && npm run build)
fi
exec .venv/bin/python -m rewardsmith.demo "$@"
