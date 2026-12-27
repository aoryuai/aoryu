#!/bin/sh
# `aoryu` inside the container: the Terminal, with the address and the API key of the server this container runs, so that
# `docker exec <name> aoryu monitor --once`, `aoryu status` and `aoryu connect opencode` work without typing either.
# A key or address you set yourself (AORYU_API_KEY, AORYU_URL, --url) always wins.
KEY_FILE="${AORYU_KEY_FILE:-/data/state/api-key}"
if [ -z "${AORYU_API_KEY:-}" ] && [ -r "$KEY_FILE" ]; then
  AORYU_API_KEY=$(cat "$KEY_FILE"); export AORYU_API_KEY
fi
AORYU_URL="${AORYU_URL:-http://127.0.0.1:${PORT:-8080}}"; export AORYU_URL
exec /opt/aoryu/terminal/bin/aoryu "$@"
