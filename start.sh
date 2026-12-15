#!/usr/bin/env bash
# Starts the full PosePilot stack (FastAPI backend + Vite/React frontend).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"
VENV_DIR="$ROOT_DIR/.venv"
VENV_PYTHON="$VENV_DIR/bin/python"
NO_OPEN="${POSEPILOT_NO_OPEN:-0}"

for arg in "$@"; do
  case "$arg" in
    --no-open)
      NO_OPEN=1
      ;;
    -h|--help)
      cat <<EOF
Usage: ./start.sh [--no-open]

Starts both the PosePilot FastAPI backend (port $BACKEND_PORT) and
the React/Vite frontend (port $FRONTEND_PORT).

Environment variables:
  BACKEND_PORT       Backend port (default: 8000)
  FRONTEND_PORT      Frontend port (default: 5173)
  POSEPILOT_NO_OPEN  Set to 1 to skip opening the browser automatically
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (use --help for usage)" >&2
      exit 1
      ;;
  esac
done

# MediaPipe's macOS Pose graph needs a Cocoa/OpenGL session. Starting this script from a
# managed shell (for example, an IDE task runner) can leave it without that session and cause
# "Could not create an NSOpenGLPixelFormat" during pose processing. On macOS, move the full
# launcher into Terminal unless it is already running in a normal terminal.
if [[ "$(uname -s)" == "Darwin" && "${POSEPILOT_IN_TERMINAL:-0}" != "1" ]]; then
  case "${TERM_PROGRAM:-}" in
    Apple_Terminal|iTerm.app|WarpTerminal)
      ;;
    *)
      if ! command -v open >/dev/null 2>&1; then
        echo "Error: macOS 'open' is unavailable; run ./start.sh from Terminal.app." >&2
        exit 1
      fi

      launcher_dir="$(mktemp -d "${TMPDIR:-/tmp}/posepilot.XXXXXX")"
      terminal_launcher="$launcher_dir/start.command"
      printf -v quoted_root '%q' "$ROOT_DIR"
      {
        printf '#!/bin/bash\n'
        printf 'launcher_dir="$(cd "$(dirname "$0")" && pwd)"\n'
        printf 'rm -f -- "$0"\n'
        printf 'rmdir "$launcher_dir" 2>/dev/null || true\n'
        printf 'cd %s || exit 1\n' "$quoted_root"
        printf 'POSEPILOT_IN_TERMINAL=1 exec ./start.sh'
        for arg in "$@"; do
          printf ' %q' "$arg"
        done
        printf '\n'
      } > "$terminal_launcher"
      chmod +x "$terminal_launcher"

      echo "Opening PosePilot in Terminal.app so MediaPipe can use the macOS graphics session..."
      if ! open -b com.apple.Terminal "$terminal_launcher"; then
        rm -f -- "$terminal_launcher"
        rmdir "$launcher_dir" 2>/dev/null || true
        echo "Error: Could not open Terminal.app. Run ./start.sh directly from Terminal.app." >&2
        exit 1
      fi
      exit 0
      ;;
  esac
fi

BACKEND_PID=""
FRONTEND_PID=""
CLEANED_UP=0

kill_tree() {
  local pid="$1"
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    pkill -TERM -P "$pid" 2>/dev/null || true
    kill -TERM "$pid" 2>/dev/null || true
  fi
}

cleanup() {
  if [ "$CLEANED_UP" -eq 1 ]; then
    return
  fi
  CLEANED_UP=1
  echo ""
  echo "Stopping PosePilot..."
  kill_tree "$FRONTEND_PID"
  kill_tree "$BACKEND_PID"
  wait 2>/dev/null || true
}

trap cleanup EXIT INT TERM

find_compatible_python() {
  local candidates=(
    "python3.12"
    "python3.11"
    "python3.10"
    "/opt/homebrew/opt/python@3.12/bin/python3.12"
    "/opt/homebrew/opt/python@3.11/bin/python3.11"
    "/opt/homebrew/opt/python@3.10/bin/python3.10"
    "/usr/local/opt/python@3.12/bin/python3.12"
    "/usr/local/opt/python@3.11/bin/python3.11"
    "/usr/local/opt/python@3.10/bin/python3.10"
    "python3"
  )
  local py
  for py in "${candidates[@]}"; do
    if command -v "$py" >/dev/null 2>&1 || [ -x "$py" ]; then
      if "$py" -c 'import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)' 2>/dev/null; then
        command -v "$py" 2>/dev/null || echo "$py"
        return 0
      fi
    fi
  done
  return 1
}

ensure_backend_env() {
  if [ -x "$VENV_PYTHON" ] && "$VENV_PYTHON" -c "import fastapi, uvicorn, mediapipe, torch, cv2" 2>/dev/null; then
    return 0
  fi

  echo "Setting up Python virtual environment in .venv ..."
  if [ ! -x "$VENV_PYTHON" ]; then
    local py
    if py="$(find_compatible_python)"; then
      "$py" -m venv "$VENV_DIR"
    elif command -v uv >/dev/null 2>&1; then
      uv venv --python 3.12 "$VENV_DIR"
    else
      echo "Error: Python 3.10-3.12 (or uv) is required because mediapipe==0.10.15 does not support Python 3.13+." >&2
      echo "Install Python 3.12 (e.g. 'brew install python@3.12') or uv, then re-run ./start.sh." >&2
      exit 1
    fi
  fi

  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV_PYTHON" -r "$ROOT_DIR/requirements.txt"
  else
    "$VENV_PYTHON" -m pip install --upgrade pip
    "$VENV_PYTHON" -m pip install -r "$ROOT_DIR/requirements.txt"
  fi
}

ensure_frontend_deps() {
  if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
    echo "Error: Node.js and npm are required to run the frontend." >&2
    exit 1
  fi
  if [ ! -d "$ROOT_DIR/frontend/node_modules" ]; then
    echo "Installing frontend dependencies ..."
    (cd "$ROOT_DIR/frontend" && npm install)
  fi
}

check_port_free() {
  local port="$1"
  local label="$2"
  if command -v lsof >/dev/null 2>&1; then
    local pid
    pid="$(lsof -tiTCP:"$port" -sTCP:LISTEN 2>/dev/null | head -n 1 || true)"
    if [ -n "$pid" ]; then
      echo "Error: Port $port ($label) is already in use by PID $pid." >&2
      echo "Stop that process (e.g. 'kill $pid') or override the port with BACKEND_PORT/FRONTEND_PORT." >&2
      exit 1
    fi
  fi
}

wait_for_url() {
  local url="$1"
  local pid="$2"
  local name="$3"
  local attempts=60
  local i=0
  while [ "$i" -lt "$attempts" ]; do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "Error: $name exited unexpectedly during startup." >&2
      return 1
    fi
    if curl --noproxy localhost,127.0.0.1 -fsS "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.5
    i=$((i + 1))
  done
  echo "Warning: $name did not respond at $url within 30s, continuing..." >&2
  return 0
}

ensure_backend_env
ensure_frontend_deps
check_port_free "$BACKEND_PORT" "backend"
check_port_free "$FRONTEND_PORT" "frontend"

echo "Starting PosePilot backend (FastAPI) on http://localhost:$BACKEND_PORT ..."
(
  cd "$ROOT_DIR/backend"
  exec "$VENV_PYTHON" -m uvicorn api.main:app --host 127.0.0.1 --port "$BACKEND_PORT"
) &
BACKEND_PID=$!

wait_for_url "http://127.0.0.1:${BACKEND_PORT}/api/health" "$BACKEND_PID" "Backend"

echo "Starting PosePilot frontend (Vite) on http://localhost:$FRONTEND_PORT ..."
(
  cd "$ROOT_DIR/frontend"
  export VITE_API_BASE="http://localhost:${BACKEND_PORT}/api"
  exec npm run dev -- --port "$FRONTEND_PORT" --strictPort
) &
FRONTEND_PID=$!

wait_for_url "http://localhost:${FRONTEND_PORT}" "$FRONTEND_PID" "Frontend"

echo ""
echo "=========================================="
echo "  PosePilot is running!"
echo "  Frontend : http://localhost:$FRONTEND_PORT"
echo "  Backend  : http://localhost:$BACKEND_PORT"
echo "  API Docs : http://localhost:$BACKEND_PORT/docs"
echo "  Press Ctrl+C to stop both servers."
echo "=========================================="
echo ""

if [ "$NO_OPEN" != "1" ] && command -v open >/dev/null 2>&1; then
  open "http://localhost:$FRONTEND_PORT" >/dev/null 2>&1 || true
fi

while kill -0 "$BACKEND_PID" 2>/dev/null && kill -0 "$FRONTEND_PID" 2>/dev/null; do
  sleep 1
done

echo "A PosePilot server process stopped unexpectedly." >&2
exit 1
