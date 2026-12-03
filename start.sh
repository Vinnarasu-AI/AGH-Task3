#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
if [ ! -x "${PYTHON_BIN}" ]; then
  PYTHON_BIN="python3"
fi

echo "Starting Python FastAPI + WebSocket backend on http://127.0.0.1:8000 ..."
"${PYTHON_BIN}" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

cleanup() {
  echo "Stopping backend..."
  kill "${BACKEND_PID}" 2>/dev/null || true
}
trap cleanup EXIT

echo "Starting Vite React frontend on http://localhost:5173 ..."
cd "${ROOT_DIR}/frontend"
npm run dev
