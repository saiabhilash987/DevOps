#!/usr/bin/env bash
set -euo pipefail

# Optional model download for clean CI/CD or Hugging Face Spaces containers
if [ ! -f "${MODEL_PATH:-/app/models/alzheimer_final_99.keras}" ] && [ -n "${MODEL_DOWNLOAD_URL:-}" ]; then
  echo "Downloading model artifact from ${MODEL_DOWNLOAD_URL}..."
  mkdir -p "$(dirname "${MODEL_PATH:-/app/models/alzheimer_final_99.keras}")"
  curl -fsSL "${MODEL_DOWNLOAD_URL}" -o "${MODEL_PATH:-/app/models/alzheimer_final_99.keras}"
  if [ -n "${MODEL_SHA256:-}" ]; then
    echo "${MODEL_SHA256}  ${MODEL_PATH:-/app/models/alzheimer_final_99.keras}" | sha256sum -c -
  fi
fi

MODE="${SERVICE_MODE:-both}"
API_PORT="${API_PORT:-8000}"
if [ -n "${UI_PORT:-}" ]; then
  STREAMLIT_PORT="${UI_PORT}"
elif [ -n "${SPACE_ID:-}" ]; then
  STREAMLIT_PORT="7860"
else
  STREAMLIT_PORT="8501"
fi

if [ "${MODE}" = "api" ]; then
  exec uvicorn alzheimer_ml.api:app --host 0.0.0.0 --port "${API_PORT}"
elif [ "${MODE}" = "ui" ]; then
  exec streamlit run code/app.py --server.port "${STREAMLIT_PORT}" --server.address 0.0.0.0 --server.headless true
else
  uvicorn alzheimer_ml.api:app --host 0.0.0.0 --port "${API_PORT}" &
  API_PID=$!
  streamlit run code/app.py --server.port "${STREAMLIT_PORT}" --server.address 0.0.0.0 --server.headless true &
  UI_PID=$!

  trap 'kill -TERM "${API_PID}" "${UI_PID}" 2>/dev/null || true' SIGINT SIGTERM
  wait -n "${API_PID}" "${UI_PID}"
  EXIT_CODE=$?
  kill -TERM "${API_PID}" "${UI_PID}" 2>/dev/null || true
  exit "${EXIT_CODE}"
fi
