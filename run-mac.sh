#!/usr/bin/env bash
# Runs Rummage natively on a Mac so the model uses the Apple GPU (MPS). Docker on a Mac can't give containers the GPU.
# Needs Python 3.10+ and Node 18+. Stop the Docker version first (./run.sh down): both use the ./data folder.
set -euo pipefail
cd "$(dirname "$0")"

python3 -m venv backend/.venv
backend/.venv/bin/pip install -q -r backend/requirements.txt imageio-ffmpeg   # imageio-ffmpeg: no need to brew install ffmpeg
(cd frontend && npm install --silent)

export DATA_DIR="$PWD/data"
backend/.venv/bin/uvicorn main:app --app-dir backend --port 8000 &
BACKEND=$!
trap 'kill $BACKEND 2>/dev/null' EXIT
echo "Backend starting on :8000 (the first run downloads the model). UI: http://localhost:5180"
cd frontend && npm run dev -- --port 5180 --strictPort
