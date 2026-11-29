#!/usr/bin/env bash
# Usage: ./run.sh up --build -d      (any `docker compose` command works: down, logs, ps, ...)
# Picks the CPU or NVIDIA-GPU backend from USE_GPU in .env.
set -euo pipefail
cd "$(dirname "$0")"
[ -f .env ] || cp .env.example .env   # first run: start from the defaults
USE_GPU="$(grep -E '^USE_GPU=' .env | tail -1 | cut -d= -f2 | tr -d '[:space:]' | tr '[:upper:]' '[:lower:]')"
case "$USE_GPU" in
  true|1|yes) export COMPOSE_PROFILES=gpu ;;
  false|0|no|"") export COMPOSE_PROFILES=cpu ;;
  *) echo "USE_GPU in .env must be true or false (got '$USE_GPU')" >&2; exit 1 ;;
esac
echo "Backend: ${COMPOSE_PROFILES}" >&2
exec docker compose "$@"
