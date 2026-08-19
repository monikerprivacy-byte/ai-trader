#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

export AI_TRADER_MODEL_MODE="${AI_TRADER_MODEL_MODE:-candidate_guarded}"
export CANDIDATE_MACRO_MODEL_PATH="${CANDIDATE_MACRO_MODEL_PATH:-models/saved/macro_optuna_shadow.pkl}"
export DATA_PROVIDER="${DATA_PROVIDER:-dhan}"

exec "$ROOT/.venv312/bin/python" "$ROOT/backend/app.py"
