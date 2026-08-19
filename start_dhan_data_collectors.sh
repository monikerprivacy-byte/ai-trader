#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="$ROOT/.venv312/bin/python"
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"

OC_LOG="$LOG_DIR/dhan_option_chain_$(date +%Y%m%d).log"
QT_LOG="$LOG_DIR/dhan_quote_ticks_$(date +%Y%m%d).log"

if ! pgrep -fl "collect_dhan_option_chain.py" >/dev/null; then
  nohup "$PY" "$ROOT/scripts/collect_dhan_option_chain.py" \
    --underlying NIFTY --atm-range "${DHAN_OC_ATM_RANGE:-8}" \
    --interval "${DHAN_OC_INTERVAL:-4.0}" --loop --market-hours-only \
    >> "$OC_LOG" 2>&1 &
fi

if ! pgrep -fl "collect_dhan_quote_ticks.py" >/dev/null; then
  nohup "$PY" "$ROOT/scripts/collect_dhan_quote_ticks.py" \
    --symbols NIFTY --include-latest-options "${DHAN_QUOTE_OPTION_COUNT:-24}" \
    --interval "${DHAN_QUOTE_INTERVAL:-4.0}" --loop --market-hours-only \
    >> "$QT_LOG" 2>&1 &
fi

sleep 1
echo "Dhan option-chain collector:"
pgrep -fl "collect_dhan_option_chain.py" || true
echo "Log: $OC_LOG"
echo
echo "Dhan quote/tick collector:"
pgrep -fl "collect_dhan_quote_ticks.py" || true
echo "Log: $QT_LOG"
