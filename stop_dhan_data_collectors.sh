#!/usr/bin/env bash
set -euo pipefail

pkill -f "collect_dhan_option_chain.py" || true
pkill -f "collect_dhan_quote_ticks.py" || true
echo "Stopped Dhan data collectors."
