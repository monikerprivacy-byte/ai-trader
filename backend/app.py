"""
Paper Trading Dashboard
───────────────────────
A simple Flask web app that shows live paper trading status.

Features:
  - Current market regime and price
  - Trade suggestions with ML scores
  - Trade log with P&L
  - System status (models loaded, DB connected, etc.)

Run: python backend/app.py
Open: http://localhost:5050
"""

import os
import sys
import json
import threading
import time
import traceback
from datetime import datetime, date, timedelta
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv
load_dotenv()

import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template_string, jsonify, request
from flask_cors import CORS
from sqlalchemy import text

from database.db import read_sql, get_engine, execute_sql
from features.indicators import compute_all_macro_indicators
from strategy.signal_generator import generate_signals
from strategy.regime_detector import RegimeDetector, get_strategies_for_regime, MarketRegime
from models.predict import Predictor
from models.strategy_models import StrategyPredictor
from backtest.option_resolver import get_nearest_expiry, get_days_to_expiry
from config.settings import (
    WEIGHT_ML_PROBABILITY, WEIGHT_OPTIONS_FLOW, WEIGHT_TECHNICAL_STRENGTH,
    SCORE_THRESHOLD, MODEL_DIR, INITIAL_CAPITAL,
)
from utils.logger import get_logger

logger = get_logger("dashboard")

app = Flask(__name__)
CORS(app)  # Allow Next.js dev server on :3000

# ── Global State ──────────────────────────────────────────────────────────────
scanner_enabled = True      # Start/stop toggle for the background scanner
auto_trade_enabled = True   # Auto-enter paper trades when signals fire (vs manual)
allow_late_entries = os.getenv("ALLOW_LATE_ENTRIES", "true").lower() in {"1", "true", "yes", "on"}
_sse_client_count = 0       # Number of active SSE connections (frontend clients)

# Thread safety locks for mutable shared state
state_lock = threading.Lock()
positions_lock = threading.Lock()


def _data_provider() -> str:
    return os.getenv("DATA_PROVIDER", "dhan").strip().lower()


def _use_truedata() -> bool:
    return _data_provider() in {"truedata", "auto"}


def _use_dhan() -> bool:
    return _data_provider() in {"dhan", "auto"} or os.getenv("TRADE_MODE", "paper").lower() == "dhan"


CANDIDATE_MODEL_PATH = Path(os.getenv("CANDIDATE_MACRO_MODEL_PATH", "models/saved/macro_optuna_shadow.pkl"))
MODEL_MODE = os.getenv("AI_TRADER_MODEL_MODE", "production").strip().lower()
CANDIDATE_GUARDED_MODE = MODEL_MODE in {"candidate_guarded", "guarded_candidate", "candidate-high", "candidate_high"}


state = {
    "status": "initializing",
    "last_scan": None,
    "last_price": 0,
    "last_price_source": "",
    "last_price_ts": "",
    "regime": "UNKNOWN",
    "block_reason": "",
    "block_detail": "",
    "models_loaded": False,
    "model_mode": MODEL_MODE,
    "macro_model_path": "",
    "strategy_models_loaded": [],
    "db_connected": False,
    "trade_suggestions": [],
    "scan_count": 0,
    "signals_checked": 0,
    "trades_today": 0,
    "scanner_enabled": True,
    "auto_trade_enabled": True,
    "allow_late_entries": allow_late_entries,
}

# Cooldown tracker: key=(symbol, direction, strategy) → last suggestion datetime
_suggestion_cooldown: dict = {}
SUGGESTION_COOLDOWN_SECS = 300  # 5 minutes

# Paper positions: keyed by mode ("test" / "live")
paper_positions_by_mode: dict = {"test": [], "live": []}
paper_positions: list = paper_positions_by_mode["test"]  # default alias for tick monitor

# Closed live trade history — persisted to disk so it survives Flask restarts
_closed_trades_by_mode: dict = {"test": [], "live": []}
_PAPER_TRADES_DIR = Path("paper_trades")


def _project_python_bin(project_root: Path | None = None) -> str:
    """Return the Python executable for project subprocesses."""
    project_root = project_root or Path(__file__).resolve().parent.parent
    candidates = [
        Path(sys.executable),
        project_root / ".venv312" / "bin" / "python",
        project_root / ".venv" / "bin" / "python",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return sys.executable


def _paper_trades_file(mode: str) -> Path:
    return _PAPER_TRADES_DIR / f"trades_{mode}.jsonl"


def _load_paper_trade_history():
    """Load closed paper trade history from JSONL files on startup."""
    global _closed_trades_by_mode
    _PAPER_TRADES_DIR.mkdir(exist_ok=True)
    for mode in ("test", "live"):
        fpath = _paper_trades_file(mode)
        if fpath.exists():
            try:
                trades = []
                for line in fpath.read_text().splitlines():
                    line = line.strip()
                    if line:
                        trades.append(json.loads(line))
                _closed_trades_by_mode[mode] = trades
                logger.info(f"Loaded {len(trades)} closed {mode} paper trades from history")
            except Exception as e:
                logger.warning(f"Failed to load paper trade history ({mode}): {e}")


def _record_system_error(component: str, message: str, severity: str = "warning", context: dict | None = None):
    context = context or {}
    log_msg = f"{component}: {message}"
    if severity == "error":
        logger.error(log_msg)
    else:
        logger.warning(log_msg)
    try:
        execute_sql(
            """
            INSERT INTO system_errors (component, severity, message, context)
            VALUES (:component, :severity, :message, CAST(:context AS jsonb))
            """,
            {
                "component": component,
                "severity": severity,
                "message": str(message)[:1000],
                "context": json.dumps(context, default=str),
            },
        )
    except Exception:
        logger.debug(f"system error persist failed: {traceback.format_exc(limit=2)}")


def _finalize_closed_position_learning(pos: dict):
    """Update ACCEPT/AUTO/EXIT and nearby WATCH rows once outcome is known."""
    try:
        pnl = _safe_float(pos.get("realised_pnl"), 0) or 0
        outcome_label = "WIN" if pnl > 0 else "LOSS"
        trade_id = pos.get("id")
        symbol = pos.get("symbol")
        direction = pos.get("direction")
        mode = pos.get("mode", "test")
        exit_reason = pos.get("exit_reason", "")
        entry_ts = None
        try:
            if pos.get("entry_time_dt"):
                entry_ts = datetime.fromisoformat(pos.get("entry_time_dt"))
            elif pos.get("entry_time"):
                parsed_time = datetime.strptime(pos.get("entry_time"), "%H:%M:%S").time()
                entry_ts = datetime.combine(date.today(), parsed_time)
        except Exception:
            entry_ts = None

        execute_sql(
            """
            UPDATE trade_decision_log
            SET outcome_label = :outcome_label,
                realised_pnl = :realised_pnl,
                metadata = COALESCE(metadata, '{}'::jsonb) || CAST(:metadata AS jsonb)
            WHERE trade_id = :trade_id
              AND manual_action IN ('ACCEPT', 'AUTO_TEST', 'EXIT')
            """,
            {
                "trade_id": trade_id,
                "outcome_label": outcome_label,
                "realised_pnl": pnl,
                "metadata": json.dumps({"exit_reason": exit_reason}, default=str),
            },
        )

        if symbol and direction and entry_ts:
            execute_sql(
                """
                UPDATE trade_decision_log
                SET outcome_label = :outcome_label,
                    realised_pnl = :realised_pnl,
                    reason_tag = COALESCE(NULLIF(reason_tag, ''), 'watch_counterfactual'),
                    metadata = COALESCE(metadata, '{}'::jsonb) || CAST(:metadata AS jsonb)
                WHERE manual_action = 'WATCH'
                  AND outcome_label IS NULL
                  AND symbol = :symbol
                  AND direction = :direction
                  AND mode = :mode
                  AND timestamp BETWEEN :entry_ts - INTERVAL '5 minutes' AND :entry_ts + INTERVAL '5 minutes'
                """,
                {
                    "symbol": symbol,
                    "direction": direction,
                    "mode": mode,
                    "entry_ts": entry_ts,
                    "outcome_label": outcome_label,
                    "realised_pnl": pnl,
                    "metadata": json.dumps({"matched_trade_id": trade_id, "exit_reason": exit_reason}, default=str),
                },
            )
    except Exception as exc:
        _record_system_error(
            "learning.finalize_closed_position",
            str(exc),
            severity="error",
            context={"trade_id": pos.get("id"), "symbol": pos.get("symbol")},
        )


def _persist_closed_trade(pos: dict):
    """Append a closed trade (with journey) to the JSONL file for its mode."""
    mode = pos.get("mode", "test")
    _finalize_closed_position_learning(pos)
    _closed_trades_by_mode.setdefault(mode, []).append(pos)
    fpath = _paper_trades_file(mode)
    try:
        with open(fpath, "a") as f:
            f.write(json.dumps(pos, default=str) + "\n")
    except Exception as e:
        logger.warning(f"Failed to persist trade {pos.get('id')}: {e}")

    # ── Consecutive SL tracking (ported from backtest 2026-04-15) ────────
    # Count consecutive SL_HIT exits. After 2 in a row, pause new entries
    # for 30 minutes. Any non-SL exit (trailing, target, RL, timeout, manual)
    # resets the counter.
    global _consecutive_sl_hits, _sl_pause_until
    reason = pos.get("exit_reason", "")
    if reason == "SL_HIT":
        _consecutive_sl_hits += 1
        if _consecutive_sl_hits >= 2:
            _sl_pause_until = datetime.now() + timedelta(minutes=30)
            logger.warning(
                f"SL COOLDOWN ACTIVATED: {_consecutive_sl_hits} consecutive SL hits — "
                f"pausing entries until {_sl_pause_until.strftime('%H:%M')}"
            )
    else:
        if _consecutive_sl_hits > 0:
            logger.debug(f"SL streak broken ({reason}): counter reset")
        _consecutive_sl_hits = 0


def _get_mode_positions(mode: str = None) -> list:
    """Return positions list for given mode (from request arg or explicit)."""
    if mode is None:
        mode = request.args.get("mode", "test") if request else "test"
    if mode not in paper_positions_by_mode:
        mode = "test"
    return paper_positions_by_mode[mode]


BREAKEVEN_AFTER_MIN   = 15    # minutes in any profit → move SL to entry
BREAKEVEN_MIN_PROFIT  = 0.02  # must be at least +2% in profit to trigger BE
REGIME_CHECK_INTERVAL = 10    # seconds between regime checks per position (was 30)


def _auto_enter_position(trade: dict, trade_mode: str = "test"):
    """Auto-enter a paper position from a signal suggestion (no HTTP request needed)."""
    with positions_lock:
        positions = paper_positions_by_mode.get(trade_mode, paper_positions_by_mode["test"])

        # Skip if already have an open position for this symbol
        if any(p["symbol"] == trade["symbol"] and p["status"] == "OPEN" for p in positions):
            logger.debug(f"Auto-trade skipped: already have open position for {trade['symbol']}")
            return

        entry_premium = trade.get("entry_premium")
        if not entry_premium or entry_premium <= 0:
            logger.debug(f"Auto-trade skipped: no live premium available for {trade['symbol']}")
            return

        ep = round(float(entry_premium), 2)
        sl_pct = trade.get("sl_pct", INITIAL_SL_PCT)
        target_pct = trade.get("target_pct", TGT_PCT)
        final_score = trade.get("final_score", 0.5)
        initial_sl = round(ep * (1 - sl_pct), 2)
        lots = _lots_for_score(final_score)
        now_dt = datetime.now()
        position = {
            "id": int(now_dt.timestamp() * 1000),
            "entry_time": now_dt.strftime("%H:%M:%S"),
            "entry_time_dt": now_dt.isoformat(),
            "symbol": trade["symbol"],
            "direction": trade["direction"],
            "strategy": trade.get("strategy", ""),
            "entry_premium": ep,
            "sl": initial_sl,
            "initial_sl": initial_sl,
            "target": round(ep * (1 + target_pct), 2),
            "max_premium": ep,
            "trailing_active": False,
            "breakeven_locked": False,
            "first_profit_time": None,
            "last_regime_check": now_dt.isoformat(),
            "lot_size": LOT_SIZE * lots,
            "ml_prob": trade.get("ml_prob", 0.5),
            "final_score": final_score,
            "index_price": trade.get("index_price", 0),
            "expiry": trade.get("expiry", ""),
            "status": "OPEN",
            "current_premium": ep,
            "unrealised_pnl": 0.0,
            "exit_time": None,
            "exit_premium": None,
            "realised_pnl": None,
            "exit_reason": None,
            "mode": trade_mode,
            "snapshot_id": trade.get("snapshot_id"),
            "auto_entered": True,
            "journey": [],
        }
        positions.append(position)
        with state_lock:
            state["trades_today"] = state.get("trades_today", 0) + 1
        _log_trade_decision("AUTO_TEST", trade, mode=trade_mode, reason_tag="auto_enter", trade_id=position["id"])
    logger.info(
        f"AUTO-TRADE [{trade_mode.upper()}]: {trade['direction']} {trade['symbol']} "
        f"@ ₹{ep} | SL=₹{initial_sl} TGT=₹{position['target']} | {lots} lot(s) (score={final_score:.3f})"
    )
    _ensure_tick_monitor()
    _ensure_dhan_quote_poller()
    _ensure_collector()

LOT_SIZE = 65
MAX_LOTS = 3                 # Cap lot multiplier at 3 lots

def _lots_for_score(final_score: float) -> int:
    """Dynamic lot sizing based on signal strength."""
    if final_score >= 0.80:
        return 3
    elif final_score >= 0.70:
        return 2
    return 1

INITIAL_SL_PCT = 0.15       # Initial SL at 15% below entry
TRAIL_ACTIVATE_PCT = 0.10   # Start trailing once profit > 10%
TRAIL_FACTOR = 0.50         # Trail SL at 50% of max profit
TGT_PCT = 0.50              # Target at 50% above entry
COMMISSION = 40.0
LIVE_CACHE_FILE = "/tmp/td_live_prices.json"

# Background processes
_tick_monitor_thread = None
_dhan_quote_thread = None
_collector_process = None
_tick_monitor_rest_ts: dict = {}  # symbol -> last REST fallback timestamp
_dhan_quote_cache: dict = {}      # symbol -> enriched quote snapshot
_dhan_quote_ts: dict = {}         # symbol -> monotonic timestamp for quote throttling
_decision_filter = None
_decision_filter_mtime = 0.0
DECISION_FILTER_PATH = MODEL_DIR / "decision_filter.pkl"

predictor = Predictor()
strategy_predictor = StrategyPredictor()
regime_detector = RegimeDetector()


def _candidate_guard_allows(sig, regime: MarketRegime, directional_prob: float, final_score: float) -> tuple[bool, str]:
    """Strict production guard for the Optuna candidate model."""
    if not CANDIDATE_GUARDED_MODE:
        return True, ""
    if sig.direction != "CALL":
        return False, "candidate_guard blocks non-CALL signals"
    if sig.strategy != "vwap_momentum_breakout":
        return False, f"candidate_guard blocks {sig.strategy}"
    if regime not in (MarketRegime.TRENDING_BULL, MarketRegime.LOW_VOLATILITY):
        return False, f"candidate_guard blocks regime={regime.value}"
    if directional_prob < 0.58:
        return False, f"candidate_guard directional_prob={directional_prob:.3f} < 0.58"
    if final_score < 0.78:
        return False, f"candidate_guard final_score={final_score:.3f} < 0.78"
    return True, ""

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Trader - Paper Trading</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif; background: #0f1117; color: #e1e4e8; }
        .container { max-width: 1200px; margin: 0 auto; padding: 20px; }
        h1 { color: #58a6ff; margin-bottom: 5px; font-size: 24px; }
        .subtitle { color: #8b949e; margin-bottom: 20px; font-size: 14px; }
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; margin-bottom: 20px; }
        .card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; }
        .card h3 { color: #8b949e; font-size: 12px; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 8px; }
        .card .value { font-size: 28px; font-weight: 700; }
        .green { color: #3fb950; }
        .red { color: #f85149; }
        .yellow { color: #d29922; }
        .blue { color: #58a6ff; }
        .badge { display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 11px; font-weight: 600; }
        .badge-green { background: #0d1117; border: 1px solid #3fb950; color: #3fb950; }
        .badge-red { background: #0d1117; border: 1px solid #f85149; color: #f85149; }
        .badge-yellow { background: #0d1117; border: 1px solid #d29922; color: #d29922; }
        .badge-blue { background: #0d1117; border: 1px solid #58a6ff; color: #58a6ff; }
        table { width: 100%; border-collapse: collapse; margin-top: 10px; }
        th { text-align: left; padding: 8px 12px; border-bottom: 2px solid #30363d; color: #8b949e; font-size: 12px; text-transform: uppercase; }
        td { padding: 8px 12px; border-bottom: 1px solid #21262d; font-size: 13px; }
        tr:hover { background: #1c2128; }
        .status-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 6px; }
        .dot-green { background: #3fb950; }
        .dot-red { background: #f85149; }
        .dot-yellow { background: #d29922; }
        .header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; }
        .paper-badge { background: #d29922; color: #0d1117; padding: 4px 12px; border-radius: 4px; font-weight: 700; font-size: 12px; }
        .refresh-info { color: #484f58; font-size: 12px; }
        .pnl-positive { color: #3fb950; font-weight: 600; }
        .pnl-negative { color: #f85149; font-weight: 600; }
    </style>
    <script>
        function refreshData() {
            fetch('/api/state')
                .then(r => r.json())
                .then(data => {
                    document.getElementById('status').innerHTML = data.status === 'scanning' ?
                        '<span class="dot-green status-dot"></span>Live' :
                        '<span class="dot-yellow status-dot"></span>' + data.status;
                    document.getElementById('price').textContent = data.last_price ? '₹' + data.last_price.toLocaleString('en-IN', {maximumFractionDigits: 1}) : '--';
                    document.getElementById('regime').textContent = data.regime;
                    document.getElementById('regime').className = 'value ' +
                        (data.regime.includes('BULL') ? 'green' : data.regime.includes('BEAR') ? 'red' : 'yellow');
                    document.getElementById('scans').textContent = data.scan_count;
                    document.getElementById('signals').textContent = data.signals_checked;
                    document.getElementById('trades-today').textContent = data.trades_today;
                    document.getElementById('last-scan').textContent = data.last_scan || '--';
                    document.getElementById('models').innerHTML =
                        (data.models_loaded ? '<span class="badge badge-green">ML Loaded</span> ' : '<span class="badge badge-red">No ML</span> ') +
                        data.strategy_models_loaded.map(s => '<span class="badge badge-blue">' + s + '</span>').join(' ');

                    // Trade table
                    let html = '';
                    data.trade_suggestions.slice().reverse().forEach(t => {
                        const pnlClass = t.estimated_pnl >= 0 ? 'pnl-positive' : 'pnl-negative';
                        html += `<tr>
                            <td>${t.time || '--'}</td>
                            <td><strong>${t.symbol}</strong></td>
                            <td><span class="badge ${t.direction === 'CALL' ? 'badge-green' : 'badge-red'}">${t.direction}</span></td>
                            <td>${t.strategy}</td>
                            <td>₹${t.entry_premium || '--'}</td>
                            <td>${t.expiry || '--'} (${t.dte}d)</td>
                            <td>${(t.ml_prob * 100).toFixed(0)}%</td>
                            <td>${(t.strat_prob * 100).toFixed(0)}%</td>
                            <td>${(t.final_score * 100).toFixed(0)}%</td>
                            <td>${t.regime}</td>
                        </tr>`;
                    });
                    document.getElementById('trades-body').innerHTML = html || '<tr><td colspan="10" style="text-align:center;color:#484f58">No trade suggestions yet. Waiting for signals...</td></tr>';
                });
        }
        setInterval(refreshData, 3000);
        refreshData();
    </script>
</head>
<body>
    <div class="container">
        <div class="nav" style="margin-bottom:16px">
            <a href="/" style="color:#58a6ff;text-decoration:none;margin-right:16px;font-size:14px;font-weight:bold">Live Paper Trading</a>
            <a href="/replay" style="color:#58a6ff;text-decoration:none;font-size:14px">Replay Simulation →</a>
        </div>
        <div class="header">
            <div>
                <h1>AI Trader Dashboard</h1>
                <div class="subtitle">NIFTY Options Paper Trading System</div>
            </div>
            <div>
                <span class="paper-badge">PAPER MODE</span>
                <div class="refresh-info" style="margin-top:4px">Auto-refreshes every 3s</div>
            </div>
        </div>

        <div class="grid">
            <div class="card">
                <h3>System Status</h3>
                <div class="value" id="status"><span class="dot-yellow status-dot"></span>Starting...</div>
            </div>
            <div class="card">
                <h3>NIFTY Index Price</h3>
                <div class="value blue" id="price">--</div>
            </div>
            <div class="card">
                <h3>Market Regime</h3>
                <div class="value yellow" id="regime">UNKNOWN</div>
            </div>
            <div class="card">
                <h3>Trades Today</h3>
                <div class="value green" id="trades-today">0</div>
            </div>
        </div>

        <div class="grid">
            <div class="card">
                <h3>Scan Count</h3>
                <div class="value" id="scans">0</div>
            </div>
            <div class="card">
                <h3>Signals Checked</h3>
                <div class="value" id="signals">0</div>
            </div>
            <div class="card">
                <h3>Last Scan</h3>
                <div class="value" style="font-size:16px" id="last-scan">--</div>
            </div>
            <div class="card">
                <h3>Models</h3>
                <div id="models" style="margin-top:4px"></div>
            </div>
        </div>

        <div class="card" style="margin-top:16px">
            <h3>Trade Suggestions</h3>
            <table>
                <thead>
                    <tr>
                        <th>Time</th>
                        <th>Contract</th>
                        <th>Direction</th>
                        <th>Strategy</th>
                        <th>Premium</th>
                        <th>Expiry</th>
                        <th>ML Prob</th>
                        <th>Strat ML</th>
                        <th>Score</th>
                        <th>Regime</th>
                    </tr>
                </thead>
                <tbody id="trades-body">
                    <tr><td colspan="10" style="text-align:center;color:#484f58">No trade suggestions yet. Waiting for signals...</td></tr>
                </tbody>
            </table>
        </div>
    </div>
</body>
</html>
"""


def initialize():
    """Load models and verify DB connection."""
    global state
    try:
        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(__import__('sqlalchemy').text("SELECT 1"))
        state["db_connected"] = True
    except Exception as e:
        logger.error(f"DB connection failed: {e}")

    macro_model_path = str(CANDIDATE_MODEL_PATH) if CANDIDATE_GUARDED_MODE and CANDIDATE_MODEL_PATH.exists() else None
    predictor.load(macro_path=macro_model_path)
    state["models_loaded"] = predictor.is_loaded
    state["model_mode"] = "candidate_guarded" if CANDIDATE_GUARDED_MODE and macro_model_path else "production"
    state["macro_model_path"] = macro_model_path or "models/saved/macro_model.pkl"

    strategy_predictor.load()
    state["strategy_models_loaded"] = strategy_predictor.available_strategies

    state["status"] = "ready"
    _load_paper_trade_history()
    logger.info("Dashboard initialized.")

    # ── Startup backfill: fill today's missing candles from 9:15 to now ──────
    # Runs in a background thread so the server starts immediately.
    def _startup_backfill():
        try:
            if not _is_market_hours():
                return
            today = date.today()
            day_start = datetime(today.year, today.month, today.day, 9, 15, 0)
            end_dt = datetime.now()

            # Find the first candle we have today (could be None if totally missing)
            first = read_sql(
                "SELECT MIN(timestamp) as first_bar FROM minute_candles "
                "WHERE symbol = 'NIFTY-I' AND timestamp::date = :d",
                {"d": today.isoformat()}
            )
            first_bar = None
            if not first.empty and first.iloc[0]["first_bar"] is not None:
                first_bar = pd.to_datetime(first.iloc[0]["first_bar"], utc=True)
                first_bar_ist = first_bar.tz_convert("Asia/Kolkata").replace(tzinfo=None)
                # If we already have data from 9:15, skip
                if first_bar_ist.hour == 9 and first_bar_ist.minute <= 16:
                    logger.info("Startup backfill: candles already start from 9:15, skipping.")
                    return

            from database.db import upsert_candles as _upsert
            from backtest.option_resolver import get_nearest_expiry

            logger.info(f"Startup backfill: fetching NIFTY-I candles from 09:15 to {end_dt.strftime('%H:%M')}...")
            if _use_dhan():
                from scripts.dhan_download_history import fetch_intraday, preset_for_symbol
                bars = fetch_intraday(preset_for_symbol("NIFTY-I"), day_start, end_dt)
            elif _use_truedata():
                from data.truedata_adapter import TrueDataAdapter
                td_bf = TrueDataAdapter()
                if not td_bf.authenticate():
                    logger.warning("Startup backfill: TrueData auth failed, skipping.")
                    return
                bars = td_bf.fetch_historical_bars("NIFTY-I", day_start, end_dt, interval="1min")
            else:
                return
            if not bars.empty:
                for col in ["vwap", "oi"]:
                    if col not in bars.columns:
                        bars[col] = 0
                bars = bars[["timestamp", "symbol", "open", "high", "low", "close", "volume", "vwap", "oi"]]
                _upsert(bars)
                logger.info(f"Startup backfill: upserted {len(bars)} NIFTY-I candles.")

            # Also backfill ATM option candles for current strike range
            import time as _time
            nifty_close = 0
            if not bars.empty:
                nifty_close = float(bars.iloc[-1]["close"])
            if nifty_close > 0:
                atm = round(nifty_close / 50) * 50
                expiry = get_nearest_expiry(today)
                if expiry:
                    exp_code = expiry.strftime("%y%m%d")
                    for delta in range(-3, 4):
                        strike = atm + delta * 50
                        for opt in ["CE", "PE"]:
                            sym = f"NIFTY{exp_code}{strike}{opt}"
                            chk = read_sql(
                                "SELECT COUNT(*) as cnt FROM minute_candles WHERE symbol=:s AND timestamp::date=:d",
                                {"s": sym, "d": today.isoformat()}
                            )
                            cnt = int(chk.iloc[0]["cnt"]) if not chk.empty else 0
                            # Only fetch if less than 50% expected bars
                            expected = max(1, int((end_dt - day_start).total_seconds() / 60))
                            if cnt < expected * 0.5:
                                try:
                                    if _use_dhan():
                                        ob = fetch_intraday(preset_for_symbol(sym), day_start, end_dt)
                                    else:
                                        ob = td_bf.fetch_historical_bars(sym, day_start, end_dt, interval="1min")
                                    if not ob.empty:
                                        for col in ["vwap", "oi"]:
                                            if col not in ob.columns:
                                                ob[col] = 0
                                        ob = ob[["timestamp", "symbol", "open", "high", "low", "close", "volume", "vwap", "oi"]]
                                        _upsert(ob)
                                        logger.info(f"Startup backfill {sym}: {len(ob)} bars")
                                    _time.sleep(1.1)
                                except Exception as e:
                                    logger.warning(f"Startup backfill {sym}: {e}")
            # ── Tick backfill (NIFTY-I only — 5-day REST window) ──────────────
            # Mirrors the candle backfill: fills tick gaps from 09:15 onwards
            # so the live chart and micro features have continuous data.
            try:
                if _use_truedata():
                    _backfill_ticks_if_stale()
            except Exception as e:
                logger.warning(f"Startup tick backfill error: {e}")

            logger.info("Startup backfill complete.")
        except Exception as e:
            logger.warning(f"Startup backfill error: {e}")

    import threading as _th
    _th.Thread(target=_startup_backfill, daemon=True, name="startup-backfill").start()


def _is_market_hours() -> bool:
    """Return True if current IST time is within market hours 9:15–15:30 on a weekday."""
    now_ist = datetime.now()
    if now_ist.weekday() >= 5:
        return False
    t = now_ist.time()
    from datetime import time as dtime
    return dtime(9, 15) <= t <= dtime(15, 31)


def _dhan_ready_for_live_data() -> bool:
    """Return True when Dhan credentials are saved and the broker adapter is authenticated."""
    if not _use_dhan():
        return True
    try:
        creds = load_dhan_credentials(include_token=False)
        if not creds.get("has_client_id") or not creds.get("has_access_token"):
            return False
        return bool(order_manager.adapter.broker_name == "Dhan" and order_manager.adapter.is_connected)
    except Exception:
        return False


# How long the tick stream can be silent before we trigger a REST backfill
# (the WebSocket sends ~150-180 ticks/min during a normal session, so >120s
# gap means a real disconnect, not just illiquid quiet)
TICK_STALENESS_THRESHOLD_SECS = 120

# Throttle: never run the tick backfill more than once every N seconds
_last_tick_backfill_run = 0.0
_TICK_BACKFILL_MIN_INTERVAL = 60.0
_candle_backfill_busy = False
_tick_backfill_busy = False
_backfill_busy_lock = threading.Lock()

# Consecutive SL tracking (ported from backtest 2026-04-15). After 2
# consecutive SL hits, pause new entries for 30 minutes. Resets on any
# non-SL exit (trailing, target, RL, timeout).
_consecutive_sl_hits: int = 0
_sl_pause_until: datetime = datetime.min

# Per-(strategy, direction) entry cooldown to prevent ladder entries on the
# same exhausted move. Apr 28 fired 5 bearish_momentum PUTs within 65 min,
# 4 of 5 lost. Block subsequent entries of the same (strategy, direction)
# for STRATEGY_DIRECTION_COOLDOWN_SECS after one fires, regardless of strike.
STRATEGY_DIRECTION_COOLDOWN_SECS = 900  # 15 minutes
_last_entry_by_strat_dir: dict[tuple[str, str], datetime] = {}


def _detect_tick_gaps_today(min_gap_secs: int = TICK_STALENESS_THRESHOLD_SECS) -> list:
    """
    Find time windows in today's NIFTY-I tick stream where no ticks exist
    for >= min_gap_secs. Returns a list of (start_dt, end_dt) tuples in IST
    naive datetimes. Includes the trailing gap (last tick → now) if stale.

    Used by _backfill_ticks_if_stale() so it fixes BOTH leading/internal
    gaps (09:15 → first observed tick) AND any subsequent dropouts.
    """
    today = date.today()
    session_start = datetime(today.year, today.month, today.day, 9, 15, 0)
    now_ist = datetime.now()
    if now_ist < session_start:
        return []

    df = read_sql(
        "SELECT timestamp FROM tick_data WHERE symbol = 'NIFTY-I' "
        "AND timestamp::date = :d ORDER BY timestamp",
        {"d": today.isoformat()},
    )

    if df.empty:
        return [(session_start, now_ist)]

    # Normalize to naive IST (DB column is TIMESTAMPTZ; convert)
    ts_series = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    ticks = ts_series.tolist()

    gaps: list[tuple[datetime, datetime]] = []

    # Leading gap: 09:15 → first tick
    if (ticks[0] - session_start).total_seconds() >= min_gap_secs:
        gaps.append((session_start, ticks[0]))

    # Internal gaps: any consecutive pair >= min_gap_secs apart
    for i in range(1, len(ticks)):
        delta = (ticks[i] - ticks[i - 1]).total_seconds()
        if delta >= min_gap_secs:
            gaps.append((ticks[i - 1], ticks[i]))

    # Trailing gap: last tick → now
    if (now_ist - ticks[-1]).total_seconds() >= min_gap_secs:
        gaps.append((ticks[-1], now_ist))

    return gaps


def _backfill_ticks_if_stale():
    """
    During market hours, scan today's NIFTY-I tick coverage for gaps and
    fill each one via TrueData REST `getticks`. Idempotent: deletes the
    affected window first to dedupe with anything the websocket has
    streamed in parallel.

    Why mirror this from the candle backfill rather than relying on the
    websocket alone:
      • TrueData WebSocket drops several times per session (Connection
        timed out → 5-15 minute reconnect gap), and on 2026-04-08 produced
        long sparse intervals in the live tick chart.
      • REST `getticks` covers the last 5 days at full bid/ask/OI fidelity,
        so any gap inside the 5-day window can be silently patched.
      • EOD scripts also patch gaps, but waiting until 16:00 means the
        scoring loop and the live chart see incomplete data all day.

    Throttled to once per minute (the scanner runs every 30s) — gaps don't
    appear that fast.
    """
    global _last_tick_backfill_run, _tick_backfill_busy
    if not _is_market_hours():
        with _backfill_busy_lock:
            _tick_backfill_busy = False
        return
    if not _use_truedata():
        with _backfill_busy_lock:
            _tick_backfill_busy = False
        return
    from config.settings import TRUEDATA_PASSWORD, TRUEDATA_USER
    if not TRUEDATA_USER or not TRUEDATA_PASSWORD:
        with _backfill_busy_lock:
            _tick_backfill_busy = False
        return
    import time as _t
    now = _t.time()
    if now - _last_tick_backfill_run < _TICK_BACKFILL_MIN_INTERVAL:
        with _backfill_busy_lock:
            _tick_backfill_busy = False
        return

    try:
        gaps = _detect_tick_gaps_today()
        if not gaps:
            _last_tick_backfill_run = now
            return

        from data.truedata_adapter import TrueDataAdapter
        from sqlalchemy import text
        from database.db import engine as _engine

        td_bf = TrueDataAdapter()
        if not td_bf.authenticate():
            return

        # Pad each gap by 30s on both sides so the REST window overlaps
        # with whatever the websocket gave us — the DELETE+INSERT is
        # bounded so this is safe and idempotent.
        total_inserted = 0
        for from_dt, to_dt in gaps:
            from_dt_pad = from_dt - timedelta(seconds=30)
            to_dt_pad = to_dt + timedelta(seconds=30)
            logger.info(
                f"Tick backfill: filling gap "
                f"{from_dt.strftime('%H:%M:%S')} → {to_dt.strftime('%H:%M:%S')} "
                f"({(to_dt - from_dt).total_seconds():.0f}s)"
            )
            try:
                ticks = td_bf.fetch_historical_ticks("NIFTY-I", start=from_dt_pad, end=to_dt_pad)
            except Exception as e:
                logger.warning(f"Tick backfill REST failed for gap: {e}")
                continue
            if ticks.empty:
                continue

            ticks = ticks.copy()
            ticks["symbol"] = "NIFTY-I"
            required = ["timestamp", "symbol", "price", "volume", "oi",
                        "bid_price", "ask_price", "bid_qty", "ask_qty"]
            for col in required:
                if col not in ticks.columns:
                    ticks[col] = ticks.get("price", 0) if col in ("bid_price", "ask_price") else 0
            ticks = ticks[required]
            ticks["timestamp"] = pd.to_datetime(ticks["timestamp"])

            with _engine.begin() as conn:
                conn.execute(
                    text("DELETE FROM tick_data "
                         "WHERE symbol = 'NIFTY-I' "
                         "AND timestamp >= :from_ts AND timestamp <= :to_ts"),
                    {"from_ts": from_dt_pad, "to_ts": to_dt_pad},
                )
                ticks.to_sql("tick_data", conn, if_exists="append", index=False,
                             method=None, chunksize=2000)
            total_inserted += len(ticks)
            # Respect TrueData REST rate limit (1 req/sec)
            _t.sleep(1.1)

        _last_tick_backfill_run = now
        if total_inserted:
            logger.info(f"Tick backfill: inserted {total_inserted} NIFTY-I ticks across {len(gaps)} gap(s).")
    except Exception as e:
        logger.warning(f"Tick backfill failed: {e}")
    finally:
        with _backfill_busy_lock:
            _tick_backfill_busy = False


def _backfill_candles_if_stale():
    """
    During market hours:
    1. If NIFTY-I candles are >2 min old, fetch fresh bars from REST.
    2. If the current ATM option has no candles today, fetch its full-day bars.
       This handles the case where NIFTY moves significantly after market open
       and the new ATM strike was never subscribed by the tick collector.
    """
    global _candle_backfill_busy
    if not _is_market_hours():
        with _backfill_busy_lock:
            _candle_backfill_busy = False
        return
    if _use_dhan() and not _dhan_ready_for_live_data():
        with _backfill_busy_lock:
            _candle_backfill_busy = False
        return
    try:
        stale = read_sql(
            "SELECT MAX(timestamp) as latest FROM minute_candles WHERE symbol = 'NIFTY-I'"
        )
        if stale.empty or stale.iloc[0]["latest"] is None:
            with _backfill_busy_lock:
                _candle_backfill_busy = False
            return
        latest_ts = pd.to_datetime(stale.iloc[0]["latest"], utc=True)
        age_seconds = (pd.Timestamp.now(tz="UTC") - latest_ts).total_seconds()

        from database.db import upsert_candles
        from backtest.option_resolver import get_nearest_expiry

        need_provider = age_seconds >= 120
        # Also check if current ATM options are missing
        nifty_close = state.get("last_price", 0)
        atm_missing_syms = []
        if nifty_close > 0:
            atm = round(nifty_close / 50) * 50
            today = date.today()
            expiry = get_nearest_expiry(today)
            if expiry:
                exp_code = expiry.strftime("%y%m%d")
                for delta in range(-3, 4):
                    strike = atm + delta * 50
                    for opt in ["CE", "PE"]:
                        sym = f"NIFTY{exp_code}{strike}{opt}"
                        chk = read_sql(
                            "SELECT 1 FROM minute_candles WHERE symbol = :s AND timestamp::date = :d LIMIT 1",
                            {"s": sym, "d": today.isoformat()}
                        )
                        if chk.empty:
                            atm_missing_syms.append(sym)

        if not need_provider and not atm_missing_syms:
            return

        if _use_dhan():
            from scripts.dhan_download_history import fetch_intraday, preset_for_symbol
        elif _use_truedata():
            from data.truedata_adapter import TrueDataAdapter
            td = TrueDataAdapter()
            if not td.authenticate():
                return
        else:
            return

        today = date.today()
        day_start = datetime(today.year, today.month, today.day, 9, 15, 0)
        end_dt = datetime.now()

        # 1. Top-up NIFTY-I if stale
        if need_provider:
            start_dt = latest_ts.tz_convert("Asia/Kolkata").replace(tzinfo=None)
            if _use_dhan():
                bars = fetch_intraday(preset_for_symbol("NIFTY-I"), start_dt, end_dt)
            else:
                bars = td.fetch_historical_bars("NIFTY-I", start_dt, end_dt, interval="1min")
            if not bars.empty:
                for col in ["vwap", "oi"]:
                    if col not in bars.columns:
                        bars[col] = 0
                bars = bars[["timestamp", "symbol", "open", "high", "low", "close", "volume", "vwap", "oi"]]
                inserted = upsert_candles(bars)
                if inserted:
                    logger.info(f"Auto-backfill NIFTY-I: {inserted} new candles (was {age_seconds:.0f}s stale)")

        # 2. Fetch missing ATM option candles
        if atm_missing_syms:
            logger.info(f"Auto-backfill: fetching {len(atm_missing_syms)} missing ATM option symbols")
            import time as _time
            for sym in atm_missing_syms:
                try:
                    if _use_dhan():
                        bars = fetch_intraday(preset_for_symbol(sym), day_start, end_dt)
                    else:
                        bars = td.fetch_historical_bars(sym, day_start, end_dt, interval="1min")
                    if not bars.empty:
                        for col in ["vwap", "oi"]:
                            if col not in bars.columns:
                                bars[col] = 0
                        bars = bars[["timestamp", "symbol", "open", "high", "low", "close", "volume", "vwap", "oi"]]
                        upsert_candles(bars)
                        logger.info(f"Auto-backfill {sym}: {len(bars)} bars")
                    _time.sleep(1.1)  # respect rate limit
                except Exception as e:
                    logger.warning(f"Auto-backfill {sym} failed: {e}")

    except Exception as e:
        logger.warning(f"Backfill check failed: {e}")
    finally:
        with _backfill_busy_lock:
            _candle_backfill_busy = False


def scan_market():
    """Run one scan cycle — compute features, check signals, score trades."""
    global state

    with state_lock:
        # Only scan during market hours; clear suggestions outside market hours
        if not _is_market_hours():
            state["trade_suggestions"] = []
            state["status"] = "idle"
            state["block_reason"] = "market_closed"
            state["block_detail"] = "Market hours are 09:15-15:30 IST."
            return

        state["status"] = "scanning"
        state["block_reason"] = ""
        state["block_detail"] = ""

    try:
        if _use_dhan() and not _dhan_ready_for_live_data():
            with state_lock:
                state["status"] = "idle"
                state["trade_suggestions"] = []
                state["block_reason"] = "dhan_auth_failed"
                state["block_detail"] = "Dhan access token is invalid or expired. Paste a fresh token in Settings → Dhan API → SAVE & CONNECT."
            return

        # ── Expire stale suggestions (older than cooldown window) ─────────
        now_ts = datetime.now()
        def _suggestion_age_secs(t):
            try:
                ts = datetime.strptime(t.get("time", "00:00:00"), "%H:%M:%S")
                ts = ts.replace(year=now_ts.year, month=now_ts.month, day=now_ts.day)
                if ts > now_ts:
                    ts -= timedelta(days=1)
                return (now_ts - ts).total_seconds()
            except Exception:
                return 9999
        with state_lock:
            state["trade_suggestions"] = [
                t for t in state["trade_suggestions"]
                if _suggestion_age_secs(t) < SUGGESTION_COOLDOWN_SECS
            ]

        # Auto-backfill in background thread to avoid blocking scanner
        global _candle_backfill_busy, _tick_backfill_busy
        with _backfill_busy_lock:
            if not _candle_backfill_busy:
                _candle_backfill_busy = True
                threading.Thread(target=_backfill_candles_if_stale, daemon=True, name='candle-bf').start()
        if _use_truedata():
            with _backfill_busy_lock:
                if not _tick_backfill_busy:
                    _tick_backfill_busy = True
                    threading.Thread(target=_backfill_ticks_if_stale, daemon=True, name='tick-bf').start()

        # Load latest 300 candles
        df = read_sql(
            "SELECT timestamp, symbol, open, high, low, close, volume, vwap, oi "
            "FROM minute_candles WHERE symbol = 'NIFTY-I' "
            "ORDER BY timestamp DESC LIMIT 300"
        )
        if df.empty or len(df) < 250:
            return

        df = df.sort_values("timestamp").reset_index(drop=True)
        df["timestamp"] = pd.to_datetime(df["timestamp"])

        # Compute features
        featured = compute_all_macro_indicators(df)
        if featured.empty:
            return

        latest = featured.iloc[-1].to_dict()

        # ── Compute live micro features from last ~120s of NIFTY-I ticks ──────
        # Used as a 30% blend with the macro model in directional scoring below.
        # Falls back to None if bid/ask coverage is too thin (we don't force a
        # stale value into the model).
        micro_latest = None
        try:
            tick_df = read_sql(
                "SELECT timestamp, symbol, price, volume, bid_price, ask_price, "
                "bid_qty, ask_qty FROM tick_data WHERE symbol = 'NIFTY-I' "
                "AND bid_price > 0 AND ask_price > 0 "
                "ORDER BY timestamp DESC LIMIT 200"
            )
            if not tick_df.empty and len(tick_df) >= 30:
                tick_df = tick_df.sort_values("timestamp").reset_index(drop=True)
                from features.micro_features import compute_micro_features
                micro_df = compute_micro_features(tick_df, window_seconds=30)
                if not micro_df.empty:
                    micro_latest = micro_df.iloc[-1].to_dict()
        except Exception as e:
            logger.debug(f"micro feature compute skipped: {e}")
        candle_close = float(latest.get("close", 0))
        live_underlying_quote = _overlay_live_underlying_on_state()
        live_underlying_price = _safe_float(live_underlying_quote.get("price"))
        # latest["close"] stays as candle_close for signal generators — DO NOT overwrite with live price.
        # _overlay_live_underlying_on_state() already set state["last_price"] to live price for display.
        with state_lock:
            if not live_underlying_price:
                state["last_price"] = candle_close
            state["last_scan"] = datetime.now().strftime("%H:%M:%S")
            state["scan_count"] += 1

        # Regime
        regime_window = df.tail(100)[["open", "high", "low", "close", "volume"]].copy()
        regime = regime_detector.detect(regime_window)
        with state_lock:
            state["regime"] = regime.value
        regime_strategies = get_strategies_for_regime(regime)

        # Signals — use candle_close (not live tick price) for signal condition checks
        # to keep feature consistency with RSI, VWAP, EMAs, etc.
        signal_latest = dict(latest)
        signal_latest["close"] = candle_close
        signals = generate_signals(signal_latest, "NIFTY-I")
        state["signals_checked"] += len(signals) if signals else 0

        if not signals:
            state["block_reason"] = "no_signals"
            state["block_detail"] = "No strategy setup passed the signal generator."
            return

        # ── Time-of-day gate (added 2026-04-15, ported from backtest) ─────
        # Backtest enforces these windows via SKIP_FIRST_MIN / SKIP_LAST_MIN /
        # AFTERNOON_CUT from the active risk profile. Live was missing them
        # entirely, letting afternoon entries slip through that backtest
        # would have rejected. MEDIUM profile: afternoon_cut=210 = 12:45 IST.
        from config.risk_profiles import get_risk_profile as _get_rp_t, RiskLevel as _RL_t
        _prof = _get_rp_t(_RL_t.MEDIUM)
        now_ist = datetime.now()
        minutes_from_open = max(0, now_ist.hour * 60 + now_ist.minute - 555)  # 9:15 IST = 555 min
        if minutes_from_open < _prof.skip_first_min:
            state["block_reason"] = "opening_filter"
            state["block_detail"] = f"Opening filter active: {minutes_from_open}min from open < {_prof.skip_first_min}min."
            return
        if minutes_from_open > (375 - _prof.skip_last_min):
            state["block_reason"] = "closing_filter"
            state["block_detail"] = f"Closing filter active: {minutes_from_open}min from open."
            return
        if minutes_from_open > _prof.afternoon_cut and not allow_late_entries:
            state["block_reason"] = "afternoon_cutoff"
            state["block_detail"] = (
                f"New auto entries blocked after {_prof.afternoon_cut}min from open "
                f"({9 + (_prof.afternoon_cut + 15) // 60:02d}:{(_prof.afternoon_cut + 15) % 60:02d} IST). "
                f"Now {minutes_from_open}min from open."
            )
            logger.info(
                f"SKIP all signals: past afternoon_cut "
                f"({minutes_from_open}min from open > {_prof.afternoon_cut}min)"
            )
            return
        if minutes_from_open > _prof.afternoon_cut and allow_late_entries:
            state["block_reason"] = "late_session_override"
            state["block_detail"] = (
                f"Late entries allowed by ALLOW_LATE_ENTRIES after "
                f"{_prof.afternoon_cut}min cutoff. Now {minutes_from_open}min from open."
            )

        # ── Consecutive-SL cooldown (added 2026-04-15, ported from backtest) ─
        # After 2 SL hits in a row, pause new entries for 30 minutes. Resets
        # on any non-SL exit. Prevents the 4-SL-cluster pattern from today.
        global _consecutive_sl_hits, _sl_pause_until
        if datetime.now() < _sl_pause_until:
            remaining = int((_sl_pause_until - datetime.now()).total_seconds() / 60)
            logger.info(f"SKIP all signals: SL cooldown active ({remaining}min remaining)")
            return

        today = date.today()
        expiry = get_nearest_expiry(today)
        dte = get_days_to_expiry(today, expiry) if expiry else 0

        for sig in signals:
            ml_prob = 0.5
            if predictor.is_loaded:
                p = predictor.predict_macro(latest)
                if p is not None:
                    ml_prob = p
                # Micro-model blend DISABLED 2026-04-15 after live-vs-backtest
                # divergence investigation:
                #   - Backtest uses macro-only ml_prob
                #   - Live was blending 70% macro + 30% micro
                #   - micro_model AUC = 0.50 (random) → adds NOISE, not signal
                #   - On 2026-04-15 11:15 trade: macro=0.407 (score 0.74, reject)
                #     but blended=0.358 (score 0.76, execute) — the 0.05 shift
                #     across the 0.75 floor is pure noise firing trades the
                #     backtest correctly rejects. Three consecutive losing days
                #     (Apr 9/10/15) traced to this.
                # The micro_model stays loaded but is no longer blended into
                # directional scoring until its AUC > 0.55.

            strat_prob = strategy_predictor.predict(sig.strategy, latest) or 0.5
            # Strategy model outputs 0.003–0.11 due to 97% negative class imbalance.
            # Threshold 0.02 ≈ top 50% of model outputs — blocks clearly weak setups only.
            if strat_prob < 0.02:
                continue

            # For PUT signals, use inverted ML prob as directional confidence
            # (high ml_prob = bullish → low PUT confidence; low ml_prob = bearish → high PUT confidence)
            directional_prob = ml_prob if sig.direction == "CALL" else (1.0 - ml_prob)

            flow_score = 0.5
            pcr = latest.get("pcr")
            if pcr and not np.isnan(pcr):
                flow_score = min(0.2 + 0.3 * (pcr / 1.2), 1.0)
            else:
                # OBV slope + MFI direction-aware fallback when PCR unavailable
                obv_slope = latest.get("obv_slope", 0) or 0
                mfi = latest.get("mfi", 50) or 50
                if sig.direction == "CALL":
                    obv_contrib = 0.15 if obv_slope > 0 else (-0.10 if obv_slope < 0 else 0.0)
                    mfi_contrib = 0.15 if mfi > 60 else (-0.10 if mfi < 40 else 0.0)
                else:  # PUT
                    obv_contrib = 0.15 if obv_slope < 0 else (-0.10 if obv_slope > 0 else 0.0)
                    mfi_contrib = 0.15 if mfi < 40 else (-0.10 if mfi > 60 else 0.0)
                flow_score = max(0.20, min(1.0, 0.50 + obv_contrib + mfi_contrib))

            regime_bonus = 0.05 if regime_strategies and sig.strategy in regime_strategies else 0.0
            final_score = (
                WEIGHT_ML_PROBABILITY * directional_prob
                + WEIGHT_OPTIONS_FLOW * flow_score
                + WEIGHT_TECHNICAL_STRENGTH * sig.technical_strength
                + regime_bonus
            )

            # Quality floor raised 2026-04-08 from 0.70 → 0.75 after backtest analysis:
            #   0.70-0.75 bucket: 25 trades, 28% WR, -₹3,551 (drag on P&L)
            #   0.75-0.80 bucket: 12 trades, 42% WR, +₹1,207
            #   0.80+ bucket:     17 trades, 76% WR, +₹34,718
            # The 0.70-0.75 range adds noise without edge — filter it out.
            from config.risk_profiles import get_risk_profile as _get_rp, RiskLevel as _RL
            from strategy.regime_detector import MarketRegime
            _med_profile = _get_rp(_RL.MEDIUM)
            effective_threshold = max(0.75, SCORE_THRESHOLD, _med_profile.put_score_threshold)

            # Strategy-specific gates (evidence from backtest with real slippage)
            if sig.strategy == "bearish_momentum" and sig.direction == "PUT":
                # Current option-complete labels show SIDEWAYS bearish_momentum
                # PUTs are the weak bucket. Keep the setup only when both model
                # direction and flow are unusually strong.
                if regime == MarketRegime.SIDEWAYS and (directional_prob < 0.88 or flow_score < 0.70):
                    logger.info(
                        f"SKIP bearish_momentum PUT: sideways weak edge "
                        f"(directional_prob={directional_prob:.3f}, flow={flow_score:.3f})"
                    )
                    continue

                # ── Gate A: trend-context filter (added 2026-04-19) ─────────
                # bearish_momentum fires PUT signals on 1-bar red candles. In a
                # confirmed uptrend (close > ema50 AND ema20 > ema50), these are
                # pullbacks that almost always revert. Require much higher ML
                # conviction (>=0.85) to take the trade in that context.
                close_px = float(latest.get("close", 0) or 0)
                ema20_v  = float(latest.get("ema20", 0) or 0)
                ema50_v  = float(latest.get("ema50", 0) or 0)
                in_uptrend = (close_px > 0 and ema50_v > 0
                              and close_px > ema50_v and ema20_v > ema50_v)
                if in_uptrend and directional_prob < 0.85:
                    logger.info(
                        f"SKIP bearish_momentum PUT: uptrend context "
                        f"(close={close_px:.2f} ema20={ema20_v:.2f} ema50={ema50_v:.2f}) "
                        f"and directional_prob={directional_prob:.3f} < 0.85"
                    )
                    continue
                # ── Gate B: multi-timeframe RSI divergence (added 2026-04-24,
                # loosened 2026-04-29). Apr 22-23 live losses entered with
                # rsi_1m<40 + rsi_15m>85. Apr 28 added 2 more near-misses
                # (rsi_1m=40.9 and 44.1) that Gate B with strict <40 missed.
                # Loosening to <45 catches those without filtering legitimate
                # reversals — bearish_momentum PUT into a clearly stretched
                # higher-TF (r15m>80) is the wrong setup whether r1m is 38
                # or 44.
                rsi_1m  = float(latest.get("rsi") or 50.0)
                rsi_15m = float(latest.get("rsi_15m") or 50.0)
                if rsi_1m < 45.0 and rsi_15m > 80.0:
                    logger.info(
                        f"SKIP bearish_momentum PUT: multi-TF RSI divergence "
                        f"(rsi_1m={rsi_1m:.1f}<45 rsi_15m={rsi_15m:.1f}>80) — "
                        f"pullback-bottom inside stretched-up higher-TF"
                    )
                    continue
            elif sig.strategy == "mean_reversion":
                # Only fire in SIDEWAYS/LOW_VOLATILITY — in trending markets it fights the trend
                # (scores 0.90-0.94 but still lost on trending days in backtest)
                if regime not in (MarketRegime.SIDEWAYS, MarketRegime.LOW_VOLATILITY):
                    continue
                # ML must confirm direction: directional_prob < 0.40 = model actively opposes signal
                if directional_prob < 0.40:
                    continue
                # Trend-context gate for mean_reversion PUT (added 2026-04-29
                # after Apr 29 PUT mean_rev MAE -₹3,433 / final -₹60). PUT
                # mean_reversion in an established uptrend with stretched
                # higher-TF (r15m>70) is the same anti-pattern as bearish_
                # momentum PUT in uptrend — fading the dominant trend.
                if sig.direction == "PUT":
                    close_px = float(latest.get("close", 0) or 0)
                    ema20_v  = float(latest.get("ema20", 0) or 0)
                    ema50_v  = float(latest.get("ema50", 0) or 0)
                    rsi_15m  = float(latest.get("rsi_15m") or 50.0)
                    in_uptrend = (close_px > 0 and ema50_v > 0
                                  and close_px > ema50_v and ema20_v > ema50_v)
                    if in_uptrend and rsi_15m > 70.0:
                        logger.info(
                            f"SKIP mean_reversion PUT: uptrend+stretched higher-TF "
                            f"(close={close_px:.2f} ema50={ema50_v:.2f} rsi_15m={rsi_15m:.1f}>70)"
                        )
                        continue
                effective_threshold = max(effective_threshold, 0.80)
            elif sig.strategy == "vwap_momentum_breakout":
                # Tightened 2026-04-08: was firing on 2-3 bar micro-spikes that reverted
                # immediately. Now requires sustained breakout (>=2 of last 3 bars green
                # AND last close > 3-bar-ago close) plus 0.78 score floor.
                if regime not in (MarketRegime.TRENDING_BULL, MarketRegime.LOW_VOLATILITY):
                    continue
                if len(featured) >= 4:
                    last3 = featured.iloc[-4:-1]
                    sustained_up = bool(
                        (last3["close"] > last3["open"]).sum() >= 2
                        and last3["close"].iloc[-1] > last3["close"].iloc[0]
                    )
                    if not sustained_up:
                        continue
                effective_threshold = max(effective_threshold, 0.78)

            allowed, guard_reason = _candidate_guard_allows(sig, regime, directional_prob, final_score)
            if not allowed:
                logger.info(f"SKIP {sig.strategy} {sig.direction}: {guard_reason}")
                continue

            if final_score < effective_threshold:
                continue

            # ── Same-(strategy, direction) ladder cooldown (added 2026-04-29) ─
            # Prevents firing multiple entries on the same exhausted move.
            # Apr 28 fired 5 bearish_momentum PUTs in 65min, 4 lost. Apr 23
            # fired 3 bearish_momentum PUTs in 8min, 2 lost. Block subsequent
            # entries of the same (strategy, direction) for 15 min after one
            # fires, regardless of strike.
            sd_key = (sig.strategy, sig.direction)
            last_sd = _last_entry_by_strat_dir.get(sd_key)
            if last_sd is not None:
                age = (datetime.now() - last_sd).total_seconds()
                if age < STRATEGY_DIRECTION_COOLDOWN_SECS:
                    remaining = int((STRATEGY_DIRECTION_COOLDOWN_SECS - age) / 60)
                    logger.info(
                        f"SKIP {sig.strategy} {sig.direction}: same-strat/dir cooldown "
                        f"({remaining}min left, last fired {int(age/60)}min ago) — "
                        f"avoid laddering"
                    )
                    continue

            # ── Previous-bar direction confirmation (CONTINUATION ONLY) ──────
            # Rejects trades where the previous 1-min bar moved counter to the
            # signal direction. Only applied to CONTINUATION strategies
            # (vwap_momentum_breakout); skipped for reversal strategies
            # (bearish_momentum, mean_reversion) because a reversal signal
            # *should* fire against the prior bar's direction.
            #
            # Backtest testing 2026-04-08: applying this gate to reversal
            # strategies filtered 8 MEDIUM trades, net -₹13,872 of filtered
            # profit. Making it strategy-aware restored ~₹10k of that.
            CONTINUATION_STRATEGIES = {"vwap_momentum_breakout"}
            if sig.strategy in CONTINUATION_STRATEGIES and len(featured) >= 2:
                prev_bar = featured.iloc[-2]
                prev_open = float(prev_bar.get("open", 0))
                prev_close = float(prev_bar.get("close", 0))
                if prev_open > 0:
                    prev_move_pct = (prev_close - prev_open) / prev_open
                    if sig.direction == "PUT" and prev_move_pct > 0.0010:
                        logger.info(
                            f"SKIP {sig.strategy} {sig.direction}: prev-bar bullish "
                            f"({prev_move_pct*100:+.3f}%) — continuation-only filter"
                        )
                        continue
                    if sig.direction == "CALL" and prev_move_pct < -0.0010:
                        logger.info(
                            f"SKIP {sig.strategy} {sig.direction}: prev-bar bearish "
                            f"({prev_move_pct*100:+.3f}%) — continuation-only filter"
                        )
                        continue

            # ── Micro-level entry confirmation (CONTINUATION ONLY) ──────────
            # Same reasoning as the prev-bar gate above: reversal strategies
            # fire against current momentum by design, so rejecting them for
            # "momentum opposes direction" is self-defeating. Only apply to
            # continuation strategies. Reversal strategies rely on the
            # option-premium confirmation gate below instead.
            if sig.strategy in CONTINUATION_STRATEGIES:
                try:
                    if micro_latest is not None:
                        tick_mom = micro_latest.get("tick_momentum", 0)
                        if tick_mom is not None and not np.isnan(tick_mom):
                            MICRO_THRESHOLD = 0.1
                            if sig.direction == "CALL" and tick_mom < -MICRO_THRESHOLD:
                                logger.info(
                                    f"SKIP {sig.strategy} CALL: tick_momentum {tick_mom:.3f} "
                                    f"strongly selling — micro opposes entry"
                                )
                                continue
                            if sig.direction == "PUT" and tick_mom > MICRO_THRESHOLD:
                                logger.info(
                                    f"SKIP {sig.strategy} PUT: tick_momentum {tick_mom:.3f} "
                                    f"strongly buying — micro opposes entry"
                                )
                                continue
                except Exception as _e:
                    logger.debug(f"micro confirmation check skipped: {_e}")

            # ── Option-premium confirmation gate (Fix D, 2026-04-08) ────────
            # Look at the last 30 SECONDS of ticks for the SPECIFIC option
            # contract we're about to buy. If its premium has been actively
            # falling >0.8% in that window, reject — we'd be catching a
            # falling knife.
            #
            # Strict time window (not tick count) — illiquid strikes with
            # few ticks get skipped entirely (fail-open), which is the
            # correct behavior since microstructure on thin books is noise.
            #
            # This catches today's ₹-7,031 live trade: 24000PE premium fell
            # 233.9→232.7 in ~25 seconds before entry.
            try:
                if not expiry:
                    raise ValueError("no expiry — skipping premium gate")
                now_ts = datetime.now()
                window_start = now_ts - timedelta(seconds=30)
                # Build the option symbol (same logic as below)
                _atm_probe = round(latest.get("close", 0) / 50) * 50
                _opt_type_probe = "CE" if sig.direction == "CALL" else "PE"
                _exp_code_probe = expiry.strftime("%y%m%d") if expiry else "000000"
                _opt_sym_probe = f"NIFTY{_exp_code_probe}{_atm_probe}{_opt_type_probe}"

                prem_ticks = read_sql(
                    "SELECT timestamp, price FROM tick_data "
                    "WHERE symbol = :sym "
                    "AND timestamp >= :start "
                    "ORDER BY timestamp",
                    {"sym": _opt_sym_probe, "start": window_start},
                )
                if not prem_ticks.empty and len(prem_ticks) >= 8:
                    first_p = float(prem_ticks.iloc[0]["price"])
                    last_p = float(prem_ticks.iloc[-1]["price"])
                    if first_p > 0:
                        slope_pct = (last_p - first_p) / first_p
                        if slope_pct < -0.008:
                            logger.info(
                                f"SKIP {sig.strategy} {sig.direction}: "
                                f"option premium falling {slope_pct*100:+.2f}% "
                                f"in last 30s ({first_p:.2f}→{last_p:.2f}) — premium gate"
                            )
                            continue
            except Exception as _prem_err:
                logger.debug(f"option premium gate skipped: {_prem_err}")

            atm = round(latest.get("close", 0) / 50) * 50
            opt_type = "CE" if sig.direction == "CALL" else "PE"
            exp_code = expiry.strftime("%y%m%d") if expiry else "000000"
            opt_symbol = f"NIFTY{exp_code}{atm}{opt_type}"

            # Risk label based on score confidence
            if final_score >= 0.70:
                risk_label = "LOW"
            elif final_score >= 0.60:
                risk_label = "MEDIUM"
            else:
                risk_label = "HIGH"

            # Try to get current option price — tick cache first, then DB candle, then REST
            # Use ASK price for entry (we're the buyer, we pay the ask).
            # Fall back to LTP if bid/ask not available.
            opt_ltp = None
            raw_quote = {}
            try:
                cache_data = json.loads(Path(LIVE_CACHE_FILE).read_text())
                tick_entry = cache_data.get(opt_symbol, {})
                raw_quote = tick_entry or {}
                # Prefer ask price for entry; fall back to last traded price
                ask = float(tick_entry.get("ask", 0) or 0)
                ltp = float(tick_entry.get("price", 0) or 0)
                p = ask if ask > 0 else ltp
                if p > 0:
                    opt_ltp = p
            except Exception:
                pass

            dhan_quote = _get_dhan_quote_snapshot(opt_symbol)
            if dhan_quote:
                raw_quote = {**raw_quote, **dhan_quote}
                ask = _safe_float(dhan_quote.get("ask"))
                ltp = _safe_float(dhan_quote.get("price") or dhan_quote.get("ltp") or dhan_quote.get("last_price"))
                if not opt_ltp and (ask or ltp):
                    opt_ltp = ask if ask and ask > 0 else ltp

            decision_filter_prob = None
            final_score, decision_filter_prob = _apply_decision_filter(
                latest.to_dict() if hasattr(latest, "to_dict") else dict(latest),
                raw_quote,
                ml_prob,
                final_score,
            )
            if final_score >= 0.70:
                risk_label = "LOW"
            elif final_score >= 0.60:
                risk_label = "MEDIUM"
            else:
                risk_label = "HIGH"

            if not opt_ltp:
                try:
                    row = read_sql(
                        "SELECT close, timestamp FROM minute_candles WHERE symbol = :sym ORDER BY timestamp DESC LIMIT 1",
                        {"sym": opt_symbol}
                    )
                    if not row.empty:
                        candle_age = (pd.Timestamp.now(tz="UTC") - pd.to_datetime(row.iloc[0]["timestamp"], utc=True)).total_seconds()
                        if candle_age < 300:  # only use if within 5 minutes
                            opt_ltp = float(row.iloc[0]["close"])
                            logger.debug(f"opt_ltp from DB candle ({candle_age:.0f}s old) for {opt_symbol}: {opt_ltp}")
                        else:
                            logger.debug(f"DB candle too stale ({candle_age:.0f}s) for {opt_symbol}, trying REST")
                except Exception:
                    pass

            if not opt_ltp and _use_truedata():
                # REST fallback — fetch latest 1-min bar directly from TrueData
                try:
                    from data.truedata_adapter import TrueDataAdapter
                    _td = TrueDataAdapter()
                    if _td.authenticate():
                        bars = _td.fetch_last_n_bars(opt_symbol, n=1, interval="1min")
                        if bars is not None and not bars.empty:
                            opt_ltp = float(bars.iloc[-1]["close"])
                            logger.info(f"opt_ltp from REST for {opt_symbol}: {opt_ltp}")
                except Exception as e:
                    logger.debug(f"REST price fallback failed for {opt_symbol}: {e}")

            if not opt_ltp and _use_dhan():
                try:
                    from scripts.dhan_download_history import fetch_intraday, preset_for_symbol
                    from database.db import upsert_candles as _upsert_dhan

                    today = date.today()
                    start_dt = datetime(today.year, today.month, today.day, 9, 15, 0)
                    bars = fetch_intraday(preset_for_symbol(opt_symbol), start_dt, datetime.now())
                    if bars is not None and not bars.empty:
                        _upsert_dhan(bars)
                        opt_ltp = float(bars.iloc[-1]["close"])
                        logger.info(f"opt_ltp from Dhan for {opt_symbol}: {opt_ltp}")
                except Exception as e:
                    logger.debug(f"Dhan price fallback failed for {opt_symbol}: {e}")

            # Dynamic SL and target based on signal quality (score-tiered)
            # Targets are a ceiling — trailing SL (activates at +10%, ratchets up) is what
            # captures most profit in practice. Hard target only fires on sharp one-way moves.
            if final_score >= 0.75:
                sl_pct, target_pct = 0.15, 0.55   # was 70% — most moves exhaust before that
            elif final_score >= 0.65:
                sl_pct, target_pct = 0.15, 0.45
            else:
                sl_pct, target_pct = 0.12, 0.35

            sl_price = round(opt_ltp * (1 - sl_pct), 2) if opt_ltp else None
            target_price = round(opt_ltp * (1 + target_pct), 2) if opt_ltp else None

            # Deduplicate: if same signal fired within cooldown, refresh its timestamp
            cooldown_key = (opt_symbol, sig.direction, sig.strategy)
            with state_lock:
                last_fired = _suggestion_cooldown.get(cooldown_key)
            if last_fired and (datetime.now() - last_fired).total_seconds() < SUGGESTION_COOLDOWN_SECS:
                # Refresh existing suggestion with latest scores + price
                with state_lock:
                    for existing in state["trade_suggestions"]:
                        if existing.get("symbol") == opt_symbol and existing.get("strategy") == sig.strategy:
                            existing["time"] = datetime.now().strftime("%H:%M:%S")
                            existing["index_price"] = round(latest.get("close", 0), 1)
                            existing["ml_prob"] = round(ml_prob, 4)
                            existing["final_score"] = round(final_score, 4)
                            existing["decision_filter_prob"] = round(decision_filter_prob, 4) if decision_filter_prob is not None else None
                            existing["risk_label"] = risk_label
                            existing["lots"] = _lots_for_score(final_score)
                            if opt_ltp:
                                existing["entry_premium"] = opt_ltp
                                existing["sl_price"] = sl_price
                                existing["target_price"] = target_price
                continue
            with state_lock:
                _suggestion_cooldown[cooldown_key] = datetime.now()

            lots = _lots_for_score(final_score)
            trade = {
                "time": datetime.now().strftime("%H:%M:%S"),
                "symbol": opt_symbol,
                "direction": sig.direction,
                "strategy": sig.strategy,
                "entry_premium": opt_ltp,
                "sl_price": sl_price,
                "target_price": target_price,
                "sl_pct": sl_pct,
                "target_pct": target_pct,
                "lots": lots,
                "expiry": str(expiry),
                "dte": dte,
                "ml_prob": round(ml_prob, 4),
                "strat_prob": round(strat_prob, 4),
                "flow_score": round(flow_score, 2),
                "final_score": round(final_score, 4),
                "decision_filter_prob": round(decision_filter_prob, 4) if decision_filter_prob is not None else None,
                "risk_label": risk_label,
                "regime": regime.value,
                "index_price": round(latest.get("close", 0), 1),
            }
            snapshot_id = _capture_live_snapshot(
                trade,
                latest_features=latest.to_dict() if hasattr(latest, "to_dict") else latest,
                raw_quote=raw_quote,
                mode=trade_mode,
            )
            if snapshot_id:
                trade["snapshot_id"] = snapshot_id

            with state_lock:
                state["trade_suggestions"].append(trade)
                # Keep only last 50 suggestions to avoid unbounded growth
                if len(state["trade_suggestions"]) > 50:
                    state["trade_suggestions"] = state["trade_suggestions"][-50:]
                # Record this fire for the same-(strategy, direction) ladder cooldown
                _last_entry_by_strat_dir[(sig.strategy, sig.direction)] = datetime.now()

            logger.info(
                f"TRADE SUGGESTION: {sig.direction} {opt_symbol} | "
                f"ML={ml_prob:.2f} Strat={strat_prob:.2f} Score={final_score:.2f}"
            )

            # Server-side audio alert when no browser tab is open (no SSE clients)
            if _sse_client_count == 0:
                try:
                    import subprocess as _sp
                    _sp.Popen(
                        ["afplay", "/System/Library/Sounds/Glass.aiff"],
                        stdout=_sp.DEVNULL, stderr=_sp.DEVNULL
                    )
                except Exception:
                    pass

            # Auto-trade mode: enter the position automatically without waiting for manual action
            if auto_trade_enabled:
                _auto_enter_position(trade, trade_mode="test")

            break

    except Exception as e:
        logger.error(f"Scan error: {e}", exc_info=True)
    finally:
        with state_lock:
            state["status"] = "idle"


_eod_done_date: str = ""  # tracks which date we already ran EOD for

def _run_end_of_day():
    """
    End-of-day tasks (run once after 15:35 IST):
    1. Backfill any missing NIFTY-I candles for today
    2. Optional production retrain, disabled by default to avoid overwriting
       the promoted Optuna model without validation.
    """
    global _eod_done_date
    import subprocess as sp

    today = date.today().isoformat()
    if _eod_done_date == today:
        return
    _eod_done_date = today
    logger.info("=== END-OF-DAY AUTOMATION STARTING ===")

    project_root = Path(__file__).resolve().parent.parent
    python_bin = _project_python_bin(project_root)

    # 1. Backfill missing candles
    try:
        logger.info("EOD: Backfilling any missing candles for today...")
        from database.db import upsert_candles
        start_dt = datetime(date.today().year, date.today().month, date.today().day, 9, 15, 0)
        end_dt = datetime(date.today().year, date.today().month, date.today().day, 15, 31, 0)
        if _use_dhan():
            from scripts.dhan_download_history import fetch_intraday, preset_for_symbol
            bars = fetch_intraday(preset_for_symbol("NIFTY-I"), start_dt, end_dt)
        elif _use_truedata():
            from data.truedata_adapter import TrueDataAdapter
            td_eod = TrueDataAdapter()
            bars = td_eod.fetch_historical_bars("NIFTY-I", start_dt, end_dt, interval="1min") if td_eod.authenticate() else pd.DataFrame()
        else:
            bars = pd.DataFrame()
        if not bars.empty:
            for col in ["vwap", "oi"]:
                if col not in bars.columns:
                    bars[col] = 0
            bars = bars[["timestamp", "symbol", "open", "high", "low", "close", "volume", "vwap", "oi"]]
            upsert_candles(bars)
            logger.info(f"EOD: Upserted {len(bars)} candles for today")
    except Exception as e:
        logger.error(f"EOD backfill error: {e}")

    # 2. Production macro retrain is opt-in only. The promoted Optuna model must
    # not be overwritten by the daily EOD job unless an operator explicitly
    # enables it after validation.
    if os.getenv("EOD_ALLOW_PRODUCTION_RETRAIN", "false").lower() in {"1", "true", "yes", "on"}:
        try:
            retrain_script = str(project_root / "scripts" / "incremental_train.py")
            if os.path.exists(retrain_script):
                logger.warning("EOD: EOD_ALLOW_PRODUCTION_RETRAIN=true, running incremental retrain...")
                result = sp.run(
                    [python_bin, retrain_script, "--days", "2"],
                    cwd=str(project_root), capture_output=True, text=True, timeout=300,
                )
                if result.returncode == 0:
                    logger.info("EOD: Retrain completed successfully")
                else:
                    logger.error(f"EOD: Retrain failed: {result.stderr[:500]}")
        except Exception as e:
            logger.error(f"EOD retrain error: {e}")
    else:
        logger.info("EOD: Production macro retrain skipped (EOD_ALLOW_PRODUCTION_RETRAIN=false)")

    # 3. Outcome-based strategy model retrain (uses real backtest WIN/LOSS
    # outcomes from backtest_results/trades_*.csv). Safe to run nightly even
    # when there's no new data — the script's --min-samples threshold makes
    # it a no-op for strategies with <15 samples.
    try:
        outcome_script = str(project_root / "scripts" / "train_outcome_models.py")
        if os.path.exists(outcome_script):
            logger.info("EOD: Running outcome-based strategy model retrain...")
            result = sp.run(
                [python_bin, outcome_script],
                cwd=str(project_root), capture_output=True, text=True, timeout=180,
            )
            if result.returncode == 0:
                logger.info("EOD: Outcome strategy retrain completed")
            else:
                logger.error(f"EOD: Outcome retrain failed: {result.stderr[:500]}")
    except Exception as e:
        logger.error(f"EOD outcome retrain error: {e}")

    logger.info("=== END-OF-DAY AUTOMATION COMPLETE ===")


def background_scanner():
    """Background thread that scans every 30 seconds. Triggers EOD tasks after market close."""
    global scanner_enabled
    while True:
        now = datetime.now()

        if scanner_enabled:
            try:
                scan_market()
            except Exception as e:
                logger.error(f"Scanner error: {e}")
                state["status"] = "idle"
        else:
            state["status"] = "stopped"

        # End-of-day tasks: run once after 15:35 IST on weekdays
        if now.weekday() < 5 and now.hour == 15 and now.minute >= 35:
            try:
                _run_end_of_day()
            except Exception as e:
                logger.error(f"EOD error: {e}")

        # Auto-start collector during market hours
        if 9 <= now.hour < 16 and now.weekday() < 5:
            _ensure_collector()

        time.sleep(30)


replay_state = {
    "status": "idle",        # idle, running, done
    "date": None,
    "progress": 0,
    "total_minutes": 0,
    "current_time": None,
    "current_price": 0,
    "regime": "UNKNOWN",
    "trades": [],
    "total_pnl": 0,
    "ticks_processed": 0,
}


def run_replay(replay_date: str):
    """Run tick replay for a specific date in background."""
    global replay_state
    from backtest.option_resolver import get_nearest_expiry, get_days_to_expiry, clear_cache

    replay_state = {
        "status": "running", "date": replay_date, "progress": 0,
        "total_minutes": 0, "current_time": None, "current_price": 0,
        "regime": "UNKNOWN", "trades": [], "total_pnl": 0, "ticks_processed": 0,
    }
    clear_cache()

    try:
        # Load ticks for this day
        ticks = read_sql(
            "SELECT timestamp, price, volume, oi, bid_price, ask_price, bid_qty, ask_qty "
            "FROM tick_data WHERE symbol = 'NIFTY-I' AND timestamp::date = :dt "
            "ORDER BY timestamp",
            {"dt": replay_date},
        )
        if ticks.empty:
            replay_state["status"] = "done"
            return

        ticks["timestamp"] = pd.to_datetime(ticks["timestamp"])

        # Load warmup candles
        warmup = read_sql(
            "SELECT timestamp, symbol, open, high, low, close, volume, vwap, oi "
            "FROM minute_candles WHERE symbol = 'NIFTY-I' "
            "AND timestamp < :dt ORDER BY timestamp DESC LIMIT 300",
            {"dt": replay_date},
        )
        warmup["timestamp"] = pd.to_datetime(warmup["timestamp"])
        candle_buffer = warmup.sort_values("timestamp").reset_index(drop=True)

        # Group by minute
        ticks["minute"] = ticks["timestamp"].dt.floor("min")
        minute_groups = ticks.groupby("minute")
        minutes = sorted(minute_groups.groups.keys())
        replay_state["total_minutes"] = len(minutes)

        in_trade = False
        current_trade = None
        option_info = None
        daily_trades = 0
        LOT_SIZE = 65
        SL_PCT = 0.30
        TGT_PCT = 0.50
        COMMISSION = 40.0

        for idx, minute_ts in enumerate(minutes):
            minute_ticks = minute_groups.get_group(minute_ts)
            replay_state["ticks_processed"] += len(minute_ticks)
            replay_state["progress"] = int((idx + 1) / len(minutes) * 100)
            replay_state["current_time"] = str(minute_ts)
            replay_state["current_price"] = float(minute_ticks["price"].iloc[-1])

            # Check open trade against ticks
            if in_trade and current_trade and option_info:
                entry_prem = option_info["entry_premium"]
                prem_df = option_info["premium_df"]
                ts_pd = pd.to_datetime(minute_ts)
                mask = (prem_df["timestamp"] - ts_pd).abs() <= pd.Timedelta(minutes=1)
                prem_row = prem_df[mask]

                if not prem_row.empty:
                    p_high = float(prem_row.iloc[0].get("high", prem_row.iloc[0]["premium"]))
                    p_low = float(prem_row.iloc[0].get("low", prem_row.iloc[0]["premium"]))
                    p_close = float(prem_row.iloc[0]["premium"])
                    bars_held = idx - current_trade.get("entry_idx", 0)

                    exit_prem = None
                    result = None
                    if p_low <= entry_prem * (1 - SL_PCT):
                        exit_prem = entry_prem * (1 - SL_PCT)
                        result = "LOSS"
                    elif p_high >= entry_prem * (1 + TGT_PCT):
                        exit_prem = entry_prem * (1 + TGT_PCT)
                        result = "WIN"
                    elif bars_held >= 20:
                        exit_prem = p_close
                        result = "TIMEOUT"

                    if exit_prem:
                        pnl = round((exit_prem - entry_prem) * LOT_SIZE - COMMISSION, 2)
                        current_trade["exit_time"] = str(minute_ts)
                        current_trade["exit_price"] = round(exit_prem, 2)
                        current_trade["pnl"] = pnl
                        current_trade["result"] = result
                        replay_state["trades"].append(current_trade)
                        replay_state["total_pnl"] = round(
                            sum(t["pnl"] for t in replay_state["trades"]), 2
                        )
                        in_trade = False
                        current_trade = None
                        option_info = None

            # Build candle
            candle = {
                "timestamp": minute_ts,
                "symbol": "NIFTY-I",
                "open": float(minute_ticks["price"].iloc[0]),
                "high": float(minute_ticks["price"].max()),
                "low": float(minute_ticks["price"].min()),
                "close": float(minute_ticks["price"].iloc[-1]),
                "volume": int(minute_ticks["volume"].sum()),
                "vwap": 0, "oi": 0,
            }
            candle_buffer = pd.concat(
                [candle_buffer, pd.DataFrame([candle])], ignore_index=True
            ).tail(500)

            # Signal + ML if not in trade
            if not in_trade and len(candle_buffer) >= 250:  # daily_trades < 5 TEMP: disabled to collect more training data
                try:
                    featured = compute_all_macro_indicators(candle_buffer.tail(300).copy())
                    if featured.empty:
                        continue
                    latest = featured.iloc[-1].to_dict()
                except Exception:
                    continue

                # Time filter
                if hasattr(minute_ts, "hour"):
                    mins = minute_ts.hour * 60 + minute_ts.minute - 555
                    if mins < 5 or mins > 360:
                        continue

                # Regime
                try:
                    rw = candle_buffer.tail(100)[["open","high","low","close","volume"]].copy()
                    regime = regime_detector.detect(rw)
                    replay_state["regime"] = regime.value
                except Exception:
                    pass

                signals = generate_signals(latest, "NIFTY-I")
                if not signals:
                    continue

                sig = signals[0]
                ml_prob = 0.5
                if predictor.is_loaded:
                    p = predictor.predict_macro(latest)
                    if p is not None:
                        ml_prob = p

                strat_prob = strategy_predictor.predict(sig.strategy, latest)
                if strat_prob is None or strat_prob < 0.05:
                    strat_prob = 0.5  # fallback when model unavailable / out-of-distribution

                dp = ml_prob if sig.direction == "CALL" else (1.0 - ml_prob)
                score = 0.5 * dp + 0.3 * strat_prob + 0.2 * sig.technical_strength
                if score < 0.55:
                    continue

                # Resolve option
                from backtest.option_resolver import resolve_option_at_entry
                opt = resolve_option_at_entry(
                    index_price=latest["close"], timestamp=minute_ts,
                    direction=sig.direction,
                )
                if opt is None:
                    continue

                entry_prem = opt["entry_premium"]
                if entry_prem <= 0:
                    continue

                current_trade = {
                    "entry_time": str(minute_ts),
                    "symbol": opt["symbol"],
                    "direction": sig.direction,
                    "strategy": sig.strategy,
                    "entry_price": round(entry_prem, 2),
                    "sl": round(entry_prem * (1 - SL_PCT), 2),
                    "target": round(entry_prem * (1 + TGT_PCT), 2),
                    "ml_prob": round(ml_prob, 3),
                    "strat_prob": round(strat_prob, 3),
                    "score": round(score, 3),
                    "entry_idx": idx,
                    "exit_time": None, "exit_price": None, "pnl": None, "result": "OPEN",
                }
                option_info = opt
                in_trade = True
                daily_trades += 1

            time.sleep(0.20)  # Delay for UI polling (200ms × ~375 min ≈ 75s per day)

        replay_state["status"] = "done"
        replay_state["progress"] = 100

    except Exception as e:
        logger.error(f"Replay error: {e}", exc_info=True)
        replay_state["status"] = "done"


REPLAY_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Trader - Replay Simulation</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif; background: #0f1117; color: #e1e4e8; }
        .container { max-width: 1200px; margin: 0 auto; padding: 20px; }
        h1 { color: #58a6ff; margin-bottom: 5px; font-size: 24px; }
        .subtitle { color: #8b949e; margin-bottom: 20px; font-size: 14px; }
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-bottom: 16px; }
        .card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 14px; }
        .card h3 { color: #8b949e; font-size: 11px; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 6px; }
        .card .value { font-size: 24px; font-weight: 700; }
        .green { color: #3fb950; } .red { color: #f85149; } .yellow { color: #d29922; } .blue { color: #58a6ff; }
        .badge { display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 11px; font-weight: 600; }
        .badge-green { background: #0d1117; border: 1px solid #3fb950; color: #3fb950; }
        .badge-red { background: #0d1117; border: 1px solid #f85149; color: #f85149; }
        .badge-yellow { background: #0d1117; border: 1px solid #d29922; color: #d29922; }
        table { width: 100%; border-collapse: collapse; margin-top: 8px; }
        th { text-align: left; padding: 6px 10px; border-bottom: 2px solid #30363d; color: #8b949e; font-size: 11px; text-transform: uppercase; }
        td { padding: 6px 10px; border-bottom: 1px solid #21262d; font-size: 13px; }
        tr:hover { background: #1c2128; }
        .header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; }
        .sim-badge { background: #a371f7; color: #0d1117; padding: 4px 12px; border-radius: 4px; font-weight: 700; font-size: 12px; }
        select, button { background: #21262d; color: #e1e4e8; border: 1px solid #30363d; padding: 8px 16px; border-radius: 6px; font-size: 14px; cursor: pointer; }
        button:hover { background: #30363d; }
        button:disabled { opacity: 0.5; cursor: not-allowed; }
        .progress-bar { width: 100%; height: 6px; background: #21262d; border-radius: 3px; margin-top: 8px; }
        .progress-fill { height: 100%; background: #58a6ff; border-radius: 3px; transition: width 0.3s; }
        .nav { margin-bottom: 16px; }
        .nav a { color: #58a6ff; text-decoration: none; margin-right: 16px; font-size: 14px; }
        .nav a:hover { text-decoration: underline; }
    </style>
    <script>
        function startReplay() {
            const day = document.getElementById('day-select').value;
            if (!day) return;
            document.getElementById('start-btn').disabled = true;
            fetch('/api/replay/start?date=' + day, {method: 'POST'}).then(() => pollReplay());
        }
        function pollReplay() {
            fetch('/api/replay/state').then(r => r.json()).then(data => {
                document.getElementById('status').textContent = data.status;
                document.getElementById('time').textContent = data.current_time ? data.current_time.split(' ')[1] || data.current_time : '--';
                document.getElementById('price').textContent = data.current_price ? '₹' + data.current_price.toLocaleString('en-IN', {maximumFractionDigits:1}) : '--';
                document.getElementById('regime').textContent = data.regime;
                document.getElementById('regime').className = 'value ' + (data.regime.includes('BULL') ? 'green' : data.regime.includes('BEAR') ? 'red' : 'yellow');
                document.getElementById('ticks').textContent = data.ticks_processed.toLocaleString();
                document.getElementById('n-trades').textContent = data.trades.length;
                document.getElementById('pnl').textContent = '₹' + data.total_pnl.toLocaleString('en-IN');
                document.getElementById('pnl').className = 'value ' + (data.total_pnl >= 0 ? 'green' : 'red');
                document.getElementById('progress-fill').style.width = data.progress + '%';
                document.getElementById('progress-text').textContent = data.progress + '%';

                let wins = data.trades.filter(t => t.pnl > 0).length;
                let total = data.trades.length;
                document.getElementById('wr').textContent = total > 0 ? Math.round(wins/total*100) + '%' : '--';

                let html = '';
                data.trades.slice().reverse().forEach(t => {
                    const cls = t.result === 'WIN' ? 'badge-green' : t.result === 'LOSS' ? 'badge-red' : 'badge-yellow';
                    const pnlCls = t.pnl >= 0 ? 'green' : 'red';
                    html += '<tr>' +
                        '<td>' + (t.entry_time ? t.entry_time.split(' ')[1] || t.entry_time.substring(11,19) : '') + '</td>' +
                        '<td><strong>' + t.symbol + '</strong></td>' +
                        '<td><span class="badge ' + (t.direction==='CALL'?'badge-green':'badge-red') + '">' + t.direction + '</span></td>' +
                        '<td>' + t.strategy + '</td>' +
                        '<td>₹' + t.entry_price + '</td>' +
                        '<td>' + (t.exit_price || '--') + '</td>' +
                        '<td class="' + pnlCls + '">₹' + (t.pnl || 0) + '</td>' +
                        '<td><span class="badge ' + cls + '">' + t.result + '</span></td>' +
                        '<td>' + (t.ml_prob*100).toFixed(0) + '%</td>' +
                        '<td>' + (t.score*100).toFixed(0) + '%</td></tr>';
                });
                document.getElementById('trades-body').innerHTML = html || '<tr><td colspan="10" style="text-align:center;color:#484f58">Waiting for trades...</td></tr>';

                if (data.status === 'running') setTimeout(pollReplay, 500);
                else document.getElementById('start-btn').disabled = false;
            });
        }
    </script>
</head>
<body>
    <div class="container">
        <div class="nav">
            <a href="/">← Live Paper Trading</a>
            <a href="/replay"><strong>Replay Simulation</strong></a>
        </div>
        <div class="header">
            <div>
                <h1>Tick Replay Simulation</h1>
                <div class="subtitle">Watch the AI trade a full historical day in fast-forward</div>
            </div>
            <span class="sim-badge">SIMULATION</span>
        </div>

        <div class="card" style="margin-bottom:16px;display:flex;align-items:center;gap:16px">
            <div>
                <h3>Select Day</h3>
                <select id="day-select">
                    <option value="">-- pick a day --</option>
                    DAYS_OPTIONS
                </select>
            </div>
            <button id="start-btn" onclick="startReplay()">▶ Start Replay</button>
            <div style="flex:1">
                <div style="display:flex;justify-content:space-between;font-size:12px;color:#8b949e">
                    <span id="status">idle</span>
                    <span id="progress-text">0%</span>
                </div>
                <div class="progress-bar"><div class="progress-fill" id="progress-fill" style="width:0%"></div></div>
            </div>
        </div>

        <div class="grid">
            <div class="card"><h3>Time</h3><div class="value blue" id="time">--</div></div>
            <div class="card"><h3>NIFTY Price</h3><div class="value blue" id="price">--</div></div>
            <div class="card"><h3>Regime</h3><div class="value yellow" id="regime">--</div></div>
            <div class="card"><h3>Ticks</h3><div class="value" id="ticks">0</div></div>
            <div class="card"><h3>Trades</h3><div class="value" id="n-trades">0</div></div>
            <div class="card"><h3>Win Rate</h3><div class="value green" id="wr">--</div></div>
            <div class="card"><h3>Day P&L</h3><div class="value green" id="pnl">₹0</div></div>
        </div>

        <div class="card">
            <h3>Trades</h3>
            <table>
                <thead><tr>
                    <th>Time</th><th>Contract</th><th>Dir</th><th>Strategy</th>
                    <th>Entry</th><th>Exit</th><th>P&L</th><th>Result</th><th>ML</th><th>Score</th>
                </tr></thead>
                <tbody id="trades-body">
                    <tr><td colspan="10" style="text-align:center;color:#484f58">Select a day and click Start</td></tr>
                </tbody>
            </table>
        </div>
    </div>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/replay")
def replay_page():
    # Get available days from tick data
    days = read_sql("""
        SELECT timestamp::date as day, COUNT(*) as ticks
        FROM tick_data WHERE symbol = 'NIFTY-I'
        GROUP BY 1 HAVING COUNT(*) > 100
        ORDER BY 1
    """)
    options = ""
    for _, r in days.iterrows():
        options += f'<option value="{r["day"]}">{r["day"]} ({r["ticks"]:,} ticks)</option>\n'
    html = REPLAY_HTML.replace("DAYS_OPTIONS", options)
    return render_template_string(html)


@app.route("/api/state")
def api_state():
    _overlay_live_underlying_on_state()
    return jsonify(state)


@app.route("/api/replay/state")
def api_replay_state():
    return jsonify(replay_state)


@app.route("/api/replay/start", methods=["POST"])
def api_replay_start():
    from flask import request
    replay_date = request.args.get("date")
    if not replay_date:
        return jsonify({"error": "date required"}), 400
    thread = threading.Thread(target=run_replay, args=(replay_date,), daemon=True)
    thread.start()
    return jsonify({"status": "started", "date": replay_date})


@app.route("/api/scan", methods=["POST"])
def api_scan():
    scan_market()
    return jsonify({"status": "scanned"})


# ── Paper Trading ─────────────────────────────────────────────────────────────

DEFAULT_LEARNING_GUIDELINES = {
    "avoid_if_spread_pct_gt": 0.08,
    "avoid_if_option_ltp_lt": 8,
    "prefer_if_net_power_gt": 0.65,
    "expiry_day_cutoff_time": "13:30",
    "reject_after_consecutive_sl": 2,
    "manual_confirmation_required_above_lots": 3,
}


def _json_default(value):
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()
    return str(value)


def _json_sanitize(value):
    """Convert pandas/numpy values into strict JSON-safe primitives."""
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if isinstance(value, dict):
        return {str(k): _json_sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_sanitize(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if np.isfinite(v) else None
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()
    return value


def _safe_float(value, default=None):
    try:
        if value is None:
            return default
        v = float(value)
        if v != v:
            return default
        return v
    except Exception:
        return default


def _quote_to_live_cache_row(quote: dict | None) -> dict:
    quote = quote or {}
    return {
        "price": _safe_float(quote.get("price") or quote.get("ltp") or quote.get("last_price")),
        "bid": _safe_float(quote.get("bid")),
        "ask": _safe_float(quote.get("ask")),
        "bid_qty": quote.get("bid_qty"),
        "ask_qty": quote.get("ask_qty"),
        "oi": quote.get("oi"),
        "volume": quote.get("volume"),
        "ts": quote.get("ts") or datetime.now().isoformat(),
        "source": quote.get("source", "dhan_quote"),
    }


def _get_dhan_quote_snapshot(symbol: str, min_interval_secs: float = 1.1) -> dict:
    """Fetch/cache Dhan full quote without violating the 1 quote/sec limit."""
    if os.getenv("TRADE_MODE", "paper").lower() != "dhan":
        return {}
    now = time.time()
    cached = _dhan_quote_cache.get(symbol) or {}
    last_ts = _dhan_quote_ts.get(symbol, 0)
    if cached and now - last_ts < min_interval_secs:
        return cached

    try:
        adapter = getattr(order_manager, "adapter", None)
        if adapter and getattr(adapter, "broker_name", "") == "Dhan":
            quote = adapter.get_quote(symbol)
            if quote:
                _dhan_quote_cache[symbol] = quote
                _dhan_quote_ts[symbol] = now
                return quote
    except Exception as exc:
        _record_system_error("dhan.quote_snapshot", str(exc), context={"symbol": symbol})
    return cached


def _get_live_underlying_quote() -> dict:
    """Return live NIFTY-I quote from tick cache or Dhan quote fallback."""
    cache = {}
    try:
        mtime = os.path.getmtime(LIVE_CACHE_FILE)
        if time.time() - mtime < 30:
            cache = json.loads(Path(LIVE_CACHE_FILE).read_text())
    except Exception:
        pass
    quote = cache.get("NIFTY-I") or {}
    if quote.get("price"):
        return quote

    dhan_quote = _get_dhan_quote_snapshot("NIFTY-I")
    if dhan_quote and dhan_quote.get("price"):
        return _quote_to_live_cache_row(dhan_quote) | dhan_quote
    return quote


def _overlay_live_underlying_on_state():
    quote = _get_live_underlying_quote()
    price = _safe_float(quote.get("price") or quote.get("ltp") or quote.get("last_price"))
    if price:
        with state_lock:
            state["last_price"] = price
            state["last_price_source"] = quote.get("source", "live")
            state["last_price_ts"] = quote.get("ts") or datetime.now().isoformat()
    return quote


def _load_decision_filter():
    global _decision_filter, _decision_filter_mtime
    try:
        if not DECISION_FILTER_PATH.exists():
            _decision_filter = None
            _decision_filter_mtime = 0.0
            return None
        mtime = DECISION_FILTER_PATH.stat().st_mtime
        if _decision_filter is None or mtime != _decision_filter_mtime:
            _decision_filter = joblib.load(DECISION_FILTER_PATH)
            _decision_filter_mtime = mtime
            logger.info(f"Decision filter loaded: {DECISION_FILTER_PATH}")
        return _decision_filter
    except Exception as exc:
        _record_system_error("learning.decision_filter_load", str(exc))
        _decision_filter = None
        return None


def _decision_filter_features(latest_features: dict, quote: dict, ml_prob: float, final_score: float) -> dict:
    option_ltp = _safe_float(quote.get("price") or quote.get("ltp") or quote.get("last_price"))
    spread = None
    bid = _safe_float(quote.get("bid"))
    ask = _safe_float(quote.get("ask"))
    if bid and ask and ask >= bid:
        spread = ask - bid
    return {
        "ml_prob": ml_prob,
        "model_score": final_score,
        "option_ltp": option_ltp,
        "index_price": _safe_float(latest_features.get("close")),
        "spread_pct": spread / option_ltp if option_ltp and option_ltp > 0 and spread is not None else None,
        "imbalance": _safe_float(quote.get("imbalance")),
        "oi": _safe_float(quote.get("oi")),
        "volume": _safe_float(quote.get("volume")),
        "dte": _safe_float(latest_features.get("days_to_expiry")),
        "is_0dte": _safe_float(latest_features.get("is_0dte")),
        "minutes_since_open": _safe_float(latest_features.get("minutes_since_open")),
        "session_progress": _safe_float(latest_features.get("session_progress")),
        "vwap_dist": _safe_float(latest_features.get("vwap_dist")),
        "vwap_slope_5": _safe_float(latest_features.get("vwap_slope_5")),
        "nearest_support_dist": _safe_float(latest_features.get("nearest_support_dist")),
        "nearest_resistance_dist": _safe_float(latest_features.get("nearest_resistance_dist")),
        "effort_result_ratio": _safe_float(latest_features.get("effort_result_ratio")),
        "absorption_score": _safe_float(latest_features.get("absorption_score")),
        "net_directional_power": _safe_float(latest_features.get("net_directional_power")),
        "theta_pressure_intraday": _safe_float(latest_features.get("theta_pressure_intraday")),
    }


def _apply_decision_filter(latest_features: dict, quote: dict, ml_prob: float, final_score: float) -> tuple[float, float | None]:
    loaded = _load_decision_filter()
    if not loaded:
        return final_score, None
    try:
        model = loaded["model"] if isinstance(loaded, dict) else loaded
        feature_names = loaded.get("features") if isinstance(loaded, dict) else None
        feature_names = feature_names or list(_decision_filter_features(latest_features, quote, ml_prob, final_score).keys())
        row = _decision_filter_features(latest_features, quote, ml_prob, final_score)
        X = pd.DataFrame([{name: _safe_float(row.get(name), 0.0) for name in feature_names}])
        accept_prob = float(model.predict_proba(X)[0, 1])
        adjusted = max(0.0, min(1.0, (0.85 * final_score) + (0.15 * accept_prob)))
        return adjusted, accept_prob
    except Exception as exc:
        _record_system_error("learning.decision_filter_score", str(exc))
        return final_score, None


def _seed_learning_guidelines():
    try:
        for key, value in DEFAULT_LEARNING_GUIDELINES.items():
            execute_sql(
                """
                INSERT INTO learning_guidelines (key, value, updated_by)
                VALUES (:key, CAST(:value AS jsonb), 'system')
                ON CONFLICT (key) DO NOTHING
                """,
                {"key": key, "value": json.dumps(value)},
            )
    except Exception as exc:
        _record_system_error("learning.guideline_seed", str(exc))


def _capture_live_snapshot(trade: dict, latest_features: dict | None = None, raw_quote: dict | None = None, mode: str = "test") -> int | None:
    """Persist a point-in-time feature snapshot before any decision/outcome."""
    latest_features = latest_features or {}
    raw_quote = raw_quote or {}
    bid = _safe_float(raw_quote.get("bid"))
    ask = _safe_float(raw_quote.get("ask"))
    bid_qty = raw_quote.get("bid_qty")
    ask_qty = raw_quote.get("ask_qty")
    spread = (ask - bid) if bid and ask and ask >= bid else None
    imbalance = None
    try:
        bq = float(bid_qty or 0)
        aq = float(ask_qty or 0)
        imbalance = (bq - aq) / (bq + aq) if (bq + aq) > 0 else None
    except Exception:
        pass

    try:
        params = {
            "symbol": trade.get("symbol"),
            "direction": trade.get("direction"),
            "strategy": trade.get("strategy"),
            "mode": mode,
            "index_price": _safe_float(trade.get("index_price")),
            "option_ltp": _safe_float(trade.get("entry_premium")),
            "bid": bid,
            "ask": ask,
            "bid_qty": int(bid_qty) if bid_qty not in (None, "") else None,
            "ask_qty": int(ask_qty) if ask_qty not in (None, "") else None,
            "oi": int(raw_quote.get("oi")) if raw_quote.get("oi") not in (None, "") else None,
            "volume": int(raw_quote.get("volume")) if raw_quote.get("volume") not in (None, "") else None,
            "spread": spread,
            "imbalance": imbalance,
            "ml_prob": _safe_float(trade.get("ml_prob")),
            "final_score": _safe_float(trade.get("final_score")),
            "regime": trade.get("regime"),
            "features": json.dumps(_json_sanitize(latest_features), default=_json_default, allow_nan=False),
            "raw_quote": json.dumps(_json_sanitize(raw_quote), default=_json_default, allow_nan=False),
        }
        with get_engine().begin() as conn:
            result = conn.execute(text("""
                INSERT INTO live_feature_snapshots (
                    symbol, direction, strategy, mode, index_price, option_ltp,
                    bid, ask, bid_qty, ask_qty, oi, volume, spread, imbalance,
                    ml_prob, final_score, regime, features, raw_quote
                )
                VALUES (
                    :symbol, :direction, :strategy, :mode, :index_price, :option_ltp,
                    :bid, :ask, :bid_qty, :ask_qty, :oi, :volume, :spread, :imbalance,
                    :ml_prob, :final_score, :regime, CAST(:features AS jsonb), CAST(:raw_quote AS jsonb)
                )
                RETURNING snapshot_id
            """), params)
            row = result.fetchone()
        return int(row[0]) if row else None
    except Exception as exc:
        _record_system_error("learning.live_snapshot", str(exc), context={"symbol": trade.get("symbol")})
        return None


def _log_trade_decision(action: str, trade: dict, mode: str = "test", reason_tag: str = "", note: str = "", trade_id=None):
    try:
        execute_sql(
            """
            INSERT INTO trade_decision_log (
                snapshot_id, trade_id, symbol, direction, strategy, mode,
                manual_action, reason_tag, operator_note, model_score, ml_prob, metadata
            )
            VALUES (
                :snapshot_id, :trade_id, :symbol, :direction, :strategy, :mode,
                :manual_action, :reason_tag, :operator_note, :model_score, :ml_prob, CAST(:metadata AS jsonb)
            )
            """,
            {
                "snapshot_id": trade.get("snapshot_id"),
                "trade_id": trade_id or trade.get("id"),
                "symbol": trade.get("symbol"),
                "direction": trade.get("direction"),
                "strategy": trade.get("strategy"),
                "mode": mode,
                "manual_action": action,
                "reason_tag": reason_tag,
                "operator_note": note,
                "model_score": _safe_float(trade.get("final_score")),
                "ml_prob": _safe_float(trade.get("ml_prob")),
                "metadata": json.dumps(trade, default=_json_default),
            },
        )
    except Exception as exc:
        _record_system_error("learning.decision_log", str(exc), context={"symbol": trade.get("symbol"), "action": action})


def _persist_journey_point(pos: dict, live_price: float, nifty_price: float = 0.0, quote: dict | None = None):
    try:
        quote = quote or {}
        ep = _safe_float(pos.get("entry_premium"), 0) or 0
        pnl_pct = ((live_price - ep) / ep) if ep > 0 else None
        max_profit_pct = (((pos.get("max_premium") or ep) - ep) / ep) if ep > 0 else None
        drawdown_pct = ((live_price - (pos.get("max_premium") or ep)) / ep) if ep > 0 else None
        bid = _safe_float(quote.get("bid"))
        ask = _safe_float(quote.get("ask"))
        spread = (ask - bid) if bid and ask and ask >= bid else None
        imbalance = None
        try:
            bq = float(quote.get("bid_qty") or 0)
            aq = float(quote.get("ask_qty") or 0)
            imbalance = (bq - aq) / (bq + aq) if (bq + aq) > 0 else None
        except Exception:
            pass
        execute_sql(
            """
            INSERT INTO trade_journey_points (
                trade_id, symbol, mode, option_price, index_price, pnl_pct,
                sl, target, max_profit_pct, drawdown_pct, oi, spread, imbalance, net_power, raw
            )
            VALUES (
                :trade_id, :symbol, :mode, :option_price, :index_price, :pnl_pct,
                :sl, :target, :max_profit_pct, :drawdown_pct, :oi, :spread, :imbalance, :net_power, CAST(:raw AS jsonb)
            )
            """,
            {
                "trade_id": pos.get("id"),
                "symbol": pos.get("symbol"),
                "mode": pos.get("mode", "test"),
                "option_price": live_price,
                "index_price": nifty_price,
                "pnl_pct": pnl_pct,
                "sl": _safe_float(pos.get("sl")),
                "target": _safe_float(pos.get("target")),
                "max_profit_pct": max_profit_pct,
                "drawdown_pct": drawdown_pct,
                "oi": int(quote.get("oi")) if quote.get("oi") not in (None, "") else None,
                "spread": spread,
                "imbalance": imbalance,
                "net_power": None,
                "raw": json.dumps({**pos, "quote": quote}, default=_json_default),
            },
        )
    except Exception as exc:
        _record_system_error("learning.journey_point", str(exc), context={"trade_id": pos.get("id"), "symbol": pos.get("symbol")})


def _update_position_price(pos: dict, live_prem: float):
    """
    Update a single open position with a new live premium.
    Handles: current premium, trailing SL, unrealised P&L, auto-exit on SL/target.
    """
    if pos["status"] != "OPEN":
        return

    ep = pos["entry_premium"]
    pos["current_premium"] = round(live_prem, 2)
    pos["unrealised_pnl"] = round((live_prem - ep) * pos["lot_size"] - COMMISSION, 2)

    # --- Trailing SL logic ---
    # Ensure fields exist (backwards compat with old positions)
    if "max_premium" not in pos:
        pos["max_premium"] = ep
    if "trailing_active" not in pos:
        pos["trailing_active"] = False
    if "initial_sl" not in pos:
        pos["initial_sl"] = pos["sl"]
    if "breakeven_locked" not in pos:
        pos["breakeven_locked"] = False
    if "first_profit_time" not in pos:
        pos["first_profit_time"] = None
    # Stagnation tracking: ISO timestamp of when max_premium was last set
    if "peak_time" not in pos:
        pos["peak_time"] = pos.get("entry_time_dt") or datetime.now().isoformat()

    now = datetime.now()

    # Update max premium seen + reset peak-staleness timer
    if live_prem > pos["max_premium"]:
        pos["max_premium"] = round(live_prem, 2)
        pos["peak_time"] = now.isoformat()

    current_profit_pct = (live_prem - ep) / ep

    # --- Breakeven protection ---
    # Track when trade first goes into profit (≥ BREAKEVEN_MIN_PROFIT)
    if current_profit_pct >= BREAKEVEN_MIN_PROFIT and pos["first_profit_time"] is None:
        pos["first_profit_time"] = now.isoformat()

    # After BREAKEVEN_AFTER_MIN minutes in profit, lock SL at entry (worst case: scratch trade)
    if (not pos["breakeven_locked"]
            and pos["first_profit_time"] is not None
            and current_profit_pct >= 0):   # still in profit when timer fires
        try:
            first_profit_dt = datetime.fromisoformat(pos["first_profit_time"])
            mins_in_profit = (now - first_profit_dt).total_seconds() / 60
            if mins_in_profit >= BREAKEVEN_AFTER_MIN:
                be_sl = round(ep * 1.001, 2)  # entry + tiny buffer for slippage
                if be_sl > pos["sl"]:
                    pos["sl"] = be_sl
                    pos["breakeven_locked"] = True
                    logger.info(f"BE LOCK {pos['symbol']}: SL moved to ₹{be_sl} (entry+0.1%) after {mins_in_profit:.1f}min in profit")
        except Exception:
            pass

    # Activate trailing once profit exceeds threshold
    profit_pct = (pos["max_premium"] - ep) / ep
    if profit_pct >= TRAIL_ACTIVATE_PCT:
        pos["trailing_active"] = True

    # ── Tiered retention (unified with backtest 2026-04-16) ──────────────
    # Base retention by peak gain + stagnation boost when peak stops advancing.
    # Replaces the flat TRAIL_FACTOR=0.50 which was giving back too much
    # profit on +35%+ winners.
    if pos["trailing_active"]:
        max_profit = pos["max_premium"] - ep
        gain_pct = max_profit / ep if ep > 0 else 0

        # Base tier
        if gain_pct >= 0.50:                  # monster winner
            retention = 0.80
        elif gain_pct >= 0.35:                # big winner
            retention = 0.70
        elif gain_pct >= 0.25:                # solid winner
            retention = 0.60
        elif gain_pct >= 0.20:                # normal trail
            retention = 0.55
        elif gain_pct >= 0.12:
            retention = 0.45
        else:
            retention = 0.35

        # Stagnation boost — peak hasn't advanced in N minutes
        if gain_pct >= 0.15:
            try:
                peak_dt = datetime.fromisoformat(pos["peak_time"])
                mins_since_peak = (now - peak_dt).total_seconds() / 60
                if mins_since_peak >= 20:
                    retention = min(0.90, retention + 0.20)
                elif mins_since_peak >= 10:
                    retention = min(0.85, retention + 0.12)
                elif mins_since_peak >= 5:
                    retention = min(0.80, retention + 0.06)
            except Exception:
                pass

        trail_sl = round(ep + max_profit * retention, 2)
        # SL can only move up, never down
        if trail_sl > pos["sl"]:
            pos["sl"] = trail_sl

    # --- Auto-exit checks ---
    if live_prem <= pos["sl"]:
        pnl = round((live_prem - ep) * pos["lot_size"] - COMMISSION, 2)
        pos.update({
            "status": "CLOSED",
            "exit_time": datetime.now().strftime("%H:%M:%S"),
            "exit_premium": round(live_prem, 2),
            "realised_pnl": pnl,
            "unrealised_pnl": 0.0,
            "exit_reason": "TRAILING_SL" if pos["trailing_active"] else "SL_HIT",
        })
        logger.info(f"PAPER AUTO-EXIT {pos['exit_reason']}: {pos['symbol']} @ ₹{live_prem} | SL was ₹{pos['sl']} | PnL=₹{pnl}")
        _persist_closed_trade(pos)
    elif live_prem >= pos["target"]:
        pnl = round((live_prem - ep) * pos["lot_size"] - COMMISSION, 2)
        pos.update({
            "status": "CLOSED",
            "exit_time": datetime.now().strftime("%H:%M:%S"),
            "exit_premium": round(live_prem, 2),
            "realised_pnl": pnl,
            "unrealised_pnl": 0.0,
            "exit_reason": "TARGET_HIT",
        })
        logger.info(f"PAPER AUTO-EXIT TGT: {pos['symbol']} @ ₹{live_prem} | PnL=₹{pnl}")
        _persist_closed_trade(pos)


def _tick_monitor_loop():
    """
    Background thread: reads /tmp/td_live_prices.json every second
    and updates all open paper positions with trailing SL + auto-exit.
    Runs only during market hours.
    """
    logger.info("Tick monitor thread started.")
    while True:
        try:
            # Only run during ~9:00-15:35 IST
            now = datetime.now()
            if not (9 <= now.hour < 16):
                time.sleep(30)
                continue

            with positions_lock:
                all_positions = list(paper_positions_by_mode.get("test", [])) + list(paper_positions_by_mode.get("live", []))
            open_positions = [p for p in all_positions if p["status"] == "OPEN"]
            if not open_positions:
                time.sleep(1)
                continue

            # Read tick cache
            cache = {}
            try:
                mtime = os.path.getmtime(LIVE_CACHE_FILE)
                if time.time() - mtime <= 30:
                    cache = json.loads(Path(LIVE_CACHE_FILE).read_text())
            except Exception:
                pass

            for pos in open_positions:
                sym = pos["symbol"]
                live_price = None

                # 1. Try tick cache (WebSocket, most real-time)
                if sym in cache and cache[sym].get("price", 0) > 0:
                    ts_str = cache[sym].get("ts", "")
                    try:
                        ts_age = (datetime.now() - datetime.fromisoformat(ts_str)).total_seconds()
                    except Exception:
                        ts_age = 0
                    if ts_age < 120:  # only use if not stale
                        # Use BID price for exit/SL monitoring — we receive the bid when selling
                        bid = float(cache[sym].get("bid", 0) or 0)
                        ltp = float(cache[sym]["price"])
                        live_price = bid if bid > 0 else ltp

                # 2. Dhan LTP snapshot fallback for Dhan-only mode.
                if live_price is None and os.getenv("TRADE_MODE", "paper").lower() == "dhan":
                    last_dhan = _tick_monitor_rest_ts.get(f"dhan:{sym}", 0)
                    if time.time() - last_dhan >= 2:
                        try:
                            quote = _get_dhan_quote_snapshot(sym)
                            bid = _safe_float(quote.get("bid"))
                            ltp = _safe_float(quote.get("price") or quote.get("ltp") or quote.get("last_price"))
                            live_price = bid if bid and bid > 0 else ltp
                            if quote:
                                cache[sym] = {**cache.get(sym, {}), **_quote_to_live_cache_row(quote), **quote}
                            _tick_monitor_rest_ts[f"dhan:{sym}"] = time.time()
                        except Exception:
                            pass

                # 3. Optional TrueData fallback for legacy mode (rate-limited to once per 60s per symbol)
                if live_price is None and _use_truedata():
                    last_rest = _tick_monitor_rest_ts.get(sym, 0)
                    if time.time() - last_rest >= 60:
                        try:
                            from data.truedata_adapter import TrueDataAdapter as _TDA
                            _td_fallback = _TDA()
                            bars = _td_fallback.fetch_last_n_bars(sym, n=1, interval="1min")
                            if not bars.empty:
                                live_price = float(bars.iloc[-1]["close"])
                                _tick_monitor_rest_ts[sym] = time.time()
                        except Exception:
                            pass

                if live_price is not None:
                    _update_position_price(pos, live_price)

                # --- Journey tracking: record every 5s ---
                if live_price is not None and pos["status"] == "OPEN":
                    journey = pos.setdefault("journey", [])
                    last_ts = journey[-1]["ts"] if journey else None
                    nifty_price = float(cache.get("NIFTY-I", {}).get("price", 0) or 0)
                    now_ts = datetime.now().isoformat()
                    if last_ts is None or (datetime.now() - datetime.fromisoformat(last_ts)).total_seconds() >= 5:
                        quote_row = cache.get(sym, {}) or {}
                        journey.append({
                            "ts": now_ts,
                            "option_price": round(live_price, 2),
                            "nifty_price": round(nifty_price, 2),
                            "sl": round(pos["sl"], 2),
                            "unrealised_pnl": pos.get("unrealised_pnl", 0),
                            "oi": quote_row.get("oi"),
                            "bid": quote_row.get("bid"),
                            "ask": quote_row.get("ask"),
                            "bid_qty": quote_row.get("bid_qty"),
                            "ask_qty": quote_row.get("ask_qty"),
                        })
                        _persist_journey_point(pos, live_price, nifty_price, quote_row)
                        # Cap at 500 points (~40 min at 5s interval) to avoid unbounded memory
                        if len(journey) > 500:
                            journey.pop(0)

                # --- Regime-aware SL tightening + adverse-move early exit ---
                # Tightened 2026-04-08 after the ₹-7,031 NIFTY26041324000PE trade:
                # the old 0.3% threshold (~72pts on NIFTY=24000) triggered AT the
                # moment of exit — too late to help. Now has three tiers:
                #
                #   Tier 1: NIFTY moved >0.10% against us → log warning, no action
                #   Tier 2: NIFTY moved >0.20% against us → tighten SL to entry+2%
                #           (locks a tiny profit if we had any; otherwise caps loss)
                #   Tier 3: NIFTY moved >0.30% against us AND option is underwater
                #           → HARD EXIT at live_price (don't wait for SL hit)
                #
                # Runs every 10s (down from 30s) so fast reversals get caught.
                if live_price is not None and pos["status"] == "OPEN":
                    try:
                        last_check = datetime.fromisoformat(pos.get("last_regime_check", "2000-01-01"))
                        if (datetime.now() - last_check).total_seconds() >= REGIME_CHECK_INTERVAL:
                            pos["last_regime_check"] = datetime.now().isoformat()
                            nifty_bid = float(cache.get("NIFTY-I", {}).get("bid", 0) or
                                              cache.get("NIFTY-I", {}).get("price", 0) or 0)
                            if nifty_bid > 0 and pos.get("index_price", 0) > 0:
                                nifty_move_pct = (nifty_bid - pos["index_price"]) / pos["index_price"]
                                direction = pos["direction"]
                                # Sign adverse = move is AGAINST our direction (+ve for CALL
                                # means bearish move, for PUT means bullish move)
                                adverse = -nifty_move_pct if direction == "CALL" else nifty_move_pct
                                entry_prem = pos.get("entry_premium", 0) or 0

                                if adverse >= 0.0030 and entry_prem > 0 and live_price < entry_prem:
                                    # Tier 3: HARD EXIT. NIFTY moved 0.3% against us and
                                    # the option is already in loss. Don't wait for SL.
                                    logger.warning(
                                        f"REGIME EXIT {pos['symbol']}: NIFTY moved {nifty_move_pct:+.2%} "
                                        f"against {direction}, option underwater "
                                        f"(₹{live_price} < entry ₹{entry_prem}). Closing now."
                                    )
                                    pos["status"] = "CLOSED"
                                    pos["exit_time"] = datetime.now().strftime("%H:%M:%S")
                                    pos["exit_premium"] = live_price
                                    pos["exit_reason"] = "REGIME_EXIT"
                                    lot = pos.get("lot_size", 65)
                                    pos["realised_pnl"] = round((live_price - entry_prem) * lot, 2)
                                    pos["unrealised_pnl"] = 0.0
                                    _persist_closed_trade(pos)
                                elif adverse >= 0.0020 and live_price > pos["sl"]:
                                    # Tier 2: Tighten SL toward entry+2%. Locks a tiny
                                    # profit or caps loss at ~entry.
                                    target_sl = round(entry_prem * 1.02, 2) if entry_prem > 0 else pos["sl"]
                                    # Don't tighten above current live price (would insta-exit)
                                    safe_sl = min(target_sl, round(live_price * 0.98, 2))
                                    if safe_sl > pos["sl"]:
                                        pos["sl"] = safe_sl
                                        logger.info(
                                            f"REGIME TIGHTEN {pos['symbol']}: SL→₹{safe_sl} "
                                            f"(NIFTY moved {nifty_move_pct:+.2%} against {direction})"
                                        )
                                elif adverse >= 0.0010:
                                    # Tier 1: Just log. Don't touch SL yet — small adverse
                                    # moves often mean-revert within a minute.
                                    logger.info(
                                        f"REGIME WATCH {pos['symbol']}: NIFTY moved {nifty_move_pct:+.2%} "
                                        f"against {direction}, live=₹{live_price} sl=₹{pos['sl']}"
                                    )
                    except Exception as _e:
                        logger.debug(f"regime check failed: {_e}")

        except Exception as e:
            logger.error(f"Tick monitor error: {e}")
        time.sleep(1)


def _ensure_tick_monitor():
    """Start the tick monitor thread if not already running."""
    global _tick_monitor_thread
    if _tick_monitor_thread is None or not _tick_monitor_thread.is_alive():
        _tick_monitor_thread = threading.Thread(target=_tick_monitor_loop, daemon=True, name="tick_monitor")
        _tick_monitor_thread.start()


def _dhan_quote_symbols() -> list[str]:
    symbols = {"NIFTY-I"}
    for pos in paper_positions_by_mode.get("test", []) + paper_positions_by_mode.get("live", []):
        if pos.get("status") == "OPEN" and pos.get("symbol"):
            symbols.add(pos["symbol"])
    for suggestion in state.get("trade_suggestions", []):
        if suggestion.get("symbol"):
            symbols.add(suggestion["symbol"])
    return sorted(symbols)


_dhan_quote_failures = 0
def _dhan_quote_loop():
    """Dhan-only live quote poller: writes the same cache shape as TrueData collector."""
    global _dhan_quote_failures
    logger.info("Dhan quote poller thread started.")
    while True:
        try:
            if os.getenv("TRADE_MODE", "paper").lower() != "dhan":
                time.sleep(5)
                continue
            now = datetime.now()
            if now.weekday() >= 5 or not (9 <= now.hour < 16):
                time.sleep(30)
                continue

            adapter = getattr(order_manager, "adapter", None)
            if not adapter or getattr(adapter, "broker_name", "") != "Dhan":
                time.sleep(5)
                continue

            symbols = _dhan_quote_symbols()
            quotes = adapter.get_quotes(symbols) if hasattr(adapter, "get_quotes") else {}
            if quotes and quotes.get("NIFTY-I", {}).get("price"):
                _dhan_quote_failures = 0
                state["dhan_healthy"] = True
                now_ts = time.time()
                cache = {}
                try:
                    mtime = os.path.getmtime(LIVE_CACHE_FILE)
                    if now_ts - mtime < 30:
                        cache = json.loads(Path(LIVE_CACHE_FILE).read_text())
                except Exception:
                    cache = {}

                for symbol, quote in quotes.items():
                    row = {**_quote_to_live_cache_row(quote), **quote}
                    cache[symbol] = row
                    _dhan_quote_cache[symbol] = quote
                    _dhan_quote_ts[symbol] = now_ts
                    if symbol == "NIFTY-I" and row.get("price"):
                        state["last_price"] = _safe_float(row.get("price"), state.get("last_price", 0))
                        state["last_price_source"] = "dhan_quote_poller"
                        state["last_price_ts"] = row.get("ts")

                tmp = Path(LIVE_CACHE_FILE).with_suffix(".tmp")
                tmp.write_text(json.dumps(cache, default=_json_default))
                tmp.replace(LIVE_CACHE_FILE)
            else:
                _dhan_quote_failures += 1
                state["dhan_healthy"] = False
                if _dhan_quote_failures == 5:
                    logger.warning(f"Dhan quote poller: {_dhan_quote_failures} consecutive empty responses, re-authenticating...")
                    try:
                        adapter.authenticate()
                    except Exception:
                        pass
                elif _dhan_quote_failures >= 15:
                    logger.error(f"Dhan quote poller: {_dhan_quote_failures} consecutive failures — price may be stale")
        except Exception as exc:
            _dhan_quote_failures += 1
            state["dhan_healthy"] = False
            _record_system_error("dhan.quote_poller", str(exc), context={"symbols": _dhan_quote_symbols()})
            time.sleep(3)
        time.sleep(1.1)


def _ensure_dhan_quote_poller():
    global _dhan_quote_thread
    if os.getenv("TRADE_MODE", "paper").lower() != "dhan":
        return
    if _dhan_quote_thread is None or not _dhan_quote_thread.is_alive():
        _dhan_quote_thread = threading.Thread(target=_dhan_quote_loop, daemon=True, name="dhan_quote_poller")
        _dhan_quote_thread.start()


def _cache_prices_are_fresh(max_age_secs: int = 90) -> bool:
    """
    Return True if the tick cache is healthy.
    Three states:
      - File old (>30s)  → False (no collector running)
      - File fresh, cache empty → True (collector just started, give it grace period)
      - File fresh, cache has entries but all stale (>max_age_secs) → False (WebSocket stalled)
      - File fresh, cache has a recent entry → True (healthy)
    """
    try:
        mtime = os.path.getmtime(LIVE_CACHE_FILE)
        if time.time() - mtime >= 30:
            return False  # file itself is old — no process writing it
        cache = json.loads(Path(LIVE_CACHE_FILE).read_text())
        if not cache:
            # Empty cache + fresh file = collector just started and hasn't received ticks yet.
            # Give it up to 120s grace period before declaring it stalled.
            return True
        now_ts = datetime.now()
        for sym_data in cache.values():
            try:
                ts = datetime.fromisoformat(sym_data.get("ts", ""))
                if (now_ts - ts).total_seconds() < max_age_secs:
                    return True
            except Exception:
                pass
    except Exception:
        pass
    return False


def _kill_stalled_collector():
    """Kill any running collect_ticks.py process (stalled or otherwise)."""
    try:
        import subprocess as sp
        sp.run(["pkill", "-f", "collect_ticks.py"], capture_output=True)
        time.sleep(1)
    except Exception:
        pass


def _ensure_collector():
    """Auto-start collect_ticks.py if it's market hours and not delivering fresh prices."""
    global _collector_process
    import subprocess

    now = datetime.now()
    # Only auto-start during market hours (9:00 - 15:35 IST, weekdays)
    if now.weekday() >= 5 or not (9 <= now.hour < 16):
        return
    if not _use_truedata():
        _ensure_dhan_quote_poller()
        return
    from config.settings import TRUEDATA_PASSWORD, TRUEDATA_USER
    if not TRUEDATA_USER or not TRUEDATA_PASSWORD:
        return

    # Price freshness is the single source of truth — check it first.
    # A process can be "running" but have a stalled WebSocket writing stale prices.
    if _cache_prices_are_fresh():
        return  # collector is alive and delivering real ticks

    # Prices are stale — kill whatever is running and restart fresh
    logger.warning("Tick cache prices are stale. Killing any existing collector and restarting.")
    _kill_stalled_collector()
    _collector_process = None

    # Start collector
    project_root = Path(__file__).resolve().parent.parent
    collector_script = project_root / "scripts" / "collect_ticks.py"
    python_bin = _project_python_bin(project_root)
    if collector_script.exists() and Path(python_bin).exists():
        logger.info("Auto-starting collect_ticks.py for live tick data...")
        _collector_process = subprocess.Popen(
            [python_bin, str(collector_script)],
            cwd=str(project_root),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        logger.info(f"collect_ticks.py started (PID={_collector_process.pid})")


@app.route("/api/paper/enter", methods=["POST"])
def api_paper_enter():
    """Enter a paper trade from a suggestion."""
    body = request.get_json(force=True)
    trade_mode = body.get("mode", "test")
    with positions_lock:
        positions = _get_mode_positions(trade_mode)
    symbol = body.get("symbol")
    direction = body.get("direction")
    strategy = body.get("strategy")
    entry_premium = body.get("entry_premium")
    expiry = body.get("expiry")
    ml_prob = body.get("ml_prob", 0.5)
    final_score = body.get("final_score", 0.5)
    index_price = body.get("index_price", state.get("last_price", 0))

    if not symbol or not direction:
        return jsonify({"error": "symbol and direction required"}), 400

    # If no premium provided, try multiple resolution strategies
    if not entry_premium:
        # 1. Try DB candle — only if fresh (< 5 minutes old); stale prices cause instant SL hits
        try:
            row = read_sql(
                "SELECT close, timestamp FROM minute_candles WHERE symbol = :sym ORDER BY timestamp DESC LIMIT 1",
                {"sym": symbol}
            )
            if not row.empty:
                candle_age = (pd.Timestamp.now(tz="UTC") - pd.to_datetime(row.iloc[0]["timestamp"], utc=True)).total_seconds()
                if candle_age < 300:
                    entry_premium = float(row.iloc[0]["close"])
        except Exception:
            pass

    if not entry_premium and _use_truedata():
        # 2. Try TrueData REST for last 1 bar of the option
        try:
            from data.truedata_adapter import TrueDataAdapter
            td = TrueDataAdapter()
            if td.authenticate():
                bars = td.fetch_last_n_bars(symbol, n=1, interval="1min")
                if bars is not None and not bars.empty:
                    entry_premium = float(bars.iloc[-1]["close"])
        except Exception:
            pass

    if not entry_premium and _use_dhan():
        # 3. Try Dhan historical API for today's latest 1-minute candle.
        try:
            from scripts.dhan_download_history import fetch_intraday, preset_for_symbol
            from database.db import upsert_candles as _upsert_dhan

            today = date.today()
            start_dt = datetime(today.year, today.month, today.day, 9, 15, 0)
            bars = fetch_intraday(preset_for_symbol(symbol), start_dt, datetime.now())
            if bars is not None and not bars.empty:
                _upsert_dhan(bars)
                entry_premium = float(bars.iloc[-1]["close"])
        except Exception:
            pass

    if not entry_premium:
        # 4. Estimate from index price: use intrinsic + time value heuristic
        # ATM option ~0.5% of index, OTM decays by ~20% per 50pt distance
        try:
            idx = float(index_price) if index_price else state.get("last_price", 0)
            if idx > 0:
                # Extract strike from symbol (last numeric segment before CE/PE)
                import re
                m = re.search(r'(\d{4,6})(CE|PE)$', symbol)
                if m:
                    strike = int(m.group(1))
                    opt_type = m.group(2)
                    intrinsic = max(0, (idx - strike) if opt_type == "CE" else (strike - idx))
                    otm_dist = abs(idx - strike)
                    time_val = max(10, idx * 0.003 * (1 - otm_dist / (idx * 0.05)))
                    entry_premium = round(intrinsic + time_val, 1)
        except Exception:
            pass

    if not entry_premium or entry_premium <= 0:
        return jsonify({"error": "Could not determine entry premium — no DB candle, no live data, and strike parse failed"}), 400

    ep = round(float(entry_premium), 2)
    # Dynamic SL/target: use values from suggestion if provided, else derive from score
    sl_pct = body.get("sl_pct") or (
        0.15 if final_score >= 0.75 else
        0.15 if final_score >= 0.65 else
        0.12
    )
    target_pct = body.get("target_pct") or (
        0.70 if final_score >= 0.75 else
        0.55 if final_score >= 0.65 else
        0.40
    )
    initial_sl = round(ep * (1 - sl_pct), 2)
    lots = _lots_for_score(final_score)
    position = {
        "id": int(datetime.now().timestamp() * 1000),
        "entry_time": datetime.now().strftime("%H:%M:%S"),
        "symbol": symbol,
        "direction": direction,
        "strategy": strategy or "",
        "entry_premium": ep,
        "sl": initial_sl,
        "initial_sl": initial_sl,
        "target": round(ep * (1 + target_pct), 2),
        "max_premium": ep,       # tracks highest premium seen (for trailing SL)
        "trailing_active": False,  # becomes True once profit > TRAIL_ACTIVATE_PCT
        "lot_size": LOT_SIZE * lots,
        "ml_prob": ml_prob,
        "final_score": final_score,
        "index_price": index_price,
        "expiry": expiry or "",
        "status": "OPEN",
        "current_premium": ep,
        "unrealised_pnl": 0.0,
        "exit_time": None,
        "exit_premium": None,
        "realised_pnl": None,
        "exit_reason": None,
        "snapshot_id": body.get("snapshot_id"),
        "journey": [],
    }
    position["mode"] = trade_mode
    with positions_lock:
        positions.append(position)
    _log_trade_decision("ACCEPT", {**body, **position}, mode=trade_mode, reason_tag=body.get("reason_tag", ""), note=body.get("operator_note", ""), trade_id=position["id"])
    logger.info(f"PAPER ENTER [{trade_mode}]: {direction} {symbol} @ ₹{ep} | SL={position['sl']} TGT={position['target']} | {lots} lot(s) (score={final_score:.3f})")

    # Ensure tick monitor and data collector are running
    _ensure_tick_monitor()
    _ensure_dhan_quote_poller()
    _ensure_collector()

    return jsonify(position)


@app.route("/api/paper/exit", methods=["POST"])
def api_paper_exit():
    """Manually exit an open paper position."""
    body = request.get_json(force=True)
    trade_mode = body.get("mode", "test")
    with positions_lock:
        positions = _get_mode_positions(trade_mode)
    pos_id = body.get("id")
    pos = next((p for p in positions if p["id"] == pos_id and p["status"] == "OPEN"), None)
    if not pos:
        return jsonify({"error": "Position not found or already closed"}), 404

    exit_premium = pos["current_premium"]
    pnl = round((exit_premium - pos["entry_premium"]) * pos["lot_size"] - COMMISSION, 2)
    pos.update({
        "status": "CLOSED",
        "exit_time": datetime.now().strftime("%H:%M:%S"),
        "exit_premium": round(exit_premium, 2),
        "realised_pnl": pnl,
        "unrealised_pnl": 0.0,
        "exit_reason": "MANUAL",
    })
    _log_trade_decision("EXIT", pos, mode=trade_mode, reason_tag="manual_exit", trade_id=pos.get("id"))
    logger.info(f"PAPER EXIT (manual): {pos['symbol']} @ ₹{exit_premium} | PnL=₹{pnl}")
    _persist_closed_trade(pos)
    return jsonify(pos)


@app.route("/api/learning/decision", methods=["POST"])
def api_learning_decision():
    """Persist a lightweight manual learning decision for a suggestion."""
    body = request.get_json(force=True)
    action = str(body.get("action") or "").upper()
    if action not in {"REJECT", "WATCH", "ACCEPT"}:
        return jsonify({"error": "action must be REJECT, WATCH, or ACCEPT"}), 400
    trade = body.get("trade") or body
    mode = body.get("mode", "test")
    _log_trade_decision(
        action,
        trade,
        mode=mode,
        reason_tag=body.get("reason_tag", ""),
        note=body.get("operator_note", ""),
        trade_id=body.get("trade_id"),
    )
    return jsonify({"ok": True, "action": action})


@app.route("/api/learning/guidelines", methods=["GET", "POST"])
def api_learning_guidelines():
    """Read/update persistent learning guidelines."""
    _seed_learning_guidelines()
    if request.method == "POST":
        body = request.get_json(force=True)
        key = body.get("key")
        if not key:
            return jsonify({"error": "key required"}), 400
        execute_sql(
            """
            INSERT INTO learning_guidelines (key, value, updated_at, updated_by)
            VALUES (:key, CAST(:value AS jsonb), NOW(), 'dashboard')
            ON CONFLICT (key) DO UPDATE SET
                value = EXCLUDED.value,
                updated_at = NOW(),
                updated_by = 'dashboard'
            """,
            {"key": key, "value": json.dumps(body.get("value"), default=_json_default)},
        )
    rows = read_sql("SELECT key, value, updated_at, updated_by FROM learning_guidelines ORDER BY key")
    if not rows.empty:
        rows["updated_at"] = rows["updated_at"].astype(str)
    return jsonify({"guidelines": rows.to_dict(orient="records")})


@app.route("/api/system/errors", methods=["GET"])
def api_system_errors():
    """Return recent structured backend errors/warnings captured in DB."""
    try:
        limit = int(request.args.get("limit", 50))
    except Exception:
        limit = 50
    limit = max(1, min(limit, 200))
    try:
        rows = read_sql(
            """
            SELECT error_id, timestamp, component, severity, message, context
            FROM system_errors
            ORDER BY timestamp DESC
            LIMIT :limit
            """,
            {"limit": limit},
        )
        if not rows.empty:
            rows["timestamp"] = rows["timestamp"].astype(str)
        return jsonify({"errors": rows.to_dict(orient="records")})
    except Exception as exc:
        return jsonify({"errors": [], "warning": str(exc)}), 200


@app.route("/api/paper/positions")
def api_paper_positions():
    """Return all paper positions with live P&L update for open ones."""
    positions = _get_mode_positions()
    current_price = state.get("last_price", 0)

    # Fetch live prices for all unique open option symbols in one pass
    open_symbols = list({p["symbol"] for p in positions if p["status"] == "OPEN"})
    live_prices: dict = {}

    # 1. Try in-memory cache file written by collect_ticks.py every ~1s
    LIVE_CACHE_FILE = "/tmp/td_live_prices.json"
    cache_age = float("inf")
    try:
        mtime = os.path.getmtime(LIVE_CACHE_FILE)
        cache_age = time.time() - mtime
        if cache_age < 30:  # cache is fresh (< 30s old)
            cache = json.loads(Path(LIVE_CACHE_FILE).read_text())
            for sym in open_symbols:
                if sym in cache and cache[sym].get("price", 0) > 0:
                    live_prices[sym] = float(cache[sym]["price"])
    except Exception:
        pass

    # 2. For symbols not found in cache, fall back to Dhan/legacy provider snapshots.
    missing = [s for s in open_symbols if s not in live_prices]
    if missing:
        if _use_dhan():
            for sym in list(missing):
                quote = _get_dhan_quote_snapshot(sym)
                bid = _safe_float(quote.get("bid"))
                ltp = _safe_float(quote.get("price") or quote.get("ltp") or quote.get("last_price"))
                price = bid if bid and bid > 0 else ltp
                if price:
                    live_prices[sym] = price
            missing = [s for s in open_symbols if s not in live_prices]

    if missing and _use_truedata():
        try:
            from data.truedata_adapter import TrueDataAdapter
            _td = TrueDataAdapter()
            if _td.authenticate():
                for sym in missing:
                    try:
                        bars = _td.fetch_last_n_bars(sym, n=1, interval="1min")
                        if bars is not None and not bars.empty:
                            live_prices[sym] = float(bars.iloc[-1]["close"])
                    except Exception:
                        pass
        except Exception:
            pass

    for pos in positions:
        if pos["status"] != "OPEN":
            continue

        # 1. Live TrueData price
        live_prem = live_prices.get(pos["symbol"])

        # 2. Fallback: DB candle
        if not live_prem:
            try:
                row = read_sql(
                    "SELECT close FROM minute_candles WHERE symbol = :sym ORDER BY timestamp DESC LIMIT 1",
                    {"sym": pos["symbol"]}
                )
                if not row.empty:
                    live_prem = float(row.iloc[0]["close"])
            except Exception:
                pass

        # 3. Last resort: delta ~0.5 estimate from index move
        if not live_prem and current_price and pos.get("index_price"):
            idx_move = current_price - pos["index_price"]
            delta = 0.5 if pos["direction"] == "CALL" else -0.5
            live_prem = max(1.0, pos["entry_premium"] + delta * idx_move)

        if live_prem:
            _update_position_price(pos, live_prem)

    total_open_pnl = sum(p["unrealised_pnl"] for p in positions if p["status"] == "OPEN")
    total_closed_pnl = sum(p["realised_pnl"] for p in positions if p["status"] == "CLOSED" and p["realised_pnl"] is not None)
    return jsonify({
        "positions": positions,
        "total_open_pnl": round(total_open_pnl, 2),
        "total_closed_pnl": round(total_closed_pnl, 2),
        "total_pnl": round(total_open_pnl + total_closed_pnl, 2),
    })


@app.route("/api/paper/journey/<int:position_id>")
def api_paper_journey(position_id):
    """Return the price journey for a specific position (open, closed this session, or historical)."""
    # Search in-memory (open + closed this session)
    all_positions = []
    for mode_positions in paper_positions_by_mode.values():
        all_positions.extend(mode_positions)
    pos = next((p for p in all_positions if p.get("id") == position_id), None)
    # Fall back to persisted closed trade history (survives Flask restarts)
    if pos is None:
        for mode_trades in _closed_trades_by_mode.values():
            pos = next((p for p in mode_trades if p.get("id") == position_id), None)
            if pos:
                break
    if pos is None:
        return jsonify({"error": "Position not found"}), 404
    return jsonify({
        "id": position_id,
        "symbol": pos["symbol"],
        "direction": pos["direction"],
        "entry_premium": pos["entry_premium"],
        "entry_time": pos["entry_time"],
        "sl": pos["sl"],
        "initial_sl": pos.get("initial_sl"),
        "target": pos["target"],
        "status": pos["status"],
        "journey": pos.get("journey", []),
    })


@app.route("/api/paper/trades")
def api_paper_trades_history():
    """Return all closed live paper trades (persisted across restarts).

    Query params:
      mode=test|live  (default: test)
      date=YYYY-MM-DD (optional, filter by entry date)
    """
    mode = request.args.get("mode", "test")
    date_filter = request.args.get("date")
    trades = list(_closed_trades_by_mode.get(mode, []))
    if date_filter:
        trades = [t for t in trades if (t.get("entry_time_dt") or "").startswith(date_filter)]
    # Newest first
    return jsonify(list(reversed(trades)))


@app.route("/api/backtest/journey/<risk>/<int:trade_idx>")
def api_backtest_journey(risk, trade_idx):
    """Return the per-minute journey for a specific backtest trade."""
    _project_root = Path(__file__).resolve().parent.parent
    path = _project_root / "backtest_results" / f"journeys_{risk}_risk.json"
    if not path.exists():
        return jsonify({"error": "No journey data — re-run the backtest to generate it"}), 404
    try:
        journeys = json.loads(path.read_text())
        journey = journeys.get(str(trade_idx))
        if journey is None:
            return jsonify({"error": f"No journey for trade index {trade_idx}"}), 404
        return jsonify({"trade_idx": trade_idx, "journey": journey})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/live/prices")
def api_live_prices():
    """Return latest live prices from tick cache, with Dhan quote fallback."""
    LIVE_CACHE_FILE = "/tmp/td_live_prices.json"
    try:
        mtime = os.path.getmtime(LIVE_CACHE_FILE)
        age = time.time() - mtime
        cache = json.loads(Path(LIVE_CACHE_FILE).read_text())
        underlying = _get_live_underlying_quote()
        if underlying.get("price"):
            cache["NIFTY-I"] = underlying
        return jsonify({"prices": cache, "age_seconds": round(age, 1), "source": "tick_cache"})
    except FileNotFoundError:
        underlying = _get_live_underlying_quote()
        prices = {"NIFTY-I": underlying} if underlying.get("price") else {}
        return jsonify({
            "prices": prices,
            "age_seconds": None,
            "source": "dhan_quote" if prices else "unavailable",
            "hint": "" if prices else "Save TrueData credentials or use Dhan quote fallback",
        })
    except Exception as e:
        underlying = _get_live_underlying_quote()
        prices = {"NIFTY-I": underlying} if underlying.get("price") else {}
        return jsonify({"prices": prices, "age_seconds": None, "source": "dhan_quote" if prices else "error", "error": str(e)})


@app.route("/api/stream")
def api_stream():
    """
    Server-Sent Events stream: pushes live prices, positions, and state every ~1s.
    The frontend opens a single EventSource connection instead of multiple HTTP polls.
    """
    from flask import Response
    global _sse_client_count

    def generate():
        global _sse_client_count
        _sse_client_count += 1
        try:
            yield "retry: 3000\n\n"
            while True:
                try:
                    # Build payload — read tick cache first so last_price is real-time
                    cache = {}
                    tick_cache_age = None
                    try:
                        mtime = os.path.getmtime(LIVE_CACHE_FILE)
                        age = time.time() - mtime
                        if age < 30:
                            cache = json.loads(Path(LIVE_CACHE_FILE).read_text())
                            tick_cache_age = round(age, 1)
                    except Exception:
                        pass

                    underlying = _get_live_underlying_quote()
                    if underlying.get("price"):
                        cache["NIFTY-I"] = underlying

                    # Use tick cache NIFTY-I price for real-time last_price (falls back to scanner value)
                    last_price = state.get("last_price", 0)
                    nifty_tick = cache.get("NIFTY-I", {})
                    if nifty_tick.get("price", 0):
                        last_price = nifty_tick["price"]

                    # Spot price: NIFTY 50 index (excludes futures basis)
                    spot_tick = cache.get("NIFTY 50", {})
                    spot_price = spot_tick.get("price", 0) or 0

                    payload = {
                        "state": {
                            "last_price": last_price,
                            "last_price_ts": state.get("last_price_ts", ""),
                            "last_price_source": state.get("last_price_source", ""),
                            "dhan_healthy": state.get("dhan_healthy", True),
                            "spot_price": spot_price,
                            "regime": state.get("regime", "UNKNOWN"),
                            "block_reason": state.get("block_reason", ""),
                            "block_detail": state.get("block_detail", ""),
                            "status": state.get("status", "idle"),
                            "last_scan": state.get("last_scan"),
                            "scan_count": state.get("scan_count", 0),
                            "trade_suggestions": state.get("trade_suggestions", []),
                            "auto_trade_enabled": state.get("auto_trade_enabled", True),
                            "allow_late_entries": state.get("allow_late_entries", allow_late_entries),
                        },
                        "positions_by_mode": paper_positions_by_mode,
                        "tick_cache": cache,
                        "tick_cache_age": tick_cache_age,
                    }

                    # Compute totals per mode
                    for m in ["test", "live"]:
                        mpos = paper_positions_by_mode.get(m, [])
                        o_pnl = sum(p["unrealised_pnl"] for p in mpos if p["status"] == "OPEN")
                        c_pnl = sum(p.get("realised_pnl", 0) or 0 for p in mpos if p["status"] == "CLOSED")
                        payload[f"total_open_pnl_{m}"] = round(o_pnl, 2)
                        payload[f"total_closed_pnl_{m}"] = round(c_pnl, 2)
                        payload[f"total_pnl_{m}"] = round(o_pnl + c_pnl, 2)

                    # Also include combined for backward compat
                    all_pos = paper_positions_by_mode.get("test", []) + paper_positions_by_mode.get("live", [])
                    open_pnl = sum(p["unrealised_pnl"] for p in all_pos if p["status"] == "OPEN")
                    closed_pnl = sum(p.get("realised_pnl", 0) or 0 for p in all_pos if p["status"] == "CLOSED")
                    payload["total_open_pnl"] = round(open_pnl, 2)
                    payload["total_closed_pnl"] = round(closed_pnl, 2)
                    payload["total_pnl"] = round(open_pnl + closed_pnl, 2)

                    yield f"data: {json.dumps(payload, default=_json_default, allow_nan=False)}\n\n"
                except GeneratorExit:
                    return
                except Exception as e:
                    _record_system_error("sse.stream", str(e), "warning")
                    yield f"data: {json.dumps({'error': 'stream error'})}\n\n"
                    time.sleep(3)
                time.sleep(1)
        except Exception as e:
            _record_system_error("sse.stream.fatal", str(e), "error")
        finally:
            _sse_client_count = max(0, _sse_client_count - 1)

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/api/paper/clear", methods=["POST"])
def api_paper_clear():
    """Clear all closed paper positions for the specified mode."""
    body = request.get_json(force=True) if request.is_json else {}
    trade_mode = body.get("mode", request.args.get("mode", "test"))
    with positions_lock:
        if trade_mode not in paper_positions_by_mode:
            trade_mode = "test"
        paper_positions_by_mode[trade_mode] = [p for p in paper_positions_by_mode[trade_mode] if p["status"] == "OPEN"]
    return jsonify({"cleared": True, "mode": trade_mode})


@app.route("/api/system/start", methods=["POST"])
def api_system_start():
    """Enable the background scanner."""
    global scanner_enabled
    scanner_enabled = True
    state["scanner_enabled"] = True
    state["status"] = "idle"
    logger.info("Scanner STARTED via API")
    return jsonify({"scanner_enabled": True})


@app.route("/api/system/stop", methods=["POST"])
def api_system_stop():
    """Disable the background scanner."""
    global scanner_enabled
    scanner_enabled = False
    state["scanner_enabled"] = False
    state["status"] = "stopped"
    logger.info("Scanner STOPPED via API")
    return jsonify({"scanner_enabled": False})


@app.route("/api/auto_trade", methods=["GET"])
def api_get_auto_trade():
    """Return current auto-trade mode."""
    return jsonify({"auto_trade_enabled": auto_trade_enabled})


@app.route("/api/auto_trade", methods=["POST"])
def api_set_auto_trade():
    """Enable or disable auto-trade mode. Body: {\"enabled\": true|false}"""
    global auto_trade_enabled
    body = request.get_json(force=True)
    auto_trade_enabled = bool(body.get("enabled", True))
    state["auto_trade_enabled"] = auto_trade_enabled
    logger.info(f"Auto-trade {'ENABLED' if auto_trade_enabled else 'DISABLED'}")
    return jsonify({"auto_trade_enabled": auto_trade_enabled})


# ── New API endpoints for Next.js dashboard ────────────────────────────────

@app.route("/api/backtest/results")
def api_backtest_results():
    """Load saved backtest CSV results for all risk profiles."""
    import glob
    _project_root = Path(__file__).resolve().parent.parent
    results = {}
    for risk in ["low", "medium", "high"]:
        path = str(_project_root / "backtest_results" / f"trades_{risk}_risk.csv")
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
                if df.empty or "pnl" not in df.columns:
                    results[risk] = {
                        "trades": 0, "pnl": 0, "win_rate": 0, "avg_win": 0,
                        "avg_loss": 0, "max_dd": 0, "rr": 0,
                        "equity_curve": [], "trade_list": [],
                    }
                    continue
                pnls = df["pnl"].tolist()
                wins = [p for p in pnls if p > 0]
                losses = [p for p in pnls if p <= 0]
                equity = np.cumsum(pnls)
                peak = np.maximum.accumulate(equity)
                dd = equity - peak
                results[risk] = {
                    "trades":    len(df),
                    "pnl":       round(float(df["pnl"].sum()), 2),
                    "win_rate":  round(len(wins) / max(len(pnls), 1) * 100, 1),
                    "avg_win":   round(float(np.mean(wins)), 2) if wins else 0,
                    "avg_loss":  round(float(np.mean(losses)), 2) if losses else 0,
                    "max_dd":    round(float(dd.min()), 2),
                    "rr":        round(abs(np.mean(wins) / np.mean(losses)), 2) if wins and losses else 0,
                    "equity_curve": [round(float(e), 2) for e in equity],
                    "trade_list": df.to_dict(orient="records"),
                }
            except Exception as e:
                logger.error(f"Error loading {path}: {e}")
    return jsonify(results)


@app.route("/api/trades/history")
def api_trade_history():
    """All completed trades from latest backtest run."""
    risk = request.args.get("risk", "medium")
    _project_root = Path(__file__).resolve().parent.parent
    path = str(_project_root / "backtest_results" / f"trades_{risk}_risk.csv")
    if not os.path.exists(path):
        return jsonify([])
    try:
        df = pd.read_csv(path)
        return jsonify(df.to_dict(orient="records"))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/equity/curve")
def api_equity_curve():
    """Return equity curves for all three risk profiles."""
    _project_root = Path(__file__).resolve().parent.parent
    curves = {}
    for risk in ["low", "medium", "high"]:
        path = str(_project_root / "backtest_results" / f"trades_{risk}_risk.csv")
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
                df = df.sort_values("entry_time")
                equity = np.cumsum(df["pnl"].values)
                curves[risk] = [
                    {"time": str(t)[:10], "equity": round(float(e), 2)}
                    for t, e in zip(df["entry_time"], equity)
                ]
            except Exception:
                pass
    return jsonify(curves)


@app.route("/api/risk/profiles")
def api_risk_profiles():
    """Return risk profile configs."""
    try:
        from config.risk_profiles import LOW_RISK, MEDIUM_RISK, HIGH_RISK
        import dataclasses
        return jsonify({
            "low":    dataclasses.asdict(LOW_RISK),
            "medium": dataclasses.asdict(MEDIUM_RISK),
            "high":   dataclasses.asdict(HIGH_RISK),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/rl/status")
def api_rl_status():
    """Return RL / DQN agent status."""
    result = {}
    # Tabular agent
    try:
        from models.rl_exit_agent import RLExitAgent
        agent = RLExitAgent()
        if agent.load():
            result["tabular"] = agent.policy_summary()
    except Exception:
        pass
    # DQN agent
    try:
        from models.dqn_exit_agent import DQNExitAgent
        dqn = DQNExitAgent()
        if dqn.load():
            result["dqn"] = dqn.policy_summary()
    except Exception:
        pass
    return jsonify(result)


def _model_file_info(path: Path) -> dict:
    return {
        "exists": path.exists(),
        "path": str(path.relative_to(Path(__file__).resolve().parent.parent)) if path.is_absolute() else str(path),
        "bytes": path.stat().st_size if path.exists() else 0,
        "updated_at": datetime.fromtimestamp(path.stat().st_mtime).isoformat() if path.exists() else None,
    }


@app.route("/api/ai/status")
def api_ai_status():
    """Return actual model/dashboard AI status from local files and DB."""
    project_root = Path(__file__).resolve().parent.parent
    model_dir = project_root / "models" / "saved"
    strategy_dir = model_dir / "strategy"
    macro_path = model_dir / "macro_model.pkl"
    micro_path = model_dir / "micro_model.pkl"
    decision_path = model_dir / "decision_filter.pkl"
    rl_path = model_dir / "rl_exit_agent.pkl"
    dqn_path = model_dir / "dqn_exit_agent.pt"

    status = {
        "macro": {**_model_file_info(macro_path), "metrics": {}, "features": 0, "algorithm": None},
        "micro": _model_file_info(micro_path),
        "decision_filter": _model_file_info(decision_path),
        "strategy_models": {"count": 0, "files": [], "path": "models/saved/strategy"},
        "rl": {},
        "dqn": {},
        "vol_surface": _model_file_info(project_root / "strategy" / "vol_surface.py"),
        "kelly": {
            "enabled": False,
            "initial_capital": INITIAL_CAPITAL,
            "lot_size": LOT_SIZE,
            "rolling_window": 20,
            "max_lots": MAX_LOTS,
            "mode": "planned",
        },
        "provider": {
            "name": "Dhan",
            "live_quotes": True,
            "historical_source": "local_db",
        },
        "training_blockers": {},
        "data": {},
    }

    try:
        if macro_path.exists():
            data = joblib.load(macro_path)
            if isinstance(data, dict):
                status["macro"]["features"] = len(data.get("features") or [])
                metrics = {}
                for k, v in (data.get("metrics") or {}).items():
                    metrics[k] = _safe_float(v)
                status["macro"]["metrics"] = metrics
                model = data.get("model")
                status["macro"]["algorithm"] = type(model).__name__ if model is not None else None
    except Exception as exc:
        status["macro"]["error"] = str(exc)

    try:
        files = sorted(strategy_dir.glob("*.pkl")) if strategy_dir.exists() else []
        status["strategy_models"] = {
            "count": len(files),
            "files": [f.name for f in files],
            "path": "models/saved/strategy",
        }
    except Exception:
        pass

    try:
        from models.rl_exit_agent import RLExitAgent
        agent = RLExitAgent()
        status["rl"] = {**_model_file_info(rl_path), "loaded": bool(agent.load())}
        if status["rl"]["loaded"]:
            status["rl"].update(agent.policy_summary())
    except Exception as exc:
        status["rl"] = {**_model_file_info(rl_path), "loaded": False, "error": str(exc)}

    try:
        from models.dqn_exit_agent import DQNExitAgent
        dqn = DQNExitAgent()
        status["dqn"] = {**_model_file_info(dqn_path), "loaded": bool(dqn.load())}
        if status["dqn"]["loaded"]:
            status["dqn"].update(dqn.policy_summary())
    except Exception as exc:
        status["dqn"] = {**_model_file_info(dqn_path), "loaded": False, "error": str(exc)}

    try:
        counts = read_sql(
            """
            SELECT
              (SELECT count(*) FROM minute_candles) AS minute_candles,
              (SELECT count(*) FROM tick_data) AS tick_data,
              (SELECT count(*) FROM option_chain) AS option_chain,
              (SELECT count(*) FROM trade_decision_log) AS decisions,
              (SELECT count(*) FROM live_feature_snapshots) AS snapshots,
              (SELECT count(*) FROM trade_journey_points) AS journey_points
            """
        )
        status["data"] = counts.iloc[0].to_dict() if not counts.empty else {}
        decisions = int(status["data"].get("decisions") or 0)
        snapshots = int(status["data"].get("snapshots") or 0)
        option_chain = int(status["data"].get("option_chain") or 0)
        if not decision_path.exists():
            label_counts = read_sql(
                """
                SELECT manual_action, count(*) AS n
                FROM trade_decision_log
                WHERE manual_action IN ('ACCEPT', 'AUTO_TEST', 'REJECT')
                GROUP BY manual_action
                """
            )
            labels = {str(r["manual_action"]): int(r["n"]) for _, r in label_counts.iterrows()} if not label_counts.empty else {}
            if int(labels.get("REJECT", 0)) == 0:
                status["training_blockers"]["decision_filter"] = (
                    f"Need at least one REJECT label. Current labels: {labels or {'total': decisions}}"
                )
            elif snapshots < 30:
                status["training_blockers"]["decision_filter"] = f"Need about 30 snapshots; current {snapshots}."
        if not (strategy_dir.exists() and list(strategy_dir.glob("*.pkl"))):
            status["training_blockers"]["strategy_models"] = "Need backtest_results/trades_{low,medium,high}_risk.csv or more closed live outcome labels."
        if option_chain == 0:
            status["training_blockers"]["vol_surface"] = "Full chain table empty; live strike selection uses Dhan quote/OI fallback."
    except Exception as exc:
        status["data"] = {"error": str(exc)}

    return jsonify(status)


@app.route("/api/market/candles")
def api_market_candles():
    """Latest N minute candles for chart."""
    n = int(request.args.get("n", 100))
    df = read_sql(
        "SELECT timestamp, open, high, low, close, volume "
        "FROM minute_candles WHERE symbol = 'NIFTY-I' "
        "ORDER BY timestamp DESC LIMIT :n",
        {"n": n},
    )
    if df.empty:
        return jsonify([])
    df = df.sort_values("timestamp")
    df["timestamp"] = df["timestamp"].astype(str)
    return jsonify(df.to_dict(orient="records"))


backtest_progress: dict = {"running": False, "risk": None, "status": "idle", "output_lines": []}

@app.route("/api/backtest/run", methods=["POST"])
def api_backtest_run():
    """Trigger a backtest run for a given risk profile and optional date range."""
    global backtest_progress
    data = request.get_json() or {}
    risk = data.get("risk", "medium")
    if risk not in ["low", "medium", "high"]:
        return jsonify({"error": "Invalid risk"}), 400

    start_date = data.get("start_date")  # YYYY-MM-DD or None
    end_date = data.get("end_date")      # YYYY-MM-DD or None

    if backtest_progress["running"]:
        return jsonify({"error": "A backtest is already running", "risk": backtest_progress["risk"]}), 409

    def _run():
        global backtest_progress
        import subprocess
        label = f"{risk}"
        if start_date and end_date:
            label += f" ({start_date} → {end_date})"
        elif start_date:
            label += f" (from {start_date})"
        backtest_progress = {"running": True, "risk": risk, "status": "running", "output_lines": [],
                             "started": datetime.now().strftime("%H:%M:%S"),
                             "start_date": start_date, "end_date": end_date}
        project_root = Path(__file__).resolve().parent.parent
        python_bin = _project_python_bin(project_root)

        # Build date list if range specified
        date_args: list = []
        if start_date:
            from datetime import timedelta as _td
            from email.utils import parsedate_to_datetime as _parse_rfc2822

            def _parse_date(s):
                """Parse YYYY-MM-DD or RFC 2822 date string to date object."""
                if not s:
                    return date.today()
                s = s.strip()
                # Try YYYY-MM-DD first (most common)
                if len(s) == 10 and s[4] == '-':
                    return datetime.strptime(s, "%Y-%m-%d").date()
                # Try RFC 2822 (e.g. 'Tue, 10 Mar 2026 00:00:00 GMT')
                try:
                    return _parse_rfc2822(s).date()
                except Exception:
                    pass
                # Try ISO format as fallback
                return datetime.fromisoformat(s.replace("Z", "+00:00")).date()

            sd = _parse_date(start_date)
            ed = _parse_date(end_date) if end_date else date.today()
            d = sd
            while d <= ed:
                if d.weekday() < 5:  # skip weekends
                    date_args.append(d.strftime("%Y-%m-%d"))
                d += _td(days=1)

        cmd = [python_bin, "scripts/tick_replay_backtest.py", "--risk", risk]
        if date_args:
            cmd.extend(date_args)

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(project_root),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
            )
            for line in proc.stdout:
                line = line.strip()
                if line:
                    backtest_progress["output_lines"].append(line)
                    # Keep last 50 lines
                    if len(backtest_progress["output_lines"]) > 50:
                        backtest_progress["output_lines"] = backtest_progress["output_lines"][-50:]
            proc.wait()
            backtest_progress["status"] = "done" if proc.returncode == 0 else "error"
            backtest_progress["exit_code"] = proc.returncode
        except Exception as e:
            backtest_progress["status"] = "error"
            backtest_progress["output_lines"].append(f"ERROR: {e}")
        finally:
            backtest_progress["running"] = False
            backtest_progress["finished"] = datetime.now().strftime("%H:%M:%S")

    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"status": "started", "risk": risk})


@app.route("/api/backtest/progress")
def api_backtest_progress():
    """Return real-time backtest progress."""
    return jsonify(backtest_progress)


@app.route("/api/days")
def api_days():
    """Available trading days in the database."""
    days = read_sql("""
        SELECT timestamp::date as day, COUNT(*) as ticks
        FROM tick_data WHERE symbol = 'NIFTY-I'
        GROUP BY 1 HAVING COUNT(*) > 100
        ORDER BY 1
    """)
    if days.empty:
        return jsonify([])
    days["day"] = days["day"].astype(str)
    return jsonify(days.to_dict(orient="records"))


@app.route("/api/market/candles/date")
def api_market_candles_date():
    """NIFTY 1-min candles for a specific date."""
    dt = request.args.get("date")
    if not dt:
        return jsonify({"error": "date required"}), 400
    df = read_sql(
        "SELECT timestamp, open, high, low, close, volume "
        "FROM minute_candles WHERE symbol = 'NIFTY-I' "
        "AND timestamp::date = :dt ORDER BY timestamp",
        {"dt": dt},
    )
    if df.empty:
        return jsonify([])
    df["timestamp"] = df["timestamp"].astype(str)
    return jsonify(df.to_dict(orient="records"))


@app.route("/api/market/ticks/date")
def api_market_ticks_date():
    """NIFTY raw tick data for a specific date (for tick chart view)."""
    dt = request.args.get("date")
    if not dt:
        return jsonify({"error": "date required"}), 400
    df = read_sql(
        "SELECT timestamp, price, volume, bid_price, ask_price "
        "FROM tick_data WHERE symbol = 'NIFTY-I' "
        "AND timestamp::date = :dt ORDER BY timestamp",
        {"dt": dt},
    )
    if df.empty:
        return jsonify([])
    df["timestamp"] = df["timestamp"].astype(str)
    return jsonify(df.to_dict(orient="records"))


@app.route("/api/candle_dates")
def api_candle_dates():
    """All dates that have NIFTY index candle data, plus tick count per date."""
    candle_df = read_sql("""
        SELECT timestamp::date as day, COUNT(*) as bars
        FROM minute_candles WHERE symbol = 'NIFTY-I'
        GROUP BY 1 HAVING COUNT(*) > 50
        ORDER BY 1
    """)
    tick_df = read_sql("""
        SELECT timestamp::date as day, COUNT(*) as ticks
        FROM tick_data WHERE symbol = 'NIFTY-I'
        GROUP BY 1 HAVING COUNT(*) > 100
        ORDER BY 1
    """)
    tick_map = {}
    if not tick_df.empty:
        for _, r in tick_df.iterrows():
            tick_map[str(r["day"])] = int(r["ticks"])

    if candle_df.empty:
        # Return tick-only dates if no candle data
        if not tick_df.empty:
            return jsonify([{"day": str(r["day"]), "bars": 0, "ticks": int(r["ticks"])} for _, r in tick_df.iterrows()])
        return jsonify([])

    result = []
    seen = set()
    for _, r in candle_df.iterrows():
        day = str(r["day"])
        seen.add(day)
        result.append({"day": day, "bars": int(r["bars"]), "ticks": tick_map.get(day, 0)})
    # Add tick-only dates not already in candle dates
    for _, r in (tick_df.iterrows() if not tick_df.empty else []):
        day = str(r["day"])
        if day not in seen:
            result.append({"day": day, "bars": 0, "ticks": int(r["ticks"])})
    result.sort(key=lambda x: x["day"])
    return jsonify(result)


@app.route("/api/options/expiries")
def api_option_expiries():
    """Distinct expiries available for a given date.

    Sources (merged):
      1. Option symbols in minute_candles for that date
      2. Option symbols in tick_data for that date
      3. All known expiry dates from DB that are >= the selected date (future expiries)
    """
    dt = request.args.get("date")
    if not dt:
        return jsonify([])

    import re
    expiries = set()

    # 1. minute_candles
    df = read_sql(
        "SELECT DISTINCT symbol FROM minute_candles "
        "WHERE (symbol LIKE 'NIFTY%CE' OR symbol LIKE 'NIFTY%PE') "
        "AND timestamp::date = :dt",
        {"dt": dt},
    )
    for sym in (df["symbol"] if not df.empty else []):
        m = re.match(r"NIFTY(\d{6})", sym)
        if m:
            try:
                expiries.add(datetime.strptime(f"20{m.group(1)}", "%Y%m%d").strftime("%Y-%m-%d"))
            except ValueError:
                pass

    # 2. tick_data
    df2 = read_sql(
        "SELECT DISTINCT symbol FROM tick_data "
        "WHERE (symbol LIKE 'NIFTY%CE' OR symbol LIKE 'NIFTY%PE') "
        "AND timestamp::date = :dt",
        {"dt": dt},
    )
    for sym in (df2["symbol"] if not df2.empty else []):
        m = re.match(r"NIFTY(\d{6})", sym)
        if m:
            try:
                expiries.add(datetime.strptime(f"20{m.group(1)}", "%Y%m%d").strftime("%Y-%m-%d"))
            except ValueError:
                pass

    # 3. All known future expiries (from option symbols in DB) >= selected date
    all_exp = read_sql("""
        SELECT DISTINCT SUBSTRING(symbol FROM 6 FOR 6) as exp_code
        FROM minute_candles
        WHERE symbol ~ '^NIFTY[0-9]{6}[0-9]+(CE|PE)$'
    """)
    for _, r in (all_exp.iterrows() if not all_exp.empty else []):
        try:
            d = datetime.strptime(f"20{r['exp_code']}", "%Y%m%d")
            if d.strftime("%Y-%m-%d") >= dt:
                expiries.add(d.strftime("%Y-%m-%d"))
        except ValueError:
            pass

    if not expiries:
        return jsonify([])
    return jsonify(sorted(expiries))


@app.route("/api/options/chain")
def api_option_chain():
    """Option chain for a date + expiry: all strikes with last price, volume, OI."""
    dt = request.args.get("date")
    expiry = request.args.get("expiry")  # YYYY-MM-DD
    if not dt or not expiry:
        return jsonify({"error": "date and expiry required"}), 400

    # Convert expiry to YYMMDD code
    try:
        exp_code = datetime.strptime(expiry, "%Y-%m-%d").strftime("%y%m%d")
    except ValueError:
        return jsonify({"error": "invalid expiry format"}), 400

    pattern = f"NIFTY{exp_code}%"

    # Try minute_candles first (1-min bars aggregated to day-end snapshot)
    df = read_sql(
        "SELECT symbol, "
        "  (array_agg(close ORDER BY timestamp DESC))[1] as last_price, "
        "  SUM(volume) as volume, "
        "  MAX(oi) as oi "
        "FROM minute_candles "
        "WHERE symbol LIKE :pat AND timestamp::date = :dt "
        "GROUP BY symbol",
        {"pat": pattern, "dt": dt},
    )
    if df.empty:
        # Fallback to tick_data
        df = read_sql(
            "SELECT symbol, "
            "  (array_agg(price ORDER BY timestamp DESC))[1] as last_price, "
            "  SUM(volume) as volume, "
            "  MAX(oi) as oi "
            "FROM tick_data "
            "WHERE symbol LIKE :pat AND timestamp::date = :dt "
            "GROUP BY symbol",
            {"pat": pattern, "dt": dt},
        )

    if df.empty:
        return jsonify([])

    import re
    chain = []
    for _, r in df.iterrows():
        sym = r["symbol"]
        m = re.match(r"NIFTY\d{6}(\d+)(CE|PE)", sym)
        if m:
            chain.append({
                "symbol": sym,
                "strike": int(m.group(1)),
                "type": m.group(2),
                "last_price": round(float(r["last_price"] or 0), 2),
                "volume": int(r["volume"] or 0),
                "oi": int(r["oi"] or 0),
            })
    chain.sort(key=lambda x: (x["strike"], x["type"]))
    return jsonify(chain)


@app.route("/api/options/ticks")
def api_option_ticks():
    """Tick-level data for a specific option symbol on a specific date."""
    symbol = request.args.get("symbol")
    dt = request.args.get("date")
    if not symbol or not dt:
        return jsonify({"error": "symbol and date required"}), 400

    # Try tick_data table first
    df = read_sql(
        "SELECT timestamp, price, volume, oi, bid_price, ask_price "
        "FROM tick_data WHERE symbol = :sym AND timestamp::date = :dt "
        "ORDER BY timestamp",
        {"sym": symbol, "dt": dt},
    )
    source = "ticks"

    if df.empty:
        # Fallback to minute_candles
        df = read_sql(
            "SELECT timestamp, open, high, low, close, volume, oi "
            "FROM minute_candles WHERE symbol = :sym AND timestamp::date = :dt "
            "ORDER BY timestamp",
            {"sym": symbol, "dt": dt},
        )
        source = "candles"

    if df.empty:
        return jsonify({"data": [], "source": source})

    df["timestamp"] = df["timestamp"].astype(str)
    return jsonify({"data": df.to_dict(orient="records"), "source": source})


# ── Broker Execution API ────────────────────────────────────────────────────

from broker.order_manager import OrderManager
from broker.dhan_credentials import load_dhan_credentials, normalize_dhan_access_token, save_dhan_credentials
from broker.dhan_instruments import find_option_instrument, refresh_instrument_master, cache_is_fresh, CACHE_PATH

order_manager = OrderManager()


@app.route("/api/broker/status")
def api_broker_status():
    """Return broker connection state, positions, daily P&L."""
    return jsonify(order_manager.to_dict())


@app.route("/api/system/health")
def api_system_health():
    """Return readiness checks for DB, models, Dhan, and runtime."""
    project_root = Path(__file__).resolve().parent.parent
    checks = {
        "backend": {"ok": True, "message": "Flask API running"},
        "database": {"ok": False, "message": ""},
        "models": {},
        "dhan": {},
        "runtime": {
            "trade_mode": order_manager.mode,
            "broker": order_manager.adapter.broker_name,
            "scanner_enabled": scanner_enabled,
        },
    }

    try:
        read_sql("SELECT 1 AS ok")
        checks["database"] = {"ok": True, "message": "PostgreSQL connected"}
    except Exception as exc:
        checks["database"] = {"ok": False, "message": str(exc).splitlines()[0]}

    model_files = {
        "macro": project_root / "models" / "saved" / "macro_model.pkl",
        "micro": project_root / "models" / "saved" / "micro_model.pkl",
        "rl_exit": project_root / "models" / "saved" / "rl_exit_agent.pkl",
        "dqn_exit": project_root / "models" / "saved" / "dqn_exit_agent.pt",
    }
    checks["models"] = {
        name: {"ok": path.exists(), "path": str(path)}
        for name, path in model_files.items()
    }

    creds = load_dhan_credentials(include_token=False)
    checks["dhan"] = {
        "credentials": {
            "ok": bool(creds.get("has_client_id") and creds.get("has_access_token")),
            "client_id": creds.get("client_id", ""),
            "token_preview": creds.get("access_token_preview", ""),
            "token_updated_at": creds.get("access_token_updated_at"),
        },
        "broker_connected": order_manager.adapter.broker_name == "Dhan" and order_manager.adapter.is_connected,
        "instrument_cache": {
            "ok": CACHE_PATH.exists(),
            "fresh": cache_is_fresh(),
            "path": str(CACHE_PATH),
            "bytes": CACHE_PATH.stat().st_size if CACHE_PATH.exists() else 0,
        },
    }
    return jsonify(checks)


@app.route("/api/broker/dhan/credentials", methods=["GET", "POST"])
def api_broker_dhan_credentials():
    """Read or update locally saved Dhan customer ID and access token metadata."""
    if request.method == "GET":
        return jsonify(load_dhan_credentials(include_token=False))

    body = request.get_json(force=True) if request.is_json else {}
    client_id = body.get("client_id")
    access_token = normalize_dhan_access_token(body.get("access_token"))
    try:
        cleaned_client_id = str(client_id or "").strip()
        if access_token:
            ok, validation = _validate_dhan_profile_token(access_token, cleaned_client_id)
            if not ok:
                return jsonify({
                    "error": validation.get("error") or "Dhan token validation failed",
                    "validation": validation,
                }), 400
        saved = save_dhan_credentials(client_id=client_id, access_token=access_token)
        reconnect = {"attempted": False, "ok": False, "error": ""}
        if order_manager.mode == "dhan":
            reconnect["attempted"] = True
            try:
                reconnect["ok"] = bool(order_manager.connect())
            except Exception as exc:
                reconnect["error"] = str(exc)
                logger.warning(f"Dhan reconnect after credential save failed: {exc}")
        saved["broker_reconnect"] = reconnect
        return jsonify(saved)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        logger.error(f"Failed to save Dhan credentials: {exc}")
        return jsonify({"error": "Failed to save Dhan credentials"}), 500


def _validate_dhan_profile_token(token: str, client_id: str = "") -> tuple[bool, dict]:
    try:
        import requests

        resp = requests.get(
            "https://api.dhan.co/v2/profile",
            headers={
                "access-token": token,
                "client-id": client_id,
            },
            timeout=8,
        )
        try:
            payload = resp.json()
        except Exception:
            payload = {"raw": resp.text[:300]}

        if not resp.ok:
            return False, {
                "ok": False,
                "status_code": resp.status_code,
                "error": payload.get("errorMessage") or payload.get("message") or "Dhan profile check failed",
                "raw": payload,
            }

        profile_client_id = str(payload.get("dhanClientId", ""))
        mismatch = bool(client_id and profile_client_id and client_id != profile_client_id)
        if mismatch:
            return False, {
                "ok": False,
                "profile": payload,
                "client_id_match": False,
                "error": "Saved customer ID does not match Dhan profile",
            }

        return True, {
            "ok": True,
            "profile": payload,
            "client_id_match": True,
        }
    except Exception as exc:
        return False, {"ok": False, "error": str(exc)}


@app.route("/api/broker/dhan/verify", methods=["POST"])
def api_broker_dhan_verify():
    """Verify Dhan access token by calling the read-only profile endpoint."""
    creds = load_dhan_credentials(include_token=True)
    token = creds.get("access_token", "")
    if not token:
        return jsonify({"ok": False, "error": "Dhan access token is not saved"}), 400

    ok, validation = _validate_dhan_profile_token(token, str(creds.get("client_id", "")))
    if not ok:
        status_code = int(validation.get("status_code") or 502)
        logger.warning(f"Dhan profile verification failed: {validation.get('error')}")
        return jsonify(validation), status_code
    return jsonify(validation)


@app.route("/api/broker/dhan/instruments/refresh", methods=["POST"])
def api_broker_dhan_instruments_refresh():
    """Download/refresh Dhan instrument master cache."""
    try:
        path = refresh_instrument_master(force=True)
        return jsonify({
            "ok": True,
            "path": str(path),
            "bytes": path.stat().st_size if path.exists() else 0,
        })
    except Exception as exc:
        logger.warning(f"Dhan instrument refresh failed: {exc}")
        return jsonify({"ok": False, "error": str(exc)}), 502


@app.route("/api/broker/dhan/instruments/resolve")
def api_broker_dhan_instruments_resolve():
    """Resolve a TrueData option symbol to a Dhan securityId."""
    symbol = request.args.get("symbol", "")
    if not symbol:
        return jsonify({"error": "symbol required"}), 400
    try:
        inst = find_option_instrument(symbol)
        if inst is None:
            return jsonify({
                "ok": False,
                "symbol": symbol,
                "error": "No matching Dhan instrument found",
                "cache_path": str(CACHE_PATH),
                "cache_fresh": cache_is_fresh(),
            }), 404
        return jsonify({
            "ok": True,
            "symbol": symbol,
            "instrument": inst.__dict__,
            "cache_path": str(CACHE_PATH),
            "cache_fresh": cache_is_fresh(),
        })
    except Exception as exc:
        return jsonify({"ok": False, "symbol": symbol, "error": str(exc)}), 502


@app.route("/api/broker/connect", methods=["POST"])
def api_broker_connect():
    """Authenticate with the configured broker."""
    ok = order_manager.connect()
    return jsonify({"connected": ok, "broker": order_manager.adapter.broker_name})


@app.route("/api/broker/auth/login_url")
def api_broker_login_url():
    """Get the OAuth login URL for Zerodha (step 1 of auth flow)."""
    from broker.zerodha_adapter import ZerodhaAdapter
    if isinstance(order_manager.adapter, ZerodhaAdapter):
        url = order_manager.adapter.generate_login_url()
        return jsonify({"login_url": url})
    return jsonify({"login_url": "", "message": "Not using Zerodha adapter"})


@app.route("/api/broker/auth/callback", methods=["POST"])
def api_broker_auth_callback():
    """Complete OAuth flow with request_token (step 3)."""
    from broker.zerodha_adapter import ZerodhaAdapter
    body = request.get_json(force=True) if request.is_json else {}
    token = body.get("request_token", "")
    if not token:
        return jsonify({"error": "request_token required"}), 400
    if isinstance(order_manager.adapter, ZerodhaAdapter):
        ok = order_manager.adapter.complete_auth(token)
        return jsonify({"authenticated": ok})
    return jsonify({"error": "Not using Zerodha adapter"}), 400


@app.route("/api/broker/kill", methods=["POST"])
def api_broker_kill():
    """EMERGENCY: Kill switch — close all positions, halt trading."""
    result = order_manager.kill_switch()
    return jsonify(result)


@app.route("/api/broker/resume", methods=["POST"])
def api_broker_resume():
    """Resume trading after a halt."""
    result = order_manager.resume()
    return jsonify(result)


@app.route("/api/broker/reconcile")
def api_broker_reconcile():
    """Compare internal positions vs broker positions."""
    return jsonify(order_manager.reconcile())


@app.route("/api/broker/confirm", methods=["POST"])
def api_broker_confirm_signal():
    """Confirm a pending signal (manual confirmation mode)."""
    body = request.get_json(force=True) if request.is_json else {}
    index = body.get("index", 0)
    result = order_manager.confirm_signal(index)
    return jsonify(result)


@app.route("/api/broker/reject", methods=["POST"])
def api_broker_reject_signal():
    """Reject a pending signal (manual confirmation mode)."""
    body = request.get_json(force=True) if request.is_json else {}
    index = body.get("index", 0)
    result = order_manager.reject_signal(index)
    return jsonify(result)


@app.route("/api/broker/exit", methods=["POST"])
def api_broker_exit():
    """Manually exit a specific position by order_id."""
    body = request.get_json(force=True) if request.is_json else {}
    order_id = body.get("order_id", "")
    price = float(body.get("price", 0))
    if not order_id:
        return jsonify({"error": "order_id required"}), 400
    result = order_manager.exit_position(order_id, price=price, reason="MANUAL_EXIT")
    return jsonify(result)


if __name__ == "__main__":
    initialize()
    _seed_learning_guidelines()

    # Connect broker adapter (paper by default)
    order_manager.connect()

    # Start background scanner
    scanner_thread = threading.Thread(target=background_scanner, daemon=True)
    scanner_thread.start()

    # Auto-start tick monitor and data collector during market hours
    _ensure_tick_monitor()
    _ensure_dhan_quote_poller()
    _ensure_collector()

    _default_port = 5050
    port = int(os.environ.get("PORT") or _default_port)

    trade_mode = os.getenv("TRADE_MODE", "paper")
    print("\n" + "=" * 50)
    print("  AI Trader Dashboard")
    print(f"  Mode:       {trade_mode.upper()}")
    print(f"  Broker:     {order_manager.adapter.broker_name}")
    print(f"  Flask API:  http://localhost:{port}")
    print("  Next.js UI: http://localhost:3000")
    print(f"  SSE Stream: http://localhost:{port}/api/stream")
    print(f"  Kill switch: POST http://localhost:{port}/api/broker/kill")
    print("  Press Ctrl+C to stop")
    print("=" * 50 + "\n")

    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
