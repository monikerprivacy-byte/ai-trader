"""
Dhan instrument master cache and symbol resolver.

The scanner emits TrueData-style option symbols such as
``NIFTY26033022950PE``. Dhan order APIs require a ``securityId`` from their
instrument master. This module bridges that gap.
"""

from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import requests

from config.settings import BASE_DIR
from utils.logger import get_logger

logger = get_logger("dhan_instruments")

DHAN_MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master-detailed.csv"
DEFAULT_CACHE_PATH = BASE_DIR / "data" / "dhan_scrip_master_detailed.csv"
CACHE_PATH = Path(os.getenv("DHAN_INSTRUMENT_CACHE", str(DEFAULT_CACHE_PATH)))
CACHE_MAX_AGE_HOURS = int(os.getenv("DHAN_INSTRUMENT_CACHE_HOURS", "12"))

_NIFTY_OPTION_RE = re.compile(r"^(?P<underlying>[A-Z]+)(?P<yymmdd>\d{6})(?P<strike>\d+)(?P<option_type>CE|PE)$")


@dataclass(frozen=True)
class DhanInstrument:
    security_id: str
    exchange_segment: str
    exchange: str
    segment: str
    instrument: str
    underlying_symbol: str
    symbol_name: str
    display_name: str
    expiry: str
    strike: float
    option_type: str
    lot_size: int


def parse_truedata_option_symbol(symbol: str) -> Optional[dict]:
    match = _NIFTY_OPTION_RE.match((symbol or "").strip().upper())
    if not match:
        return None
    yymmdd = match.group("yymmdd")
    expiry = datetime.strptime(yymmdd, "%y%m%d").date().isoformat()
    return {
        "underlying": match.group("underlying"),
        "expiry": expiry,
        "strike": float(match.group("strike")),
        "option_type": match.group("option_type"),
    }


def cache_is_fresh(path: Path = CACHE_PATH) -> bool:
    if not path.exists() or path.stat().st_size <= 0:
        return False
    age = datetime.now() - datetime.fromtimestamp(path.stat().st_mtime)
    return age <= timedelta(hours=CACHE_MAX_AGE_HOURS)


def refresh_instrument_master(force: bool = False) -> Path:
    if not force and cache_is_fresh():
        return CACHE_PATH

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Refreshing Dhan instrument master -> {CACHE_PATH}")
    resp = requests.get(DHAN_MASTER_URL, timeout=30)
    resp.raise_for_status()
    CACHE_PATH.write_bytes(resp.content)
    return CACHE_PATH


def _rows(path: Path = CACHE_PATH):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield row


def _exchange_segment(row: dict) -> str:
    exch = (row.get("EXCH_ID") or "").strip().upper()
    segment = (row.get("SEGMENT") or "").strip().upper()
    if exch == "NSE" and segment == "D":
        return "NSE_FNO"
    if exch == "BSE" and segment == "D":
        return "BSE_FNO"
    if exch == "NSE" and segment == "E":
        return "NSE_EQ"
    if exch == "BSE" and segment == "E":
        return "BSE_EQ"
    if exch == "MCX":
        return "MCX_COMM"
    return f"{exch}_{segment}".strip("_")


def find_option_instrument(symbol: str, refresh: bool = True) -> Optional[DhanInstrument]:
    parsed = parse_truedata_option_symbol(symbol)
    if not parsed:
        return None
    if refresh:
        refresh_instrument_master(force=False)
    if not CACHE_PATH.exists():
        return None

    target_underlying = parsed["underlying"]
    target_expiry = parsed["expiry"]
    target_strike = parsed["strike"]
    target_option_type = parsed["option_type"]

    for row in _rows():
        exch = (row.get("EXCH_ID") or "").strip().upper()
        segment = (row.get("SEGMENT") or "").strip().upper()
        instrument = (row.get("INSTRUMENT") or row.get("INSTRUMENT_TYPE") or "").strip().upper()
        underlying = (row.get("UNDERLYING_SYMBOL") or "").strip().upper()
        option_type = (row.get("OPTION_TYPE") or "").strip().upper()
        expiry = (row.get("SM_EXPIRY_DATE") or "").strip()

        if exch != "NSE" or segment != "D":
            continue
        if instrument not in {"OPTIDX", "OPTSTK"}:
            continue
        if underlying != target_underlying:
            continue
        if expiry != target_expiry or option_type != target_option_type:
            continue

        try:
            strike = float(row.get("STRIKE_PRICE") or 0)
        except ValueError:
            continue
        if abs(strike - target_strike) > 0.001:
            continue

        try:
            lot_size = int(float(row.get("LOT_SIZE") or 0))
        except ValueError:
            lot_size = 0

        return DhanInstrument(
            security_id=str(row.get("SECURITY_ID") or "").strip(),
            exchange_segment=_exchange_segment(row),
            exchange=exch,
            segment=segment,
            instrument=instrument,
            underlying_symbol=underlying,
            symbol_name=str(row.get("SYMBOL_NAME") or "").strip(),
            display_name=str(row.get("DISPLAY_NAME") or "").strip(),
            expiry=expiry,
            strike=strike,
            option_type=option_type,
            lot_size=lot_size,
        )

    return None


def find_futures_instrument(symbol: str = "NIFTY-I", refresh: bool = True) -> Optional[DhanInstrument]:
    """Resolve project continuous future aliases such as NIFTY-I to nearest Dhan FUTIDX."""
    alias = (symbol or "").strip().upper()
    underlying = alias.replace("-I", "")
    if refresh:
        refresh_instrument_master(force=False)
    if not CACHE_PATH.exists():
        return None

    today = date.today()
    candidates: list[tuple[date, dict]] = []
    for row in _rows():
        exch = (row.get("EXCH_ID") or "").strip().upper()
        segment = (row.get("SEGMENT") or "").strip().upper()
        instrument = (row.get("INSTRUMENT") or row.get("INSTRUMENT_TYPE") or "").strip().upper()
        row_underlying = (row.get("UNDERLYING_SYMBOL") or "").strip().upper()
        expiry_raw = (row.get("SM_EXPIRY_DATE") or "").strip()

        if exch != "NSE" or segment != "D" or instrument != "FUTIDX":
            continue
        if row_underlying != underlying or not expiry_raw:
            continue
        try:
            expiry = datetime.strptime(expiry_raw, "%Y-%m-%d").date()
        except ValueError:
            continue
        if expiry >= today:
            candidates.append((expiry, row))

    if not candidates:
        return None

    expiry, row = sorted(candidates, key=lambda item: item[0])[0]
    try:
        lot_size = int(float(row.get("LOT_SIZE") or 0))
    except ValueError:
        lot_size = 0
    return DhanInstrument(
        security_id=str(row.get("SECURITY_ID") or "").strip(),
        exchange_segment=_exchange_segment(row),
        exchange="NSE",
        segment="D",
        instrument="FUTIDX",
        underlying_symbol=underlying,
        symbol_name=str(row.get("SYMBOL_NAME") or "").strip(),
        display_name=str(row.get("DISPLAY_NAME") or "").strip(),
        expiry=expiry.isoformat(),
        strike=0.0,
        option_type="",
        lot_size=lot_size,
    )


def list_option_expiries(underlying: str = "NIFTY", refresh: bool = True) -> list[date]:
    """Return sorted NSE F&O option expiries from the Dhan instrument cache."""
    if refresh:
        refresh_instrument_master(force=False)
    if not CACHE_PATH.exists():
        return []

    target_underlying = (underlying or "").strip().upper()
    expiries: set[date] = set()
    for row in _rows():
        exch = (row.get("EXCH_ID") or "").strip().upper()
        segment = (row.get("SEGMENT") or "").strip().upper()
        instrument = (row.get("INSTRUMENT") or row.get("INSTRUMENT_TYPE") or "").strip().upper()
        row_underlying = (row.get("UNDERLYING_SYMBOL") or "").strip().upper()
        expiry_raw = (row.get("SM_EXPIRY_DATE") or "").strip()

        if exch != "NSE" or segment != "D" or instrument != "OPTIDX":
            continue
        if row_underlying != target_underlying or not expiry_raw:
            continue
        try:
            expiry = datetime.strptime(expiry_raw, "%Y-%m-%d").date()
        except ValueError:
            continue
        expiries.add(expiry)

    return sorted(expiries)
