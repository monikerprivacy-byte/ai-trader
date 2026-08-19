"""
DhanHQ Broker Adapter
─────────────────────
Real-money execution through DhanHQ REST APIs.

Safety defaults:
  - Uses the project BrokerAdapter interface, so OrderManager kill switch,
    confirmation mode, daily loss and position limits still apply.
  - Resolves TrueData option symbols to Dhan security IDs before placing orders.
  - Returns rejected/error OrderResponse objects instead of raising on broker
    rejections.
"""

from __future__ import annotations

import os
import time
from datetime import datetime
from typing import Optional

import requests

from broker.base_adapter import (
    BrokerAdapter,
    OrderRequest,
    OrderResponse,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    ProductType,
)
from broker.dhan_credentials import load_dhan_credentials
from broker.dhan_instruments import DhanInstrument, find_futures_instrument, find_option_instrument
from utils.logger import get_logger

logger = get_logger("dhan_adapter")

DHAN_API_BASE = os.getenv("DHAN_API_BASE", "https://api.dhan.co/v2").rstrip("/")

_ORDER_TYPE_MAP = {
    OrderType.MARKET: "MARKET",
    OrderType.LIMIT: "LIMIT",
    OrderType.SL: "STOP_LOSS",
    OrderType.SL_MARKET: "STOP_LOSS_MARKET",
}

_PRODUCT_MAP = {
    ProductType.MIS: "INTRADAY",
    ProductType.NRML: "MARGIN",
    ProductType.CNC: "CNC",
}

_STATUS_MAP = {
    "TRADED": OrderStatus.COMPLETE,
    "PENDING": OrderStatus.OPEN,
    "TRANSIT": OrderStatus.PENDING,
    "REJECTED": OrderStatus.REJECTED,
    "CANCELLED": OrderStatus.CANCELLED,
    "EXPIRED": OrderStatus.CANCELLED,
}


class DhanAdapter(BrokerAdapter):
    """DhanHQ adapter for NSE F&O option execution."""

    def __init__(self):
        self._client_id = ""
        self._access_token = ""
        self._profile: dict = {}
        self._connected = False
        self._auth_failed_until = 0.0
        self._last_auth_error = ""

    # ── Authentication ────────────────────────────────────────────────

    def _load_credentials(self) -> bool:
        creds = load_dhan_credentials(include_token=True)
        self._client_id = str(creds.get("client_id") or "").strip()
        self._access_token = str(creds.get("access_token") or "").strip()
        return bool(self._client_id and self._access_token)

    def _headers(self) -> dict[str, str]:
        return {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "access-token": self._access_token,
        }

    def _request(self, method: str, path: str, **kwargs) -> requests.Response:
        timeout = kwargs.pop("timeout", 10)
        headers = {**self._headers(), **kwargs.pop("headers", {})}
        return requests.request(
            method,
            f"{DHAN_API_BASE}{path}",
            headers=headers,
            timeout=timeout,
            **kwargs,
        )

    def authenticate(self) -> bool:
        if not self._load_credentials():
            logger.error("Dhan credentials missing. Save customer ID and access token in Settings.")
            self._connected = False
            return False
        if self._auth_failed_until and time.monotonic() < self._auth_failed_until:
            logger.debug(f"Dhan auth skipped during cooldown: {self._last_auth_error}")
            self._connected = False
            return False

        try:
            resp = self._request("GET", "/profile")
            payload = _safe_json(resp)
            if not resp.ok:
                self._last_auth_error = _error_message(payload, resp.text)
                self._auth_failed_until = time.monotonic() + 60
                logger.error(f"Dhan profile failed: {payload}")
                self._connected = False
                return False

            profile_client_id = str(payload.get("dhanClientId") or "")
            if profile_client_id and profile_client_id != self._client_id:
                logger.error(
                    f"Dhan client mismatch: saved={self._client_id}, profile={profile_client_id}"
                )
                self._last_auth_error = "Saved Dhan client ID does not match profile"
                self._auth_failed_until = time.monotonic() + 60
                self._connected = False
                return False

            self._profile = payload
            self._connected = True
            self._auth_failed_until = 0.0
            self._last_auth_error = ""
            logger.info(
                f"Dhan authenticated: client={self._client_id}, "
                f"tokenValidity={payload.get('tokenValidity')}"
            )
            return True
        except Exception as exc:
            logger.error(f"Dhan authentication error: {exc}")
            self._connected = False
            return False

    @property
    def is_connected(self) -> bool:
        return self._connected and bool(self._access_token)

    @property
    def broker_name(self) -> str:
        return "Dhan"

    @property
    def profile(self) -> dict:
        return dict(self._profile)

    # ── Order Placement ───────────────────────────────────────────────

    def _resolve_security(self, symbol: str):
        if str(symbol).startswith("DHAN:"):
            security_id = str(symbol).split(":", 1)[1].strip()
            return DhanInstrument(
                security_id=security_id,
                exchange_segment="NSE_FNO",
                exchange="NSE",
                segment="D",
                instrument="OPTIDX",
                underlying_symbol="",
                symbol_name=symbol,
                display_name=symbol,
                expiry="",
                strike=0.0,
                option_type="",
                lot_size=0,
            )
        if str(symbol).upper().endswith("-I"):
            inst = find_futures_instrument(symbol)
            if inst is not None:
                return inst
        inst = find_option_instrument(symbol)
        if inst is None:
            raise ValueError(f"Could not resolve Dhan securityId for {symbol}")
        if not inst.security_id:
            raise ValueError(f"Dhan instrument for {symbol} has empty securityId")
        return inst

    def place_order(self, request: OrderRequest) -> OrderResponse:
        if not self.is_connected and not self.authenticate():
            return OrderResponse(status=OrderStatus.ERROR, message="Not connected to Dhan")

        try:
            inst = self._resolve_security(request.symbol)
            order_type = _ORDER_TYPE_MAP.get(request.order_type, "MARKET")
            payload = {
                "dhanClientId": self._client_id,
                "correlationId": request.tag[:30] if request.tag else "",
                "transactionType": request.side.value,
                "exchangeSegment": inst.exchange_segment,
                "productType": _PRODUCT_MAP.get(request.product, "INTRADAY"),
                "orderType": order_type,
                "validity": "DAY",
                "securityId": inst.security_id,
                "quantity": int(request.quantity),
                "disclosedQuantity": 0,
                "price": float(request.price) if request.order_type in (OrderType.LIMIT, OrderType.SL) else 0,
                "triggerPrice": float(request.trigger_price)
                if request.order_type in (OrderType.SL, OrderType.SL_MARKET)
                else 0,
                "afterMarketOrder": False,
                "amoTime": "",
            }

            resp = self._request("POST", "/orders", json=payload)
            data = _safe_json(resp)
            if not resp.ok:
                msg = _error_message(data, resp.text)
                logger.error(f"Dhan order rejected: {request.symbol} {request.side.value} - {msg}")
                return OrderResponse(
                    status=OrderStatus.REJECTED,
                    message=msg,
                    timestamp=datetime.now(),
                    raw=data,
                )

            order_id = str(data.get("orderId") or data.get("order_id") or "")
            status_raw = str(data.get("orderStatus") or data.get("order_status") or "PENDING").upper()
            status = _STATUS_MAP.get(status_raw, OrderStatus.PENDING)
            logger.info(
                f"Dhan ORDER: {request.side.value} {request.symbol} "
                f"securityId={inst.security_id} qty={request.quantity} -> {order_id} {status_raw}"
            )
            return OrderResponse(
                order_id=order_id,
                status=status,
                filled_quantity=0,
                average_price=0.0,
                message=f"Dhan order {status_raw}: {order_id}",
                timestamp=datetime.now(),
                raw={**data, "request": payload, "instrument": inst.__dict__},
            )
        except Exception as exc:
            logger.error(f"Dhan order failed: {request.symbol} {request.side.value} - {exc}")
            return OrderResponse(status=OrderStatus.ERROR, message=str(exc), timestamp=datetime.now())

    def get_ltp(self, symbol: str) -> Optional[float]:
        """Fetch current LTP snapshot for one symbol through Dhan Market Quote."""
        if not self.is_connected and not self.authenticate():
            return None
        try:
            inst = self._resolve_security(symbol)
            resp = self._request(
                "POST",
                "/marketfeed/ltp",
                headers={**self._headers(), "client-id": self._client_id},
                json={inst.exchange_segment: [int(inst.security_id)]},
                timeout=5,
            )
            data = _safe_json(resp)
            if not resp.ok or str(data.get("status", "")).lower() == "failure":
                logger.debug(f"Dhan LTP failed for {symbol}: {data}")
                return None
            segment_data = (data.get("data") or {}).get(inst.exchange_segment) or {}
            row = segment_data.get(str(inst.security_id)) or segment_data.get(int(inst.security_id)) or {}
            price = row.get("last_price")
            return float(price) if price is not None else None
        except Exception as exc:
            logger.debug(f"Dhan LTP error for {symbol}: {exc}")
            return None

    def get_quote(self, symbol: str) -> Optional[dict]:
        """Fetch LTP, OI, volume and top-of-book depth for one symbol."""
        if not self.is_connected and not self.authenticate():
            return None
        try:
            inst = self._resolve_security(symbol)
            resp = self._request(
                "POST",
                "/marketfeed/quote",
                headers={**self._headers(), "client-id": self._client_id},
                json={inst.exchange_segment: [int(inst.security_id)]},
                timeout=5,
            )
            data = _safe_json(resp)
            if not resp.ok or str(data.get("status", "")).lower() == "failure":
                logger.debug(f"Dhan quote failed for {symbol}: {data}")
                return None
            segment_data = (data.get("data") or {}).get(inst.exchange_segment) or {}
            row = segment_data.get(str(inst.security_id)) or segment_data.get(int(inst.security_id)) or {}
            if not row:
                return None

            return self._normalize_quote_row(symbol, inst, row)
        except Exception as exc:
            logger.debug(f"Dhan quote error for {symbol}: {exc}")
            return None

    def get_quotes(self, symbols: list[str]) -> dict[str, dict]:
        """Fetch quote snapshots for multiple symbols in one Dhan request."""
        if not self.is_connected and not self.authenticate():
            return {}
        resolved: dict[str, DhanInstrument] = {}
        request_payload: dict[str, list[int]] = {}
        for symbol in dict.fromkeys([s for s in symbols if s]):
            try:
                inst = self._resolve_security(symbol)
                resolved[symbol] = inst
                request_payload.setdefault(inst.exchange_segment, []).append(int(inst.security_id))
            except Exception as exc:
                logger.debug(f"Dhan quote resolve skipped for {symbol}: {exc}")
        if not request_payload:
            return {}

        try:
            resp = self._request(
                "POST",
                "/marketfeed/quote",
                headers={**self._headers(), "client-id": self._client_id},
                json=request_payload,
                timeout=5,
            )
            data = _safe_json(resp)
            if not resp.ok or str(data.get("status", "")).lower() == "failure":
                logger.debug(f"Dhan batch quote failed: {data}")
                return {}
            out: dict[str, dict] = {}
            payload_data = data.get("data") or {}
            for symbol, inst in resolved.items():
                segment_data = payload_data.get(inst.exchange_segment) or {}
                row = segment_data.get(str(inst.security_id)) or segment_data.get(int(inst.security_id)) or {}
                if row:
                    out[symbol] = self._normalize_quote_row(symbol, inst, row)
            return out
        except Exception as exc:
            logger.debug(f"Dhan batch quote error: {exc}")
            return {}

    def _normalize_quote_row(self, symbol: str, inst: DhanInstrument, row: dict) -> dict:
        depth = row.get("depth") or {}
        buy_depth = depth.get("buy") or []
        sell_depth = depth.get("sell") or []
        best_bid = buy_depth[0] if buy_depth else {}
        best_ask = sell_depth[0] if sell_depth else {}
        buy_qty = sum(int(level.get("quantity") or 0) for level in buy_depth)
        sell_qty = sum(int(level.get("quantity") or 0) for level in sell_depth)
        imbalance = (buy_qty - sell_qty) / (buy_qty + sell_qty) if buy_qty + sell_qty > 0 else None
        return {
            "symbol": symbol,
            "price": row.get("last_price"),
            "ltp": row.get("last_price"),
            "last_price": row.get("last_price"),
            "last_quantity": row.get("last_quantity"),
            "last_trade_time": row.get("last_trade_time"),
            "average_price": row.get("average_price"),
            "volume": row.get("volume"),
            "oi": row.get("oi"),
            "oi_day_high": row.get("oi_day_high"),
            "oi_day_low": row.get("oi_day_low"),
            "buy_quantity": row.get("buy_quantity"),
            "sell_quantity": row.get("sell_quantity"),
            "bid": best_bid.get("price"),
            "ask": best_ask.get("price"),
            "bid_qty": best_bid.get("quantity"),
            "ask_qty": best_ask.get("quantity"),
            "depth_buy_qty": buy_qty,
            "depth_sell_qty": sell_qty,
            "imbalance": imbalance,
            "depth": depth,
            # Dhan's ohlc.close is PREVIOUS day's settlement — NOT today's close.
            # Extract fields individually with correct labels to avoid confusion.
            "day_open": (row.get("ohlc") or {}).get("open"),
            "day_high": (row.get("ohlc") or {}).get("high"),
            "day_low": (row.get("ohlc") or {}).get("low"),
            "prev_close": (row.get("ohlc") or {}).get("close"),
            "net_change": row.get("net_change"),
            "ts": datetime.now().isoformat(),
            "source": "dhan_quote",
            "security_id": inst.security_id,
            "exchange_segment": inst.exchange_segment,
        }

    def modify_order(
        self,
        order_id: str,
        quantity: Optional[int] = None,
        price: Optional[float] = None,
        trigger_price: Optional[float] = None,
        order_type: Optional[OrderType] = None,
    ) -> OrderResponse:
        if not self.is_connected and not self.authenticate():
            return OrderResponse(order_id=order_id, status=OrderStatus.ERROR, message="Not connected")

        payload = {
            "dhanClientId": self._client_id,
            "orderId": order_id,
            "orderType": _ORDER_TYPE_MAP.get(order_type, "MARKET") if order_type else None,
            "quantity": quantity,
            "price": price,
            "triggerPrice": trigger_price,
            "disclosedQuantity": 0,
            "validity": "DAY",
        }
        payload = {k: v for k, v in payload.items() if v is not None}
        try:
            resp = self._request("PUT", f"/orders/{order_id}", json=payload)
            data = _safe_json(resp)
            if not resp.ok:
                return OrderResponse(order_id=order_id, status=OrderStatus.ERROR, message=_error_message(data, resp.text), raw=data)
            return OrderResponse(order_id=order_id, status=OrderStatus.OPEN, message="Modified", raw=data)
        except Exception as exc:
            return OrderResponse(order_id=order_id, status=OrderStatus.ERROR, message=str(exc))

    def cancel_order(self, order_id: str) -> OrderResponse:
        if not self.is_connected and not self.authenticate():
            return OrderResponse(order_id=order_id, status=OrderStatus.ERROR, message="Not connected")
        try:
            resp = self._request("DELETE", f"/orders/{order_id}")
            data = _safe_json(resp)
            if not resp.ok:
                return OrderResponse(order_id=order_id, status=OrderStatus.ERROR, message=_error_message(data, resp.text), raw=data)
            return OrderResponse(order_id=order_id, status=OrderStatus.CANCELLED, message="Cancelled", raw=data)
        except Exception as exc:
            return OrderResponse(order_id=order_id, status=OrderStatus.ERROR, message=str(exc))

    # ── Position & Order Queries ──────────────────────────────────────

    def get_positions(self) -> list[Position]:
        if not self.is_connected and not self.authenticate():
            return []
        try:
            resp = self._request("GET", "/positions")
            data = _safe_json(resp)
            if not resp.ok:
                logger.warning(f"Dhan positions failed: {data}")
                return []
            rows = data if isinstance(data, list) else data.get("data", [])
            positions: list[Position] = []
            for row in rows or []:
                qty = int(float(row.get("netQty") or row.get("netQuantity") or row.get("quantity") or 0))
                if qty == 0:
                    continue
                security_id = str(row.get("securityId") or row.get("security_id") or "").strip()
                display_symbol = str(row.get("tradingSymbol") or row.get("displayName") or "").strip()
                positions.append(Position(
                    symbol=f"DHAN:{security_id}" if security_id else display_symbol,
                    exchange="NFO",
                    quantity=qty,
                    average_price=float(row.get("buyAvg") or row.get("averagePrice") or 0),
                    last_price=float(row.get("ltp") or row.get("lastTradedPrice") or 0),
                    pnl=float(row.get("realizedProfit") or row.get("unrealizedProfit") or row.get("pnl") or 0),
                    product=ProductType.MIS,
                    order_id=str(row.get("orderId") or ""),
                ))
            return positions
        except Exception as exc:
            logger.warning(f"Dhan positions error: {exc}")
            return []

    def get_order_status(self, order_id: str) -> OrderResponse:
        if not self.is_connected and not self.authenticate():
            return OrderResponse(order_id=order_id, status=OrderStatus.ERROR, message="Not connected")
        try:
            resp = self._request("GET", f"/orders/{order_id}")
            data = _safe_json(resp)
            if not resp.ok:
                return OrderResponse(order_id=order_id, status=OrderStatus.ERROR, message=_error_message(data, resp.text), raw=data)
            row = data[0] if isinstance(data, list) and data else data
            status_raw = str(row.get("orderStatus") or row.get("status") or "").upper()
            return OrderResponse(
                order_id=order_id,
                status=_STATUS_MAP.get(status_raw, OrderStatus.PENDING),
                filled_quantity=int(float(row.get("filledQty") or row.get("tradedQty") or 0)),
                average_price=float(row.get("averageTradedPrice") or row.get("avgTradedPrice") or row.get("price") or 0),
                message=status_raw,
                raw=row,
            )
        except Exception as exc:
            return OrderResponse(order_id=order_id, status=OrderStatus.ERROR, message=str(exc))

    def get_orders_today(self) -> list[OrderResponse]:
        if not self.is_connected and not self.authenticate():
            return []
        try:
            resp = self._request("GET", "/orders")
            data = _safe_json(resp)
            if not resp.ok:
                logger.warning(f"Dhan orders failed: {data}")
                return []
            rows = data if isinstance(data, list) else data.get("data", [])
            orders = []
            for row in rows or []:
                order_id = str(row.get("orderId") or row.get("orderNo") or "")
                status_raw = str(row.get("orderStatus") or row.get("status") or "PENDING").upper()
                orders.append(OrderResponse(
                    order_id=order_id,
                    status=_STATUS_MAP.get(status_raw, OrderStatus.PENDING),
                    filled_quantity=int(float(row.get("filledQty") or row.get("tradedQty") or 0)),
                    average_price=float(row.get("averageTradedPrice") or row.get("avgTradedPrice") or 0),
                    message=status_raw,
                    raw=row,
                ))
            return orders
        except Exception as exc:
            logger.warning(f"Dhan orders error: {exc}")
            return []

    # ── Safety ────────────────────────────────────────────────────────

    def kill_switch(self) -> list[OrderResponse]:
        responses: list[OrderResponse] = []

        for order in self.get_orders_today():
            if order.status in (OrderStatus.PENDING, OrderStatus.OPEN):
                responses.append(self.cancel_order(order.order_id))

        for pos in self.get_positions():
            if pos.quantity > 0:
                responses.append(self.sell(pos.symbol, pos.quantity, tag="KILL_SWITCH"))
            elif pos.quantity < 0:
                responses.append(self.buy(pos.symbol, abs(pos.quantity), tag="KILL_SWITCH"))

        logger.warning(f"Dhan KILL SWITCH attempted {len(responses)} broker action(s)")
        return responses


def _safe_json(resp: requests.Response):
    try:
        return resp.json()
    except Exception:
        return {}


def _error_message(payload, fallback: str = "") -> str:
    if isinstance(payload, dict):
        return (
            payload.get("errorMessage")
            or payload.get("message")
            or payload.get("errorCode")
            or str(payload)
        )
    return fallback[:300] or "Dhan API error"
