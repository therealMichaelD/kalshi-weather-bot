from __future__ import annotations

import asyncio
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, AsyncIterator

import websockets
from websockets.client import ClientConnection

from ..config import AppConfig
from ..domain import OrderBookTop
from ..utils import parse_datetime, reciprocal_price, to_decimal
from .auth import AuthContext, RequestSigner

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class WSSubscription:
    channels: list[str]
    market_tickers: list[str] | None = None


class OrderBookBook:
    def __init__(self, ticker: str) -> None:
        self.ticker = ticker
        self.yes_levels: dict[Decimal, Decimal] = {}
        self.no_levels: dict[Decimal, Decimal] = {}
        self.seq: int | None = None
        self.updated_at = datetime.now(UTC)

    def apply_snapshot(self, payload: dict[str, Any], seq: int | None = None) -> OrderBookTop:
        self.yes_levels = {to_decimal(price) or Decimal("0"): to_decimal(size) or Decimal("0") for price, size in payload.get("yes_dollars_fp", [])}
        self.no_levels = {to_decimal(price) or Decimal("0"): to_decimal(size) or Decimal("0") for price, size in payload.get("no_dollars_fp", [])}
        self.seq = seq
        self.updated_at = datetime.now(UTC)
        return self.top()

    def apply_delta(self, payload: dict[str, Any], seq: int | None = None) -> OrderBookTop:
        price = to_decimal(payload["price_dollars"]) or Decimal("0")
        delta = to_decimal(payload["delta_fp"]) or Decimal("0")
        book = self.yes_levels if payload["side"] == "yes" else self.no_levels
        next_size = book.get(price, Decimal("0")) + delta
        if next_size <= 0:
            book.pop(price, None)
        else:
            book[price] = next_size
        self.seq = seq
        self.updated_at = parse_datetime(payload.get("ts")) or datetime.now(UTC)
        return self.top()

    def top(self) -> OrderBookTop:
        yes_levels = sorted(self.yes_levels.items(), key=lambda item: item[0])
        no_levels = sorted(self.no_levels.items(), key=lambda item: item[0])
        return OrderBookTop.from_levels(self.ticker, yes_levels, no_levels, updated_at=self.updated_at)


class KalshiWebSocketClient:
    def __init__(self, config: AppConfig, raw_event_logger: Any | None = None) -> None:
        if not config.kalshi.api_key_id or not config.kalshi.private_key_path:
            raise ValueError("Kalshi websocket client requires API credentials")
        self.config = config
        self.auth = AuthContext(config.kalshi.api_key_id, config.kalshi.private_key_path)
        self.signer = RequestSigner(self.auth)
        self.raw_event_logger = raw_event_logger
        self._message_id = 1
        self._books: dict[str, OrderBookBook] = defaultdict(lambda: OrderBookBook("UNKNOWN"))
        self._connection: ClientConnection | None = None

    def _headers(self) -> dict[str, str]:
        timestamp_ms = str(int(datetime.now(UTC).timestamp() * 1000))
        return self.signer.build_headers(timestamp_ms, "GET", "/trade-api/ws/v2")

    def _next_id(self) -> int:
        message_id = self._message_id
        self._message_id += 1
        return message_id

    @staticmethod
    def build_subscribe_message(message_id: int, subscription: WSSubscription) -> dict[str, Any]:
        payload: dict[str, Any] = {"id": message_id, "cmd": "subscribe", "params": {"channels": subscription.channels}}
        if subscription.market_tickers:
            if len(subscription.market_tickers) == 1:
                payload["params"]["market_ticker"] = subscription.market_tickers[0]
            else:
                payload["params"]["market_tickers"] = subscription.market_tickers
        return payload

    async def _connect(self) -> ClientConnection:
        return await websockets.connect(self.config.kalshi.websocket_url, additional_headers=self._headers())

    async def update_subscription(self, *, add_markets: list[str] | None = None, delete_markets: list[str] | None = None, sid: int | None = None, get_snapshot: bool = False) -> None:
        if self._connection is None:
            raise RuntimeError("No websocket connection available")
        actions = []
        if add_markets:
            actions.append(("add_markets", add_markets))
        if delete_markets:
            actions.append(("delete_markets", delete_markets))
        if get_snapshot and add_markets:
            actions.append(("get_snapshot", add_markets))
        for action, markets in actions:
            message = {
                "id": self._next_id(),
                "cmd": "update_subscription",
                "params": {"sids": [sid] if sid is not None else [], action: markets},
            }
            await self._connection.send(json.dumps(message))

    async def stream(self, subscriptions: list[WSSubscription], stop_event: asyncio.Event | None = None) -> AsyncIterator[dict[str, Any]]:
        backoff = 1.0
        while stop_event is None or not stop_event.is_set():
            try:
                connection = await self._connect_or_stop(stop_event)
                if connection is None:
                    break
                async with connection as websocket:
                    self._connection = websocket
                    for subscription in subscriptions:
                        await websocket.send(json.dumps(self.build_subscribe_message(self._next_id(), subscription)))
                    backoff = 1.0
                    while stop_event is None or not stop_event.is_set():
                        raw = await self._recv_or_stop(websocket, stop_event)
                        if raw is None:
                            break
                        payload = json.loads(raw)
                        if self.raw_event_logger is not None:
                            self.raw_event_logger.write(payload.get("type", "unknown"), payload)
                        payload = self._attach_orderbook_top(payload)
                        yield payload
                        if stop_event is not None and stop_event.is_set():
                            break
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # pragma: no cover - exercised in integration paths
                LOGGER.warning("WebSocket disconnected, retrying", extra={"error": str(exc), "backoff": backoff})
                if not await self._sleep_or_stop(backoff, stop_event):
                    break
                backoff = min(backoff * 2, 16.0)
            finally:
                self._connection = None

    async def _connect_or_stop(self, stop_event: asyncio.Event | None) -> ClientConnection | None:
        if stop_event is None:
            return await self._connect()
        connect_task = asyncio.create_task(self._connect())
        stop_task = asyncio.create_task(stop_event.wait())
        done, pending = await asyncio.wait({connect_task, stop_task}, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if stop_task in done and stop_task.result():
            return None
        return connect_task.result()

    @staticmethod
    async def _recv_or_stop(websocket: ClientConnection, stop_event: asyncio.Event | None) -> str | bytes | None:
        if stop_event is None:
            return await websocket.recv()

        recv_task = asyncio.create_task(websocket.recv())
        stop_task = asyncio.create_task(stop_event.wait())
        done, pending = await asyncio.wait({recv_task, stop_task}, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if stop_task in done and stop_task.result():
            return None
        return recv_task.result()

    @staticmethod
    async def _sleep_or_stop(seconds: float, stop_event: asyncio.Event | None) -> bool:
        if stop_event is None:
            await asyncio.sleep(seconds)
            return True
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=seconds)
            return False
        except TimeoutError:
            return True

    def _attach_orderbook_top(self, payload: dict[str, Any]) -> dict[str, Any]:
        msg_type = payload.get("type")
        if msg_type not in {"orderbook_snapshot", "orderbook_delta"}:
            return payload
        market_ticker = payload["msg"]["market_ticker"]
        if market_ticker not in self._books:
            self._books[market_ticker] = OrderBookBook(market_ticker)
        book = self._books[market_ticker]
        if msg_type == "orderbook_snapshot":
            top = book.apply_snapshot(payload["msg"], payload.get("seq"))
        else:
            top = book.apply_delta(payload["msg"], payload.get("seq"))
        payload["orderbook_top"] = {
            "best_yes_bid": str(top.best_yes_bid) if top.best_yes_bid is not None else None,
            "best_yes_ask": str(top.best_yes_ask) if top.best_yes_ask is not None else None,
            "best_no_bid": str(top.best_no_bid) if top.best_no_bid is not None else None,
            "best_no_ask": str(top.best_no_ask) if top.best_no_ask is not None else None,
        }
        return payload
