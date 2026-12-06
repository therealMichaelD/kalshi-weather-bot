from __future__ import annotations

import asyncio
from decimal import Decimal

import pytest

from kalshi_bot.config import AppConfig
from kalshi_bot.domain import Side
from kalshi_bot.execution.order_probe import OrderProbeError, run_demo_order_probe
from kalshi_bot.storage.sqlite import SQLiteStore


def _config(*, environment: str = "demo", allow_live_orders: bool = True) -> AppConfig:
    return AppConfig.model_validate(
        {
            "kalshi": {
                "environment": environment,
                "allow_live_orders": allow_live_orders,
                "api_key_id": "demo-key",
                "private_key_path": "/tmp/demo-private-key.pem",
            },
            "universe": {"series_ticker": "KXHIGHNY"},
        }
    )


class FakeProbeRestClient:
    def __init__(self, *, yes_ask: str = "0.2000") -> None:
        self.market = {
            "ticker": "KXHIGHNY-26APR25-B60.5",
            "event_ticker": "KXHIGHNY-26APR25",
            "series_ticker": "KXHIGHNY",
            "title": "Weather probe",
            "status": "open",
            "close_time": "2026-04-25T23:59:00Z",
            "last_price_dollars": "0.1200",
            "yes_bid_dollars": "0.1000",
            "yes_ask_dollars": yes_ask,
            "no_bid_dollars": f"{1 - float(yes_ask):.4f}",
            "no_ask_dollars": "0.9000",
            "volume_fp": "100.00",
            "open_interest_fp": "50.00",
            "liquidity_dollars": "100.00",
            "tick_size": "0.01",
        }
        self.orderbook = {
            "orderbook_fp": {
                "yes_dollars": [["0.1000", "20.00"]],
                "no_dollars": [[f"{1 - float(yes_ask):.4f}", "30.00"]],
            }
        }
        self.created_payloads: list[dict] = []
        self.cancelled_order_ids: list[str] = []
        self.order: dict | None = None

    async def get_market(self, ticker: str) -> dict:
        assert ticker == self.market["ticker"]
        return {"market": self.market}

    async def get_market_orderbook(self, ticker: str) -> dict:
        assert ticker == self.market["ticker"]
        return {"orderbook": self.orderbook}

    async def create_order(self, payload: dict) -> dict:
        self.created_payloads.append(payload)
        self.order = {
            "order_id": "ord-probe-1",
            "ticker": payload["ticker"],
            "client_order_id": payload["client_order_id"],
            "status": "resting",
            "side": payload["side"],
            "action": payload["action"],
            "yes_price_dollars": payload.get("yes_price_dollars"),
            "no_price_dollars": payload.get("no_price_dollars"),
            "fill_count_fp": "0.00",
            "remaining_count_fp": payload["count_fp"],
            "initial_count_fp": payload["count_fp"],
            "created_time": "2026-04-24T12:00:00Z",
        }
        return {"order": self.order}

    async def get_orders(self, **params) -> list[dict]:
        if self.order and self.order["status"] == "resting":
            return [self.order]
        return []

    async def get_fills(self, **params) -> list[dict]:
        return []

    async def cancel_order(self, order_id: str) -> dict:
        self.cancelled_order_ids.append(order_id)
        assert self.order is not None
        self.order = {**self.order, "status": "canceled", "remaining_count_fp": "0.00", "last_update_time": "2026-04-24T12:00:01Z"}
        return {"order": self.order}


def test_demo_order_probe_creates_reconciles_and_cancels(tmp_path) -> None:
    store = SQLiteStore(tmp_path / "probe.db")
    rest = FakeProbeRestClient()
    try:
        report = asyncio.run(
            run_demo_order_probe(
                _config(),
                rest,
                store,
                ticker="KXHIGHNY-26APR25-B60.5",
                side=Side.YES,
                price=Decimal("0.0100"),
                count_fp=Decimal("1.00"),
            )
        )

        assert report["status"] == "ok"
        assert report["created"] is True
        assert report["resting_after_create"] is True
        assert report["cancelled"] is True
        assert report["resting_after_cancel"] is False
        assert rest.created_payloads[0]["post_only"] is True
        assert rest.created_payloads[0]["yes_price_dollars"] == "0.0100"
        assert rest.cancelled_order_ids == ["ord-probe-1"]
        assert store.list_open_orders("KXHIGHNY-26APR25-B60.5") == []
    finally:
        store.close()


def test_demo_order_probe_refuses_crossing_price(tmp_path) -> None:
    store = SQLiteStore(tmp_path / "probe.db")
    rest = FakeProbeRestClient(yes_ask="0.2000")
    try:
        with pytest.raises(OrderProbeError, match="would cross"):
            asyncio.run(
                run_demo_order_probe(
                    _config(),
                    rest,
                    store,
                    ticker="KXHIGHNY-26APR25-B60.5",
                    side=Side.YES,
                    price=Decimal("0.2000"),
                    count_fp=Decimal("1.00"),
                )
            )

        assert rest.created_payloads == []
        assert rest.cancelled_order_ids == []
    finally:
        store.close()


def test_demo_order_probe_requires_demo_allow_live_orders(tmp_path) -> None:
    store = SQLiteStore(tmp_path / "probe.db")
    rest = FakeProbeRestClient()
    try:
        with pytest.raises(OrderProbeError, match="allow_live_orders"):
            asyncio.run(
                run_demo_order_probe(
                    _config(allow_live_orders=False),
                    rest,
                    store,
                    ticker="KXHIGHNY-26APR25-B60.5",
                    side=Side.YES,
                    price=Decimal("0.0100"),
                    count_fp=Decimal("1.00"),
                )
            )
        with pytest.raises(OrderProbeError, match="demo environment"):
            asyncio.run(
                run_demo_order_probe(
                    _config(environment="prod"),
                    rest,
                    store,
                    ticker="KXHIGHNY-26APR25-B60.5",
                    side=Side.YES,
                    price=Decimal("0.0100"),
                    count_fp=Decimal("1.00"),
                )
            )

        assert rest.created_payloads == []
    finally:
        store.close()
