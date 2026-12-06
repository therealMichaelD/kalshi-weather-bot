from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from decimal import Decimal

from kalshi_bot.config import AppConfig
from kalshi_bot.domain import MarketState, OrderBookTop, RiskDecision, RunMode, Side, SignalDecision
from kalshi_bot.runner import BotRunner
from kalshi_bot.storage.sqlite import SQLiteStore


def _config(tmp_path) -> AppConfig:
    return AppConfig.model_validate(
        {
            "kalshi": {"environment": "demo"},
            "universe": {"series_ticker": "KXHIGHNY"},
            "storage": {
                "database_path": str(tmp_path / "kalshi_bot.db"),
                "raw_event_log_dir": str(tmp_path / "raw_events"),
            },
        }
    )


class _FakeRestClient:
    def __init__(self, *, positions: list[dict], orders: list[dict], fills: list[dict]) -> None:
        self.positions = positions
        self.orders = orders
        self.fills = fills

    async def get_positions(self, **params):
        return self.positions

    async def get_orders(self, **params):
        return self.orders

    async def get_fills(self, **params):
        return self.fills

    async def get_balance(self, **params):
        return {"balance": 10000, "portfolio_value": 0}


def test_position_from_rest_falls_back_to_exposure_when_fill_history_is_incomplete() -> None:
    payload = {
        "ticker": "TEST",
        "position_fp": "2.00",
        "market_exposure_dollars": "1.2000",
        "realized_pnl_dollars": "0.1500",
        "fees_paid_dollars": "0.0200",
        "last_updated_ts": "2026-04-23T16:00:00Z",
    }
    fills = [
        {
            "fill_id": "fill-1",
            "order_id": "ord-1",
            "ticker": "TEST",
            "market_ticker": "TEST",
            "side": "yes",
            "action": "buy",
            "count_fp": "1.00",
            "yes_price_dollars": "0.4000",
            "created_time": "2026-04-23T15:00:00Z",
            "ts": 1763929200,
        }
    ]

    position = BotRunner._position_from_rest("TEST", payload, fills)

    assert position.side == Side.YES
    assert position.position_fp == Decimal("2.00")
    assert position.average_price == Decimal("0.6000")
    assert position.opened_at is None
    assert position.realized_pnl_dollars == Decimal("0.1500")


def test_finalize_missing_order_marks_terminal_status() -> None:
    order = {
        "order_id": "ord-1",
        "ticker": "TEST",
        "status": "resting",
        "side": "yes",
        "action": "buy",
        "fill_count_fp": "0.00",
        "remaining_count_fp": "2.00",
        "initial_count_fp": "2.00",
    }
    fills = [
        {
            "fill_id": "fill-1",
            "order_id": "ord-1",
            "ticker": "TEST",
            "count_fp": "2.00",
        }
    ]

    completed = BotRunner._finalize_missing_order(order, fills)

    assert completed["status"] == "executed"
    assert Decimal(completed["remaining_count_fp"]) == Decimal("0")
    assert Decimal(completed["fill_count_fp"]) == Decimal("2")


def test_reconcile_portfolio_truth_updates_position_and_clears_stale_open_order(tmp_path) -> None:
    config = _config(tmp_path)
    store = SQLiteStore(tmp_path / "kalshi_bot.db")
    runner = BotRunner(config, store)
    asyncio.run(runner.rest.aclose())
    runner.rest = _FakeRestClient(
        positions=[
            {
                "ticker": "TEST",
                "position_fp": "2.00",
                "market_exposure_dollars": "1.1000",
                "realized_pnl_dollars": "0.0000",
                "fees_paid_dollars": "0.0100",
                "last_updated_ts": "2026-04-23T16:00:00Z",
            }
        ],
        orders=[],
        fills=[
            {
                "fill_id": "fill-1",
                "trade_id": "trade-1",
                "order_id": "ord-1",
                "ticker": "TEST",
                "market_ticker": "TEST",
                "side": "yes",
                "action": "buy",
                "count_fp": "2.00",
                "yes_price_dollars": "0.5500",
                "fee_cost": "0.0100",
                "created_time": "2026-04-23T15:00:00Z",
                "ts": 1763929200,
            }
        ],
    )
    store.save_order(
        {
            "order_id": "ord-1",
            "ticker": "TEST",
            "status": "resting",
            "side": "yes",
            "action": "buy",
            "fill_count_fp": "0.00",
            "remaining_count_fp": "2.00",
            "initial_count_fp": "2.00",
            "created_time": "2026-04-23T15:00:00Z",
        }
    )

    asyncio.run(runner._reconcile_portfolio_truth("TEST"))

    position = store.get_position("TEST")
    order_row = store.connection.execute("SELECT status FROM orders WHERE order_id = ?", ("ord-1",)).fetchone()

    assert position.side == Side.YES
    assert position.position_fp == Decimal("2.00")
    assert position.average_price == Decimal("0.5500")
    assert position.opened_at == datetime(2026, 4, 23, 15, 0, tzinfo=UTC)
    assert store.list_open_orders("TEST") == []
    assert order_row["status"] == "executed"

    store.close()


def test_reconcile_remote_state_ignores_flat_remote_positions_when_tracking(tmp_path) -> None:
    config = _config(tmp_path)
    store = SQLiteStore(tmp_path / "kalshi_bot.db")
    runner = BotRunner(config, store)
    asyncio.run(runner.rest.aclose())
    runner.rest = _FakeRestClient(
        orders=[],
        fills=[],
        positions=[
            {
                "ticker": "KXHIGHNY-25JAN01-T47",
                "position_fp": "0.00",
            },
            {
                "ticker": "KXHIGHNY-26APR23-B72.5",
                "position_fp": "2.00",
                "position_cost_dollars": "1.10",
            },
        ],
    )
    runner.active_tickers = {"KXHIGHNY-26APR23-T68"}

    try:
        payload = asyncio.run(runner._reconcile_remote_state(RunMode.DEMO))
        flat_remote_row = store.connection.execute(
            "SELECT ticker FROM positions WHERE ticker = ?",
            ("KXHIGHNY-25JAN01-T47",),
        ).fetchone()
    finally:
        store.close()

    assert payload["tracked_tickers"] == ["KXHIGHNY-26APR23-B72.5", "KXHIGHNY-26APR23-T68"]
    assert flat_remote_row is None


def test_prime_history_skips_startup_backfill_when_market_cache_is_fresh(tmp_path) -> None:
    config = _config(tmp_path)
    store = SQLiteStore(tmp_path / "kalshi_bot.db")
    store.save_markets(
        [
            {
                "ticker": "KXHIGHNY-26APR23-T68",
                "status": "open",
            }
        ],
        "KXHIGHNY",
    )
    runner = BotRunner(config, store)

    try:
        asyncio.run(runner._prime_history())
        skipped_events = store.latest_run_events(run_id=runner.run_id, event_type="startup_backfill_skipped", limit=1)
    finally:
        asyncio.run(runner.rest.aclose())
        store.close()

    assert skipped_events
    assert skipped_events[0]["payload"]["reason"] == "fresh_cache"


def test_final_summary_compacts_large_reconciliation_payload(tmp_path) -> None:
    config = _config(tmp_path)
    store = SQLiteStore(tmp_path / "kalshi_bot.db")
    runner = BotRunner(config, store)
    tickers = [f"KXHIGHNY-26APR{i:02d}-T68" for i in range(12)]
    runner.last_reconciliation = {
        "tracked_tickers": tickers,
        "remote_order_count": 0,
        "local_order_count": 0,
        "missing_remote_orders": [],
        "unexpected_remote_orders": [],
        "cancelled_unknown_orders": [],
        "mismatched_positions": [],
        "balance": None,
    }

    try:
        summary = runner._build_final_summary(RunMode.DEMO)
    finally:
        asyncio.run(runner.rest.aclose())
        store.close()

    reconciliation = summary["last_reconciliation"]
    assert "tracked_tickers" not in reconciliation
    assert reconciliation["tracked_ticker_count"] == 12
    assert len(reconciliation["tracked_tickers_sample"]) == 10
    assert reconciliation["tracked_tickers_omitted"] == 2


def test_signal_diagnostic_payload_includes_edge_context(tmp_path) -> None:
    config = _config(tmp_path)
    store = SQLiteStore(tmp_path / "kalshi_bot.db")
    runner = BotRunner(config, store)
    now = datetime(2026, 4, 23, 16, 0, tzinfo=UTC)
    market = MarketState(
        ticker="KXHIGHNY-26APR23-T75",
        event_ticker=None,
        series_ticker="KXHIGHNY",
        title=None,
        status="open",
        close_time=None,
        last_price=Decimal("0.5000"),
        yes_bid=Decimal("0.4900"),
        yes_ask=Decimal("0.5300"),
        no_bid=Decimal("0.4700"),
        no_ask=Decimal("0.5100"),
        volume_fp=Decimal("100"),
        open_interest_fp=Decimal("100"),
        liquidity_dollars=Decimal("10"),
        tick_size=Decimal("0.0100"),
        orderbook_top=OrderBookTop(
            ticker="KXHIGHNY-26APR23-T75",
            best_yes_bid=Decimal("0.5000"),
            best_yes_ask=Decimal("0.5200"),
            best_no_bid=Decimal("0.4800"),
            best_no_ask=Decimal("0.5000"),
        ),
    )
    signal = SignalDecision(
        ticker=market.ticker,
        generated_at=now,
        score=Decimal("0.1250"),
        fair_yes_price=Decimal("0.5350"),
        reference_yes_price=Decimal("0.5100"),
        desired_side=None,
        edge_cents=Decimal("1.5000"),
        should_trade=False,
        aggressive=False,
        reasons={"momentum_feature": Decimal("0.1000"), "reason": "below_threshold"},
    )
    risk = RiskDecision(False, "no_trade_signal", Decimal("0"))

    try:
        payload = runner._build_signal_diagnostic_payload(signal, market, risk, now)
    finally:
        asyncio.run(runner.rest.aclose())
        store.close()

    assert payload["ticker"] == market.ticker
    assert payload["risk_reason"] == "no_trade_signal"
    assert payload["edge_cents"] == "1.5000"
    assert payload["edge_threshold_cents"] == "2.0"
    assert payload["fair_yes_price"] == "0.5350"
    assert payload["best_yes_ask"] == "0.5200"
    assert payload["features"]["momentum_feature"] == "0.1000"


def test_final_summary_includes_latest_signal_diagnostics(tmp_path) -> None:
    config = _config(tmp_path)
    store = SQLiteStore(tmp_path / "kalshi_bot.db")
    runner = BotRunner(config, store)
    runner.last_signal_diagnostics = {
        "KXHIGHNY-26APR23-T75": {
            "ticker": "KXHIGHNY-26APR23-T75",
            "risk_reason": "no_trade_signal",
            "edge_cents": "1.5000",
        }
    }

    try:
        summary = runner._build_final_summary(RunMode.DEMO)
    finally:
        asyncio.run(runner.rest.aclose())
        store.close()

    assert summary["latest_signal_diagnostics"] == [
        {
            "ticker": "KXHIGHNY-26APR23-T75",
            "risk_reason": "no_trade_signal",
            "edge_cents": "1.5000",
        }
    ]
