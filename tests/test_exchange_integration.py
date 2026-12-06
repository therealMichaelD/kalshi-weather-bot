from __future__ import annotations

import asyncio
import copy
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kalshi_bot.clients.websocket import KalshiWebSocketClient
from kalshi_bot.config import AppConfig
from kalshi_bot.data.market_data import LiveMarketDataCache
from kalshi_bot.domain import MarketState, RunMode
from kalshi_bot.runner import BotRunner
from kalshi_bot.storage.sqlite import SQLiteStore


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "kalshi" / "exchange_session.json"


def _load_exchange_session() -> dict[str, Any]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _config(tmp_path: Path, series_ticker: str) -> AppConfig:
    return AppConfig.model_validate(
        {
            "kalshi": {"environment": "demo"},
            "universe": {
                "series_ticker": series_ticker,
                "refresh_interval_seconds": 0,
                "min_volume_fp": "0",
                "min_open_interest_fp": "0",
            },
            "storage": {
                "database_path": tmp_path / "kalshi_test.db",
                "raw_event_log_dir": tmp_path / "raw_events",
            },
        }
    )


class FakeRestClient:
    def __init__(self, market: dict[str, Any], orderbook: dict[str, Any]) -> None:
        self.market = market
        self.orderbook = orderbook
        self.market_calls: list[dict[str, Any]] = []
        self.orderbook_calls: list[str] = []

    async def get_markets(self, **params: Any) -> list[dict[str, Any]]:
        self.market_calls.append(params)
        return [copy.deepcopy(self.market)]

    async def get_market_orderbook(self, ticker: str) -> dict[str, Any]:
        self.orderbook_calls.append(ticker)
        return copy.deepcopy(self.orderbook)

    async def aclose(self) -> None:
        return None


async def _run_polling_once(runner: BotRunner) -> dict[str, Any]:
    return await runner._run_polling(asyncio.Event())


async def _replay_events(runner: BotRunner, cache: LiveMarketDataCache, events: list[dict[str, Any]]) -> None:
    for event in events:
        await runner._handle_event(RunMode.DRY_RUN, cache, copy.deepcopy(event))


def test_polling_mode_parses_rest_orderbook_fixture(tmp_path: Path) -> None:
    session = _load_exchange_session()
    config = _config(tmp_path, session["rest"]["market"]["series_ticker"])
    store = SQLiteStore(config.storage.database_path)
    runner = BotRunner(config, store)
    original_rest = runner.rest
    fake_rest = FakeRestClient(session["rest"]["market"], session["rest"]["orderbook"])
    market = MarketState.from_api(session["rest"]["market"], series_ticker=config.universe.series_ticker)
    runner.rest = fake_rest
    runner.universe.filter_markets = lambda markets: [market]

    try:
        asyncio.run(original_rest.aclose())
        summary = asyncio.run(_run_polling_once(runner))

        assert summary["orders_created"] == 0
        assert fake_rest.market_calls == [{"series_ticker": config.universe.series_ticker, "status": "open"}]
        assert fake_rest.orderbook_calls == [market.ticker]
        assert market.orderbook_top is not None
        assert str(market.orderbook_top.best_yes_bid) == "0.4500"
        assert str(market.orderbook_top.best_yes_ask) == "0.4700"
        assert str(market.orderbook_top.best_no_bid) == "0.5300"
        assert str(market.orderbook_top.best_no_ask) == "0.5500"
        assert [payload["ticker"] for payload in store.list_markets(config.universe.series_ticker)] == [market.ticker]
    finally:
        store.close()


def test_websocket_client_attaches_orderbook_top_from_exchange_frames() -> None:
    session = _load_exchange_session()
    client = object.__new__(KalshiWebSocketClient)
    client._books = {}

    snapshot = client._attach_orderbook_top(copy.deepcopy(session["ws"]["events"][1]))
    delta = client._attach_orderbook_top(copy.deepcopy(session["ws"]["events"][2]))

    assert snapshot["orderbook_top"] == {
        "best_yes_bid": "0.4500",
        "best_yes_ask": "0.4700",
        "best_no_bid": "0.5300",
        "best_no_ask": "0.5500",
    }
    assert delta["orderbook_top"] == {
        "best_yes_bid": "0.4600",
        "best_yes_ask": "0.4700",
        "best_no_bid": "0.5300",
        "best_no_ask": "0.5400",
    }


def test_websocket_receive_wakes_up_when_stop_event_is_set() -> None:
    class BlockingWebSocket:
        async def recv(self) -> str:
            await asyncio.sleep(10)
            return "{}"

    async def scenario() -> None:
        stop_event = asyncio.Event()
        asyncio.get_running_loop().call_soon(stop_event.set)
        result = await asyncio.wait_for(KalshiWebSocketClient._recv_or_stop(BlockingWebSocket(), stop_event), timeout=1)
        assert result is None

    asyncio.run(scenario())


def test_websocket_retry_sleep_wakes_up_when_stop_event_is_set() -> None:
    async def scenario() -> None:
        stop_event = asyncio.Event()
        asyncio.get_running_loop().call_soon(stop_event.set)
        result = await asyncio.wait_for(KalshiWebSocketClient._sleep_or_stop(10, stop_event), timeout=1)
        assert result is False

    asyncio.run(scenario())


def test_live_cache_refreshes_market_timestamp_from_orderbook_events(tmp_path: Path) -> None:
    session = _load_exchange_session()
    config = _config(tmp_path, session["rest"]["market"]["series_ticker"])
    store = SQLiteStore(config.storage.database_path)
    cache = LiveMarketDataCache(config, store)
    cache.seed_markets([session["rest"]["market"]])

    try:
        ticker = session["rest"]["market"]["ticker"]
        market = cache.markets[ticker]
        market.updated_at = datetime(2000, 1, 1, tzinfo=UTC)

        top = cache.update_orderbook_delta(copy.deepcopy(session["ws"]["events"][2]["msg"]))

        assert market.orderbook_top == top
        assert market.updated_at == top.updated_at
    finally:
        store.close()


def test_live_cache_refreshes_market_timestamp_from_trade_events(tmp_path: Path) -> None:
    session = _load_exchange_session()
    config = _config(tmp_path, session["rest"]["market"]["series_ticker"])
    store = SQLiteStore(config.storage.database_path)
    cache = LiveMarketDataCache(config, store)
    cache.seed_markets([session["rest"]["market"]])

    try:
        ticker = session["rest"]["market"]["ticker"]
        market = cache.markets[ticker]
        market.updated_at = datetime(2000, 1, 1, tzinfo=UTC)

        trade = cache.update_trade(copy.deepcopy(session["ws"]["events"][3]["msg"]))

        assert market.last_price == trade.yes_price
        assert market.updated_at == datetime.fromtimestamp(trade.ts_ms / 1000, tz=UTC)
        candles = store.load_candles(ticker, config.strategy.candle_interval_minutes)
        assert candles.candles[-1].price_close == trade.yes_price
    finally:
        store.close()


def test_runner_replays_exchange_websocket_flow(tmp_path: Path) -> None:
    session = _load_exchange_session()
    config = _config(tmp_path, session["rest"]["market"]["series_ticker"])
    store = SQLiteStore(config.storage.database_path)
    runner = BotRunner(config, store)
    original_rest = runner.rest
    cache = LiveMarketDataCache(config, store)
    cache.seed_markets([session["rest"]["market"]])
    evaluations: list[str] = []

    async def fake_maybe_evaluate(mode: RunMode, cache_obj: LiveMarketDataCache, ticker: str) -> None:
        evaluations.append(f"{mode.value}:{ticker}:{cache_obj.markets[ticker].reference_yes_price}")

    runner._maybe_evaluate_market = fake_maybe_evaluate

    try:
        asyncio.run(original_rest.aclose())
        asyncio.run(_replay_events(runner, cache, session["ws"]["events"]))

        ticker = session["rest"]["market"]["ticker"]
        market = cache.markets[ticker]
        position = store.get_position(ticker)
        trades = store.load_recent_trades(ticker, 0)
        open_orders = store.list_open_orders(ticker)

        assert len(evaluations) == 4
        assert runner.metrics.fills == 1
        assert str(market.last_price) == "0.4600"
        assert str(market.yes_bid) == "0.4500"
        assert market.orderbook_top is not None
        assert str(market.orderbook_top.best_yes_bid) == "0.4600"
        assert str(market.orderbook_top.best_yes_ask) == "0.4700"
        assert str(market.reference_yes_price) == "0.4650"
        assert len(trades) == 1
        assert str(trades[0].yes_price) == "0.4600"
        assert trades[0].ts_ms == 1776977043000
        assert len(open_orders) == 1
        assert open_orders[0]["client_order_id"] == "my-order-1"
        assert position.side is not None and position.side.value == "yes"
        assert str(position.position_fp) == "100.00"
        assert str(position.position_cost_dollars) == "50.0000"
        assert str(position.realized_pnl_dollars) == "10.0000"
    finally:
        store.close()


def test_runner_tracked_tickers_ignore_historical_market_rows(tmp_path: Path) -> None:
    config = _config(tmp_path, "KXHIGHNY")
    store = SQLiteStore(config.storage.database_path)
    runner = BotRunner(config, store)
    original_rest = runner.rest

    try:
        store.save_markets(
            [
                {
                    "ticker": "KXHIGHNY-25JAN01-T47",
                    "series_ticker": "KXHIGHNY",
                    "status": "settled",
                }
            ],
            "KXHIGHNY",
        )

        assert runner._tracked_tickers() == set()

        runner.active_tickers = {"KXHIGHNY-26APR23-T68"}
        assert runner._tracked_tickers() == {"KXHIGHNY-26APR23-T68"}
    finally:
        asyncio.run(original_rest.aclose())
        store.close()
