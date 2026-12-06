from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from kalshi_bot.backtest import BacktestOrderSimulator, Backtester
from kalshi_bot.config import AppConfig
from kalshi_bot.domain import Action, Candle, CandleSeries, MarketState, OrderBookTop, OrderIntent, Side, TradePrint
from kalshi_bot.monitoring.metrics import RunMetrics


def _config() -> AppConfig:
    return AppConfig.model_validate(
        {
            "kalshi": {"environment": "demo"},
            "universe": {"series_ticker": "KXHIGHNY"},
        }
    )


def _market(bid: str, ask: str, *, bid_size: str, ask_size: str) -> MarketState:
    yes_bid = Decimal(bid)
    yes_ask = Decimal(ask)
    no_bid = Decimal("1") - yes_ask
    no_ask = Decimal("1") - yes_bid
    return MarketState(
        ticker="TEST",
        event_ticker=None,
        series_ticker="KXHIGHNY",
        title="Test Market",
        status="open",
        close_time=datetime.now(UTC) + timedelta(hours=2),
        last_price=((yes_bid + yes_ask) / Decimal("2")).quantize(Decimal("0.0001")),
        yes_bid=yes_bid,
        yes_ask=yes_ask,
        no_bid=no_bid,
        no_ask=no_ask,
        volume_fp=Decimal("1000"),
        open_interest_fp=Decimal("500"),
        liquidity_dollars=Decimal("200"),
        tick_size=Decimal("0.01"),
        orderbook_top=OrderBookTop(
            ticker="TEST",
            best_yes_bid=yes_bid,
            best_yes_ask=yes_ask,
            best_no_bid=no_bid,
            best_no_ask=no_ask,
            best_yes_bid_size=Decimal(bid_size),
            best_yes_ask_size=Decimal(ask_size),
            best_no_bid_size=Decimal(ask_size),
            best_no_ask_size=Decimal(bid_size),
        ),
    )


def _trade(ts: datetime, *, yes_price: str, count: str, taker_side: str) -> TradePrint:
    yes = Decimal(yes_price)
    return TradePrint(
        ticker="TEST",
        yes_price=yes,
        no_price=Decimal("1") - yes,
        count_fp=Decimal(count),
        taker_side=taker_side,
        ts_ms=int(ts.timestamp() * 1000),
    )


def test_backtest_simulator_respects_queue_priority_and_partial_fills() -> None:
    config = _config()
    simulator = BacktestOrderSimulator(
        config,
        {
            "ticker": "TEST",
            "fee_type": "quadratic_with_maker_fees",
        },
    )
    metrics = RunMetrics()
    market = _market("0.49", "0.50", bid_size="2.00", ask_size="4.00")
    now = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

    simulator.reconcile(
        [
            OrderIntent(
                ticker="TEST",
                side=Side.YES,
                action=Action.BUY,
                count_fp=Decimal("5.00"),
                price=Decimal("0.49"),
                post_only=True,
                reduce_only=False,
                time_in_force="good_till_canceled",
                client_order_id="order-1",
                reason="entry",
                aggressive=False,
            )
        ],
        market,
        [],
        now,
        metrics,
    )

    simulator.process_until(now + timedelta(seconds=30), [_trade(now + timedelta(seconds=10), yes_price="0.49", count="1.00", taker_side="no"), _trade(now + timedelta(seconds=20), yes_price="0.49", count="3.00", taker_side="no")], metrics)

    assert simulator.position.position_fp == Decimal("2.00")
    assert simulator.position.average_price == Decimal("0.49")
    assert simulator.position.fees_paid_dollars > Decimal("0")
    assert metrics.fills == 1
    assert len(simulator.orders) == 1
    assert simulator.orders[0].remaining_count_fp == Decimal("3.00")
    assert simulator.orders[0].queue_ahead_fp == Decimal("0.00")


def test_backtest_simulator_waits_for_cancel_before_replacement() -> None:
    config = _config()
    simulator = BacktestOrderSimulator(config, {"ticker": "TEST"})
    metrics = RunMetrics()
    initial_market = _market("0.49", "0.50", bid_size="0.00", ask_size="2.00")
    amended_market = _market("0.51", "0.52", bid_size="0.00", ask_size="2.00")
    now = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

    original_intent = OrderIntent(
        ticker="TEST",
        side=Side.YES,
        action=Action.BUY,
        count_fp=Decimal("5.00"),
        price=Decimal("0.49"),
        post_only=True,
        reduce_only=False,
        time_in_force="good_till_canceled",
        client_order_id="order-1",
        reason="entry",
        aggressive=False,
    )
    simulator.reconcile([original_intent], initial_market, [], now, metrics)
    simulator.process_until(now + timedelta(seconds=5), [], metrics)

    amend_time = now + timedelta(seconds=30)
    amended_intent = OrderIntent(
        ticker="TEST",
        side=Side.YES,
        action=Action.BUY,
        count_fp=Decimal("5.00"),
        price=Decimal("0.51"),
        post_only=True,
        reduce_only=False,
        time_in_force="good_till_canceled",
        client_order_id="order-2",
        reason="entry",
        aggressive=False,
    )
    simulator.reconcile([amended_intent], amended_market, [], amend_time, metrics)
    simulator.process_until(
        amend_time + timedelta(seconds=5),
        [
            _trade(amend_time + timedelta(seconds=1), yes_price="0.49", count="5.00", taker_side="no"),
            _trade(amend_time + timedelta(seconds=4), yes_price="0.51", count="5.00", taker_side="no"),
        ],
        metrics,
    )

    assert metrics.orders_amended == 1
    assert simulator.position.position_fp == Decimal("5.00")
    assert metrics.fills == 1
    assert simulator.orders == []


def test_backtest_simulator_charges_taker_fees_on_partial_ioc_fill() -> None:
    config = _config()
    simulator = BacktestOrderSimulator(config, {"ticker": "TEST"})
    metrics = RunMetrics()
    market = _market("0.49", "0.50", bid_size="3.00", ask_size="2.00")
    now = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

    simulator.reconcile(
        [
            OrderIntent(
                ticker="TEST",
                side=Side.YES,
                action=Action.BUY,
                count_fp=Decimal("5.00"),
                price=Decimal("0.50"),
                post_only=False,
                reduce_only=False,
                time_in_force="immediate_or_cancel",
                client_order_id="ioc-1",
                reason="entry",
                aggressive=True,
            )
        ],
        market,
        [],
        now,
        metrics,
    )
    simulator.process_until(now + timedelta(seconds=5), [], metrics)

    assert simulator.position.position_fp == Decimal("2.00")
    assert simulator.position.average_price == Decimal("0.50")
    assert simulator.position.fees_paid_dollars > Decimal("0")
    assert metrics.fills == 1
    assert simulator.orders == []


def test_backtester_does_not_persist_simulated_positions_to_live_store() -> None:
    class FakeStore:
        def distinct_market_tickers(self, series_ticker: str) -> list[str]:
            return ["TEST"]

        def list_markets(self, series_ticker: str) -> list[dict[str, str]]:
            return [
                {
                    "ticker": "TEST",
                    "series_ticker": series_ticker,
                    "title": "Test Market",
                    "status": "active",
                    "close_time": "2026-01-01T23:00:00+00:00",
                    "last_price_dollars": "0.50",
                    "yes_bid_dollars": "0.49",
                    "yes_ask_dollars": "0.51",
                    "no_bid_dollars": "0.49",
                    "no_ask_dollars": "0.51",
                    "volume_fp": "100.00",
                    "open_interest_fp": "100.00",
                    "tick_size": "0.01",
                }
            ]

        def load_candles(self, ticker: str, interval_minutes: int, start_ts: int, end_ts: int) -> CandleSeries:
            return CandleSeries(
                ticker=ticker,
                interval_minutes=interval_minutes,
                candles=[
                    Candle(
                        end_period_ts=int(datetime(2026, 1, 1, 12, tzinfo=UTC).timestamp()),
                        price_open=Decimal("0.50"),
                        price_low=Decimal("0.49"),
                        price_high=Decimal("0.51"),
                        price_close=Decimal("0.50"),
                        price_mean=Decimal("0.50"),
                        yes_bid_close=Decimal("0.49"),
                        yes_ask_close=Decimal("0.51"),
                        volume_fp=Decimal("100.00"),
                        open_interest_fp=Decimal("100.00"),
                    )
                ],
            )

        def load_recent_trades(self, ticker: str, min_ts_ms: int) -> list[TradePrint]:
            return []

        def save_position(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("backtest must not write simulated positions to the live position table")

    result = Backtester(_config(), FakeStore()).run(date(2026, 1, 1), date(2026, 1, 1))

    assert result.summary["markets_tested"] == 1
