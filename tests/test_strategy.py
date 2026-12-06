from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

from kalshi_bot.config import AppConfig
from kalshi_bot.domain import Candle, CandleSeries, MarketState, OrderBookTop, TradePrint
from kalshi_bot.strategy.signals import DirectionalStrategy


def _config() -> AppConfig:
    return AppConfig.model_validate(
        {
            "kalshi": {"environment": "demo"},
            "universe": {"series_ticker": "KXHIGHNY"},
        }
    )


def test_directional_strategy_generates_yes_signal() -> None:
    config = _config()
    strategy = DirectionalStrategy(config.strategy)
    market = MarketState(
        ticker="KXHIGHNY-TEST",
        event_ticker="EVT",
        series_ticker="KXHIGHNY",
        title="Test",
        status="open",
        close_time=datetime.now(UTC) + timedelta(hours=2),
        last_price=Decimal("0.55"),
        yes_bid=Decimal("0.54"),
        yes_ask=Decimal("0.50"),
        no_bid=Decimal("0.44"),
        no_ask=Decimal("0.46"),
        volume_fp=Decimal("1000"),
        open_interest_fp=Decimal("500"),
        liquidity_dollars=Decimal("200"),
        tick_size=Decimal("0.01"),
        orderbook_top=OrderBookTop(
            ticker="KXHIGHNY-TEST",
            best_yes_bid=Decimal("0.54"),
            best_yes_ask=Decimal("0.50"),
            best_no_bid=Decimal("0.44"),
            best_no_ask=Decimal("0.46"),
        ),
    )
    candles = CandleSeries(
        ticker="KXHIGHNY-TEST",
        interval_minutes=1,
        candles=[
            Candle(
                end_period_ts=1_000_000 + i * 60,
                price_open=Decimal("0.40") + Decimal(i) / Decimal("100"),
                price_low=Decimal("0.40") + Decimal(i) / Decimal("100"),
                price_high=Decimal("0.40") + Decimal(i) / Decimal("100"),
                price_close=Decimal("0.40") + Decimal(i) / Decimal("100"),
                price_mean=Decimal("0.40") + Decimal(i) / Decimal("100"),
                yes_bid_close=Decimal("0.39") + Decimal(i) / Decimal("100"),
                yes_ask_close=Decimal("0.41") + Decimal(i) / Decimal("100"),
                volume_fp=Decimal("100") + Decimal(i),
                open_interest_fp=Decimal("50") + Decimal(i),
            )
            for i in range(65)
        ],
    )
    trades = [
        TradePrint(
            ticker="KXHIGHNY-TEST",
            yes_price=Decimal("0.52"),
            no_price=Decimal("0.48"),
            count_fp=Decimal("25"),
            taker_side="yes",
            ts_ms=1_000_000_000 + i,
        )
        for i in range(100)
    ]

    signal = strategy.evaluate(market, trades, candles)
    assert signal.should_trade is True
    assert signal.desired_side is not None
    assert signal.fair_yes_price is not None


def test_directional_strategy_evaluates_sparse_forward_filled_candles() -> None:
    config = _config()
    strategy = DirectionalStrategy(config.strategy)
    market = MarketState(
        ticker="KXHIGHNY-TEST",
        event_ticker="EVT",
        series_ticker="KXHIGHNY",
        title="Test",
        status="open",
        close_time=datetime.now(UTC) + timedelta(hours=2),
        last_price=Decimal("0.23"),
        yes_bid=Decimal("0.22"),
        yes_ask=Decimal("0.24"),
        no_bid=Decimal("0.76"),
        no_ask=Decimal("0.78"),
        volume_fp=Decimal("100"),
        open_interest_fp=Decimal("50"),
        liquidity_dollars=Decimal("20"),
        tick_size=Decimal("0.01"),
    )
    start_ts = 1_000_000
    candles = CandleSeries(
        ticker="KXHIGHNY-TEST",
        interval_minutes=1,
        candles=[
            Candle(
                end_period_ts=start_ts,
                price_open=Decimal("0.20"),
                price_low=Decimal("0.20"),
                price_high=Decimal("0.20"),
                price_close=Decimal("0.20"),
                price_mean=Decimal("0.20"),
                yes_bid_close=Decimal("0.19"),
                yes_ask_close=Decimal("0.21"),
                volume_fp=Decimal("0"),
                open_interest_fp=Decimal("50"),
            ),
            Candle(
                end_period_ts=start_ts + 3600,
                price_open=Decimal("0.23"),
                price_low=Decimal("0.23"),
                price_high=Decimal("0.23"),
                price_close=Decimal("0.23"),
                price_mean=Decimal("0.23"),
                yes_bid_close=Decimal("0.22"),
                yes_ask_close=Decimal("0.24"),
                volume_fp=Decimal("3"),
                open_interest_fp=Decimal("52"),
            ),
        ],
    )

    signal = strategy.evaluate(market, [], candles)

    assert signal.reasons.get("reason") != "insufficient_history"
    assert signal.fair_yes_price is not None
    assert "momentum_feature" in signal.reasons
