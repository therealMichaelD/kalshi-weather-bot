from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

from kalshi_bot.config import AppConfig
from kalshi_bot.domain import MarketState, OrderBookTop, PositionState, RunMode, Side, SignalDecision
from kalshi_bot.execution.engine import ExecutionEngine
from kalshi_bot.risk.manager import RiskContext, RiskManager


def _config() -> AppConfig:
    return AppConfig.model_validate(
        {
            "kalshi": {"environment": "demo"},
            "universe": {"series_ticker": "KXHIGHNY"},
        }
    )


def test_execution_engine_plans_entry_order() -> None:
    config = _config()
    engine = ExecutionEngine(config)
    risk_manager = RiskManager(config.risk, config.execution, config.strategy)
    market = MarketState(
        ticker="TEST",
        event_ticker=None,
        series_ticker="KXHIGHNY",
        title=None,
        status="open",
        close_time=datetime.now(UTC) + timedelta(hours=2),
        last_price=Decimal("0.50"),
        yes_bid=Decimal("0.49"),
        yes_ask=Decimal("0.53"),
        no_bid=Decimal("0.47"),
        no_ask=Decimal("0.51"),
        volume_fp=Decimal("1000"),
        open_interest_fp=Decimal("600"),
        liquidity_dollars=Decimal("100"),
        tick_size=Decimal("0.01"),
        orderbook_top=OrderBookTop(
            ticker="TEST",
            best_yes_bid=Decimal("0.49"),
            best_yes_ask=Decimal("0.52"),
            best_no_bid=Decimal("0.48"),
            best_no_ask=Decimal("0.51"),
        ),
    )
    signal = SignalDecision(
        ticker="TEST",
        generated_at=datetime.now(UTC),
        score=Decimal("1.0"),
        fair_yes_price=Decimal("0.57"),
        reference_yes_price=Decimal("0.50"),
        desired_side=Side.YES,
        edge_cents=Decimal("5"),
        should_trade=True,
        aggressive=False,
        reasons={},
    )
    risk = risk_manager.evaluate(
        signal,
        market,
        PositionState.flat("TEST"),
        RiskContext(mode=RunMode.DRY_RUN, open_market_count=0, total_notional_cents=0, daily_realized_pnl_cents=0, has_stale_data=False),
    )
    intents = engine.plan_orders(signal, market, PositionState.flat("TEST"), risk, run_id="testrun")
    assert len(intents) == 1
    assert intents[0].side == Side.YES
    assert intents[0].action.value == "buy"
