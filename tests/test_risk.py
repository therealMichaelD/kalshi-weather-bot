from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

from kalshi_bot.config import AppConfig
from kalshi_bot.domain import MarketState, PositionState, RiskDecision, RunMode, SignalDecision
from kalshi_bot.risk.manager import RiskContext, RiskManager


def _config() -> AppConfig:
    return AppConfig.model_validate(
        {
            "kalshi": {"environment": "demo"},
            "universe": {"series_ticker": "KXHIGHNY"},
        }
    )


def test_risk_manager_blocks_on_kill_switch() -> None:
    config = _config()
    config.risk.kill_switch = True
    manager = RiskManager(config.risk, config.execution, config.strategy)
    signal = SignalDecision.no_trade("TEST", "kill")
    market = MarketState(
        ticker="TEST",
        event_ticker=None,
        series_ticker="KXHIGHNY",
        title=None,
        status="open",
        close_time=datetime.now(UTC) + timedelta(hours=1),
        last_price=Decimal("0.50"),
        yes_bid=Decimal("0.49"),
        yes_ask=Decimal("0.51"),
        no_bid=Decimal("0.49"),
        no_ask=Decimal("0.51"),
        volume_fp=Decimal("100"),
        open_interest_fp=Decimal("100"),
        liquidity_dollars=Decimal("10"),
        tick_size=Decimal("0.01"),
    )
    decision = manager.evaluate(
        signal,
        market,
        PositionState.flat("TEST"),
        RiskContext(mode=RunMode.DRY_RUN, open_market_count=0, total_notional_cents=0, daily_realized_pnl_cents=0, has_stale_data=False),
    )
    assert decision.allowed is False
    assert decision.reason == "kill_switch"
