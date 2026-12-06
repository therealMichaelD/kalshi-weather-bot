from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal

from ..config import ExecutionConfig, RiskConfig, StrategyConfig
from ..domain import MarketState, PositionState, RiskDecision, RunMode, SignalDecision, Side
from ..utils import decimal_to_cents


@dataclass(slots=True)
class RiskContext:
    mode: RunMode
    open_market_count: int
    total_notional_cents: int
    daily_realized_pnl_cents: int
    has_stale_data: bool


class RiskManager:
    def __init__(self, risk: RiskConfig, execution: ExecutionConfig, strategy: StrategyConfig) -> None:
        self.risk = risk
        self.execution = execution
        self.strategy = strategy

    def evaluate(
        self,
        signal: SignalDecision,
        market: MarketState,
        position: PositionState,
        context: RiskContext,
    ) -> RiskDecision:
        approved_count = min(self.execution.default_order_size, self.execution.max_order_size, self.risk.max_order_contracts)

        if self.risk.kill_switch:
            return RiskDecision(False, "kill_switch", Decimal("0"), block_new_entries=True, force_flatten=not position.is_flat)

        if context.has_stale_data:
            return RiskDecision(
                allowed=not position.is_flat,
                reason="stale_market_data",
                approved_count_fp=approved_count if not position.is_flat else Decimal("0"),
                reduce_only=not position.is_flat,
                force_flatten=not position.is_flat,
                block_new_entries=True,
            )

        seconds_to_close = market.seconds_to_close
        if seconds_to_close is not None and seconds_to_close <= self.strategy.pre_resolution_buffer_seconds:
            return RiskDecision(
                allowed=not position.is_flat,
                reason="pre_resolution_buffer",
                approved_count_fp=position.position_fp if not position.is_flat else Decimal("0"),
                reduce_only=not position.is_flat,
                force_flatten=not position.is_flat,
                block_new_entries=True,
            )

        if context.daily_realized_pnl_cents <= -self.risk.max_daily_loss_cents:
            return RiskDecision(
                allowed=not position.is_flat,
                reason="daily_loss_limit",
                approved_count_fp=position.position_fp if not position.is_flat else Decimal("0"),
                reduce_only=not position.is_flat,
                force_flatten=not position.is_flat,
                block_new_entries=True,
            )

        if position.position_fp >= self.risk.max_position_per_market and signal.desired_side == position.side:
            return RiskDecision(False, "position_limit", Decimal("0"), block_new_entries=True)

        if context.open_market_count >= self.risk.max_concurrent_markets and position.is_flat and signal.should_trade:
            return RiskDecision(False, "concurrent_market_limit", Decimal("0"), block_new_entries=True)

        reference_price = market.reference_yes_price or Decimal("0.50")
        projected_notional = context.total_notional_cents + decimal_to_cents(reference_price * approved_count)
        if projected_notional > self.risk.max_total_notional_cents and position.is_flat and signal.should_trade:
            return RiskDecision(False, "notional_limit", Decimal("0"), block_new_entries=True)

        if not signal.should_trade and position.is_flat:
            return RiskDecision(False, "no_trade_signal", Decimal("0"))

        if position.is_flat:
            return RiskDecision(True, "entry_allowed", approved_count)

        if signal.desired_side is not None and signal.desired_side != position.side:
            return RiskDecision(True, "signal_reversal", position.position_fp, reduce_only=True, force_flatten=True)

        return RiskDecision(True, "position_held", approved_count)
