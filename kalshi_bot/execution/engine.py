from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import uuid4

from ..config import AppConfig
from ..domain import Action, MarketState, OrderIntent, PositionState, RiskDecision, Side, SignalDecision
from ..utils import CENT, clamp_decimal, reciprocal_price, to_decimal

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class ExecutionResult:
    created: int = 0
    amended: int = 0
    cancelled: int = 0


class ExecutionEngine:
    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def plan_orders(
        self,
        signal: SignalDecision,
        market: MarketState,
        position: PositionState,
        risk: RiskDecision,
        *,
        run_id: str,
        now: datetime | None = None,
    ) -> list[OrderIntent]:
        now = now or datetime.now(UTC)
        if not risk.allowed:
            return []

        if risk.force_flatten and not position.is_flat:
            return [self._build_exit_intent(market, position, risk.approved_count_fp, signal, run_id, now)]

        exit_reason = self._exit_reason(signal, market, position, now)
        if exit_reason and not position.is_flat:
            return [self._build_exit_intent(market, position, position.position_fp, signal, run_id, now, exit_reason)]

        if signal.desired_side is None or risk.block_new_entries:
            return []

        if not position.is_flat:
            return []

        count_fp = clamp_decimal(risk.approved_count_fp, self.config.execution.min_order_size, self.config.execution.max_order_size)
        side = signal.desired_side
        action = Action.BUY
        price = self._select_price(market, side, action, signal.fair_yes_price, signal.aggressive)
        intent = OrderIntent(
            ticker=market.ticker,
            side=side,
            action=action,
            count_fp=count_fp,
            price=price,
            post_only=self.config.execution.post_only and not signal.aggressive,
            reduce_only=False,
            time_in_force=self.config.execution.time_in_force,
            client_order_id=self._client_order_id(run_id, market.ticker, side, action),
            reason="entry",
            aggressive=signal.aggressive,
        )
        return [intent]

    async def reconcile(
        self,
        intents: list[OrderIntent],
        open_orders: list[dict],
        rest_client: Any | None,
        store: Any,
        *,
        mode: str,
    ) -> ExecutionResult:
        desired = {(intent.side.value, intent.action.value): intent for intent in intents}
        result = ExecutionResult()
        for order in open_orders:
            key = (order["side"], order["action"])
            if key not in desired:
                if mode != "dry-run" and rest_client is not None:
                    response = await rest_client.cancel_order(order["order_id"])
                    store.save_order(response)
                result.cancelled += 1

        for key, intent in desired.items():
            existing = next((order for order in open_orders if (order["side"], order["action"]) == key), None)
            if existing is None:
                if mode != "dry-run" and rest_client is not None:
                    response = await rest_client.create_order(self._create_payload(intent))
                    store.save_order(response)
                result.created += 1
                continue

            existing_price = to_decimal(existing.get(f"{intent.side.value}_price_dollars"))
            existing_remaining = to_decimal(existing.get("remaining_count_fp"), Decimal("0")) or Decimal("0")
            if existing_price != intent.price or existing_remaining != intent.count_fp:
                if mode != "dry-run" and rest_client is not None:
                    payload = self._amend_payload(existing, intent)
                    response = await rest_client.amend_order(existing["order_id"], payload)
                    store.save_order(response)
                result.amended += 1
        return result

    def _exit_reason(self, signal: SignalDecision, market: MarketState, position: PositionState, now: datetime) -> str | None:
        if position.is_flat or position.average_price is None:
            return None
        reference_yes = market.reference_yes_price
        if reference_yes is None:
            return None

        if position.side == Side.YES:
            current_price = reference_yes
        else:
            current_price = reciprocal_price(reference_yes) or Decimal("0")

        pnl_cents = (current_price - position.average_price) * position.position_fp * Decimal("100")
        if pnl_cents >= self.config.strategy.target_profit_cents:
            return "target_profit"
        if pnl_cents <= -self.config.strategy.stop_loss_cents:
            return "stop_loss"
        if position.opened_at and now - position.opened_at >= timedelta(minutes=self.config.strategy.max_holding_minutes):
            return "max_hold"
        if signal.desired_side is not None and signal.desired_side != position.side:
            return "signal_reversal"
        return None

    def _build_exit_intent(
        self,
        market: MarketState,
        position: PositionState,
        count_fp: Decimal,
        signal: SignalDecision,
        run_id: str,
        now: datetime,
        reason: str = "risk_exit",
    ) -> OrderIntent:
        side = position.side or Side.YES
        action = Action.SELL
        price = self._select_price(market, side, action, signal.fair_yes_price, True)
        return OrderIntent(
            ticker=market.ticker,
            side=side,
            action=action,
            count_fp=count_fp,
            price=price,
            post_only=False,
            reduce_only=True,
            time_in_force="immediate_or_cancel" if reason in {"stop_loss", "risk_exit", "signal_reversal"} else self.config.execution.time_in_force,
            client_order_id=self._client_order_id(run_id, market.ticker, side, action),
            reason=reason,
            aggressive=True,
        )

    def _select_price(self, market: MarketState, side: Side, action: Action, fair_yes: Decimal | None, aggressive: bool) -> Decimal:
        tick = market.tick_size or CENT
        best_bid, best_ask = self._best_prices(market, side)
        fair = fair_yes if side == Side.YES else reciprocal_price(fair_yes) if fair_yes is not None else None

        if action == Action.BUY:
            if aggressive and best_ask is not None:
                if best_bid is None or (best_ask - best_bid) <= (Decimal(self.config.execution.max_cross_cents) / Decimal("100")):
                    return best_ask
            base = best_bid or fair or Decimal("0.50")
            if best_ask is not None:
                improved = min(base + tick * self.config.execution.inside_spread_join_ticks, best_ask - tick)
                return clamp_decimal(max(base, improved), CENT, Decimal("0.99"))
            return clamp_decimal(base, CENT, Decimal("0.99"))

        if aggressive and best_bid is not None:
            return best_bid
        base = best_ask or fair or Decimal("0.50")
        if best_bid is not None:
            improved = max(base - tick * self.config.execution.inside_spread_join_ticks, best_bid + tick)
            return clamp_decimal(improved, CENT, Decimal("0.99"))
        return clamp_decimal(base, CENT, Decimal("0.99"))

    @staticmethod
    def _best_prices(market: MarketState, side: Side) -> tuple[Decimal | None, Decimal | None]:
        top = market.orderbook_top
        if side == Side.YES:
            return (
                (top.best_yes_bid if top else market.yes_bid),
                (top.best_yes_ask if top else (market.yes_ask or reciprocal_price(market.no_bid))),
            )
        return (
            (top.best_no_bid if top else market.no_bid),
            (top.best_no_ask if top else (market.no_ask or reciprocal_price(market.yes_bid))),
        )

    @staticmethod
    def _client_order_id(run_id: str, ticker: str, side: Side, action: Action) -> str:
        return f"{run_id[:8]}-{ticker}-{side.value}-{action.value}-{uuid4().hex[:8]}"

    @staticmethod
    def _create_payload(intent: OrderIntent) -> dict[str, str | bool]:
        payload: dict[str, str | bool] = {
            "ticker": intent.ticker,
            "side": intent.side.value,
            "action": intent.action.value,
            "client_order_id": intent.client_order_id,
            "count_fp": str(intent.count_fp),
            "time_in_force": intent.time_in_force,
            "post_only": intent.post_only,
            "reduce_only": intent.reduce_only,
            f"{intent.side.value}_price_dollars": str(intent.price),
        }
        return payload

    @staticmethod
    def _amend_payload(existing: dict, intent: OrderIntent) -> dict[str, str | bool]:
        payload: dict[str, str | bool] = {
            "ticker": existing["ticker"],
            "side": existing["side"],
            "action": existing["action"],
            "client_order_id": existing.get("client_order_id"),
            "updated_client_order_id": intent.client_order_id,
            "count_fp": str(intent.count_fp),
            f"{intent.side.value}_price_dollars": str(intent.price),
        }
        return payload
