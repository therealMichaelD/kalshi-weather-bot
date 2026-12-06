from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from itertools import count
from typing import Any

from .config import AppConfig
from .domain import Action, CandleSeries, MarketState, OrderBookTop, OrderIntent, PositionState, RunMode, Side, TradePrint
from .execution.engine import ExecutionEngine
from .monitoring.metrics import RunMetrics
from .risk.manager import RiskContext, RiskManager
from .storage.sqlite import SQLiteStore
from .strategy.signals import DirectionalStrategy
from .utils import CENT, reciprocal_price, to_decimal

FEE_GRANULARITY = Decimal("0.0001")
CASH_GRANULARITY = Decimal("0.01")
TAKER_FEE_RATE = Decimal("0.07")
MAKER_FEE_RATE = Decimal("0.0175")


@dataclass(slots=True)
class BacktestResult:
    summary: dict[str, Any]


@dataclass(slots=True)
class SubmittedQuote:
    bid: Decimal | None
    ask: Decimal | None
    bid_size_fp: Decimal
    ask_size_fp: Decimal
    tick_size: Decimal


@dataclass(slots=True)
class SimulatedOrder:
    order_id: str
    intent: OrderIntent
    created_at: datetime
    activates_at: datetime
    submitted_quote: SubmittedQuote
    recent_trades: tuple[TradePrint, ...]
    remaining_count_fp: Decimal
    filled_count_fp: Decimal = Decimal("0")
    queue_ahead_fp: Decimal = Decimal("0")
    fee_rounding_accumulator_dollars: Decimal = Decimal("0")
    activated: bool = False
    is_resting: bool = False
    cancel_requested_at: datetime | None = None
    cancel_effective_at: datetime | None = None
    cancelled_at: datetime | None = None
    last_update_at: datetime | None = None
    replacement_parent_order_id: str | None = None
    replacement_parent_cancel_at: datetime | None = None

    @property
    def key(self) -> tuple[Side, Action]:
        return (self.intent.side, self.intent.action)

    @property
    def is_open(self) -> bool:
        return self.cancelled_at is None and self.remaining_count_fp > 0

    def is_live_for_trade(self, trade_ts: datetime) -> bool:
        if not self.activated or not self.is_resting or self.cancelled_at is not None:
            return False
        if self.cancel_effective_at is not None and trade_ts >= self.cancel_effective_at:
            return False
        return self.remaining_count_fp > 0


class BacktestOrderSimulator:
    def __init__(self, config: AppConfig, market_payload: dict[str, Any]) -> None:
        self.config = config
        self.ticker = market_payload["ticker"]
        self.position = PositionState.flat(self.ticker)
        self.orders: list[SimulatedOrder] = []
        self._terminal_orders: dict[str, SimulatedOrder] = {}
        self._order_ids = count(1)
        self._reprice_cooldown = timedelta(seconds=self.config.execution.repricing_cooldown_seconds)
        self._submit_latency = timedelta(seconds=1)
        self._cancel_latency = timedelta(seconds=2)
        self._fee_type = str(market_payload.get("fee_type") or "quadratic")
        self._fee_multiplier = to_decimal(market_payload.get("fee_multiplier"), Decimal("1")) or Decimal("1")

    def process_until(self, now: datetime, trades: list[TradePrint], metrics: RunMetrics) -> None:
        for trade in trades:
            trade_ts = datetime.fromtimestamp(trade.ts_ms / 1000, tz=UTC)
            self._advance_clock(trade_ts, metrics)
            self._apply_trade(trade, trade_ts, metrics)
        self._advance_clock(now, metrics)
        self._prune_closed_orders(now)

    def reconcile(
        self,
        intents: list[OrderIntent],
        market: MarketState,
        recent_trades: list[TradePrint],
        now: datetime,
        metrics: RunMetrics,
    ) -> None:
        desired = {(intent.side, intent.action): intent for intent in intents}

        for order in list(self.orders):
            if not order.is_open or order.key in desired or order.cancel_requested_at is not None:
                continue
            self._request_cancel(order, now)
            metrics.orders_cancelled += 1

        for key, intent in desired.items():
            existing = self._current_order_for_key(key)
            if existing is None:
                self.orders.append(self._create_order(intent, market, recent_trades, now))
                metrics.orders_created += 1
                continue

            if self._matches_intent(existing, intent):
                continue

            if existing.last_update_at is not None and now - existing.last_update_at < self._reprice_cooldown:
                continue

            self._request_cancel(existing, now)
            replacement_at = (existing.cancel_effective_at or now) + self._submit_latency
            self.orders.append(
                self._create_order(
                    intent,
                    market,
                    recent_trades,
                    now,
                    activates_at=replacement_at,
                    replacement_parent_order_id=existing.order_id,
                    replacement_parent_cancel_at=existing.cancel_effective_at,
                )
            )
            metrics.orders_amended += 1

        self._prune_closed_orders(now)

    def open_order_count(self) -> int:
        return sum(1 for order in self.orders if order.is_open)

    def _advance_clock(self, up_to: datetime, metrics: RunMetrics) -> None:
        while True:
            next_event: datetime | None = None
            for order in self.orders:
                if order.cancelled_at is None and order.cancel_effective_at is not None and order.cancel_effective_at <= up_to:
                    next_event = order.cancel_effective_at if next_event is None else min(next_event, order.cancel_effective_at)
                if order.cancelled_at is None and not order.activated and order.activates_at <= up_to:
                    next_event = order.activates_at if next_event is None else min(next_event, order.activates_at)

            if next_event is None:
                return

            for order in self.orders:
                if order.cancelled_at is None and order.cancel_effective_at == next_event:
                    order.cancelled_at = next_event
                    order.is_resting = False

            for order in self.orders:
                if order.cancelled_at is None and not order.activated and order.activates_at == next_event:
                    self._activate_order(order, metrics)

    def _activate_order(self, order: SimulatedOrder, metrics: RunMetrics) -> None:
        if order.replacement_parent_order_id is not None:
            parent = self._order_by_id(order.replacement_parent_order_id)
            if parent is None or parent.cancelled_at != order.replacement_parent_cancel_at:
                order.cancelled_at = order.activates_at
                return

        order.activated = True
        order.last_update_at = order.activates_at

        if order.cancel_effective_at is not None and order.cancel_effective_at <= order.activates_at:
            order.cancelled_at = order.cancel_effective_at
            return

        if self._is_marketable(order):
            immediate_liquidity = self._estimate_touch_liquidity(order)
            if order.intent.time_in_force == "fill_or_kill" and immediate_liquidity < order.remaining_count_fp:
                order.cancelled_at = order.activates_at
                return

            fill_count = min(order.remaining_count_fp, immediate_liquidity)
            if fill_count > 0:
                self._apply_fill(order, fill_count, self._taker_fill_price(order), True, order.activates_at, metrics)

            if order.remaining_count_fp <= 0:
                order.cancelled_at = order.activates_at
                return

            if order.intent.time_in_force in {"fill_or_kill", "immediate_or_cancel"}:
                order.cancelled_at = order.activates_at
                return

        order.queue_ahead_fp = self._estimate_queue_ahead(order)
        order.is_resting = True

    def _apply_trade(self, trade: TradePrint, trade_ts: datetime, metrics: RunMetrics) -> None:
        remaining_trade = trade.count_fp
        if remaining_trade <= 0:
            return

        for order in self._resting_orders_for_trade(trade, trade_ts):
            if remaining_trade <= 0:
                break
            if order.queue_ahead_fp > 0:
                queue_consumed = min(order.queue_ahead_fp, remaining_trade)
                order.queue_ahead_fp -= queue_consumed
                remaining_trade -= queue_consumed
            if remaining_trade <= 0 or order.queue_ahead_fp > 0:
                continue

            fill_count = min(order.remaining_count_fp, remaining_trade)
            if fill_count <= 0:
                continue

            self._apply_fill(order, fill_count, order.intent.price, False, trade_ts, metrics)
            remaining_trade -= fill_count

    def _apply_fill(
        self,
        order: SimulatedOrder,
        count_fp: Decimal,
        price: Decimal,
        is_taker: bool,
        ts: datetime,
        metrics: RunMetrics,
    ) -> None:
        fee = self._calculate_fee(order, count_fp, price, is_taker)
        self.position, realized_delta = self._apply_fill_to_position(self.position, order.intent, count_fp, price, fee, ts)
        order.remaining_count_fp -= count_fp
        order.filled_count_fp += count_fp
        order.last_update_at = ts
        metrics.fills += 1
        metrics.gross_pnl += realized_delta
        metrics.net_pnl += realized_delta - fee
        metrics.trade_reasons[order.intent.reason] += 1
        if order.remaining_count_fp <= 0:
            order.cancelled_at = ts
            order.is_resting = False

    def _calculate_fee(self, order: SimulatedOrder, count_fp: Decimal, price: Decimal, is_taker: bool) -> Decimal:
        fee_rate = self._trade_fee_rate(is_taker)
        trade_fee = self._ceil_to_increment(self._fee_multiplier * fee_rate * count_fp * price * (Decimal("1") - price), FEE_GRANULARITY)
        revenue = price * count_fp if order.intent.action == Action.SELL else -(price * count_fp)
        balance_change = revenue - trade_fee
        settled_balance = balance_change.quantize(CASH_GRANULARITY, rounding=ROUND_FLOOR)
        rounding_fee = balance_change - settled_balance
        order.fee_rounding_accumulator_dollars += rounding_fee
        rebate_units = (order.fee_rounding_accumulator_dollars / CASH_GRANULARITY).to_integral_value(rounding=ROUND_FLOOR)
        rebate = rebate_units * CASH_GRANULARITY
        if rebate > 0:
            order.fee_rounding_accumulator_dollars -= rebate
        return max(trade_fee + rounding_fee - rebate, Decimal("0"))

    def _trade_fee_rate(self, is_taker: bool) -> Decimal:
        if is_taker:
            return TAKER_FEE_RATE
        if self._fee_type == "quadratic_with_maker_fees":
            return MAKER_FEE_RATE
        return Decimal("0")

    def _estimate_touch_liquidity(self, order: SimulatedOrder) -> Decimal:
        quote = order.submitted_quote
        displayed = quote.ask_size_fp if order.intent.action == Action.BUY else quote.bid_size_fp
        recent_flow = sum(
            trade.count_fp
            for trade in order.recent_trades
            if self._trade_matches_touch_liquidity(order.intent, trade)
        )
        baseline = max(displayed, recent_flow * Decimal("0.35"), self.config.execution.min_order_size)
        if order.intent.aggressive:
            baseline += min(displayed, recent_flow * Decimal("0.15"))
        return baseline

    def _estimate_queue_ahead(self, order: SimulatedOrder) -> Decimal:
        quote = order.submitted_quote
        displayed = quote.bid_size_fp if order.intent.action == Action.BUY else quote.ask_size_fp
        recent_flow = sum(
            trade.count_fp
            for trade in order.recent_trades
            if self._trade_matches_resting_order(order.intent, trade)
        )
        if self._improves_touch(order):
            queue = displayed * Decimal("0.25") + recent_flow * Decimal("0.10")
        elif self._joins_touch(order):
            queue = displayed + recent_flow * Decimal("0.25")
        else:
            queue = displayed * Decimal("1.50") + recent_flow * Decimal("0.50")
        return max(queue.quantize(Decimal("0.01")), Decimal("0"))

    def _taker_fill_price(self, order: SimulatedOrder) -> Decimal:
        quote = order.submitted_quote
        if order.intent.action == Action.BUY:
            return min(quote.ask or order.intent.price, order.intent.price)
        return max(quote.bid or order.intent.price, order.intent.price)

    def _is_marketable(self, order: SimulatedOrder) -> bool:
        quote = order.submitted_quote
        if order.intent.action == Action.BUY:
            return quote.ask is not None and order.intent.price >= quote.ask
        return quote.bid is not None and order.intent.price <= quote.bid

    def _improves_touch(self, order: SimulatedOrder) -> bool:
        quote = order.submitted_quote
        if order.intent.action == Action.BUY:
            return quote.bid is not None and quote.ask is not None and quote.bid < order.intent.price < quote.ask
        return quote.bid is not None and quote.ask is not None and quote.bid < order.intent.price < quote.ask

    def _joins_touch(self, order: SimulatedOrder) -> bool:
        quote = order.submitted_quote
        if order.intent.action == Action.BUY:
            return quote.bid is not None and order.intent.price == quote.bid
        return quote.ask is not None and order.intent.price == quote.ask

    def _trade_matches_touch_liquidity(self, intent: OrderIntent, trade: TradePrint) -> bool:
        if intent.side == Side.YES:
            return trade.taker_side == ("yes" if intent.action == Action.BUY else "no")
        return trade.taker_side == ("no" if intent.action == Action.BUY else "yes")

    def _trade_matches_resting_order(self, intent: OrderIntent, trade: TradePrint) -> bool:
        if intent.side == Side.YES:
            trade_price = trade.yes_price
            if intent.action == Action.BUY:
                return trade.taker_side == "no" and trade_price <= intent.price
            return trade.taker_side == "yes" and trade_price >= intent.price
        trade_price = trade.no_price
        if intent.action == Action.BUY:
            return trade.taker_side == "yes" and trade_price <= intent.price
        return trade.taker_side == "no" and trade_price >= intent.price

    def _resting_orders_for_trade(self, trade: TradePrint, trade_ts: datetime) -> list[SimulatedOrder]:
        matching = [
            order
            for order in self.orders
            if order.is_live_for_trade(trade_ts) and self._trade_matches_resting_order(order.intent, trade)
        ]
        if not matching:
            return []
        if matching[0].intent.action == Action.BUY:
            return sorted(matching, key=lambda order: (-order.intent.price, order.activates_at))
        return sorted(matching, key=lambda order: (order.intent.price, order.activates_at))

    def _current_order_for_key(self, key: tuple[Side, Action]) -> SimulatedOrder | None:
        candidates = [
            order
            for order in self.orders
            if order.is_open and order.key == key and order.cancel_requested_at is None
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda order: order.created_at)

    def _matches_intent(self, order: SimulatedOrder, intent: OrderIntent) -> bool:
        return order.intent.price == intent.price and order.remaining_count_fp == intent.count_fp

    def _request_cancel(self, order: SimulatedOrder, now: datetime) -> None:
        if order.cancel_requested_at is not None:
            return
        order.cancel_requested_at = now
        order.cancel_effective_at = now + self._cancel_latency
        order.last_update_at = now

    def _create_order(
        self,
        intent: OrderIntent,
        market: MarketState,
        recent_trades: list[TradePrint],
        now: datetime,
        *,
        activates_at: datetime | None = None,
        replacement_parent_order_id: str | None = None,
        replacement_parent_cancel_at: datetime | None = None,
    ) -> SimulatedOrder:
        quote = self._quote_for_side(market, intent.side)
        activation_time = activates_at or now + self._submit_latency
        return SimulatedOrder(
            order_id=f"bt-{self.ticker}-{next(self._order_ids)}",
            intent=intent,
            created_at=now,
            activates_at=activation_time,
            submitted_quote=quote,
            recent_trades=tuple(recent_trades),
            remaining_count_fp=intent.count_fp,
            last_update_at=now,
            replacement_parent_order_id=replacement_parent_order_id,
            replacement_parent_cancel_at=replacement_parent_cancel_at,
        )

    def _quote_for_side(self, market: MarketState, side: Side) -> SubmittedQuote:
        top = market.orderbook_top
        if side == Side.YES:
            return SubmittedQuote(
                bid=(top.best_yes_bid if top else market.yes_bid),
                ask=(top.best_yes_ask if top else market.yes_ask),
                bid_size_fp=(top.best_yes_bid_size if top and top.best_yes_bid_size is not None else Decimal("0")),
                ask_size_fp=(top.best_yes_ask_size if top and top.best_yes_ask_size is not None else Decimal("0")),
                tick_size=market.tick_size or CENT,
            )
        return SubmittedQuote(
            bid=(top.best_no_bid if top else market.no_bid),
            ask=(top.best_no_ask if top else market.no_ask),
            bid_size_fp=(top.best_no_bid_size if top and top.best_no_bid_size is not None else Decimal("0")),
            ask_size_fp=(top.best_no_ask_size if top and top.best_no_ask_size is not None else Decimal("0")),
            tick_size=market.tick_size or CENT,
        )

    def _prune_closed_orders(self, now: datetime) -> None:
        active_orders: list[SimulatedOrder] = []
        for order in self.orders:
            if order.cancelled_at is None or order.cancelled_at > now:
                active_orders.append(order)
                continue
            self._terminal_orders[order.order_id] = order
        self.orders = active_orders

    def _order_by_id(self, order_id: str) -> SimulatedOrder | None:
        for order in self.orders:
            if order.order_id == order_id:
                return order
        return self._terminal_orders.get(order_id)

    @staticmethod
    def _ceil_to_increment(value: Decimal, increment: Decimal) -> Decimal:
        if increment == 0:
            return value
        return (value / increment).to_integral_value(rounding=ROUND_CEILING) * increment

    @staticmethod
    def _apply_fill_to_position(
        position: PositionState,
        intent: OrderIntent,
        count_fp: Decimal,
        price: Decimal,
        fee: Decimal,
        ts: datetime,
    ) -> tuple[PositionState, Decimal]:
        if intent.action == Action.BUY:
            if position.is_flat:
                return (
                    PositionState(
                        ticker=position.ticker,
                        side=intent.side,
                        position_fp=count_fp,
                        position_cost_dollars=price * count_fp,
                        realized_pnl_dollars=position.realized_pnl_dollars,
                        fees_paid_dollars=position.fees_paid_dollars + fee,
                        average_price=price,
                        opened_at=ts,
                        updated_at=ts,
                    ),
                    Decimal("0"),
                )
            if position.side != intent.side:
                return position, Decimal("0")
            total_size = position.position_fp + count_fp
            average_price = (
                ((position.average_price or Decimal("0")) * position.position_fp + price * count_fp) / total_size
                if total_size > 0
                else price
            )
            return (
                PositionState(
                    ticker=position.ticker,
                    side=position.side,
                    position_fp=total_size,
                    position_cost_dollars=average_price * total_size,
                    realized_pnl_dollars=position.realized_pnl_dollars,
                    fees_paid_dollars=position.fees_paid_dollars + fee,
                    average_price=average_price,
                    opened_at=position.opened_at or ts,
                    updated_at=ts,
                ),
                Decimal("0"),
            )

        if position.is_flat or position.side != intent.side:
            return position, Decimal("0")

        realized = (price - (position.average_price or Decimal("0"))) * count_fp
        remaining = max(position.position_fp - count_fp, Decimal("0"))
        average_price = position.average_price if remaining > 0 else None
        side = position.side if remaining > 0 else None
        opened_at = position.opened_at if remaining > 0 else None
        return (
            PositionState(
                ticker=position.ticker,
                side=side,
                position_fp=remaining,
                position_cost_dollars=(average_price or Decimal("0")) * remaining,
                realized_pnl_dollars=position.realized_pnl_dollars + realized,
                fees_paid_dollars=position.fees_paid_dollars + fee,
                average_price=average_price,
                opened_at=opened_at,
                updated_at=ts,
            ),
            realized,
        )


class Backtester:
    def __init__(self, config: AppConfig, store: SQLiteStore) -> None:
        self.config = config
        self.store = store
        self.strategy = DirectionalStrategy(config.strategy)
        self.risk_manager = RiskManager(config.risk, config.execution, config.strategy)
        self.execution = ExecutionEngine(config)

    def run(self, start: date, end: date) -> BacktestResult:
        start_ts = int(datetime.combine(start, datetime.min.time(), tzinfo=UTC).timestamp())
        end_ts = int(datetime.combine(end, datetime.max.time(), tzinfo=UTC).timestamp())
        trade_window_ms = self.config.strategy.trade_window_seconds * 1000
        metrics = RunMetrics()
        tickers = self.store.distinct_market_tickers(self.config.universe.series_ticker)
        markets_tested = 0

        for market_payload in self.store.list_markets(self.config.universe.series_ticker):
            ticker = market_payload["ticker"]
            if ticker not in tickers:
                continue

            candles = self.store.load_candles(ticker, self.config.strategy.candle_interval_minutes, start_ts, end_ts)
            if not candles.candles:
                continue

            historical_trades = self.store.load_recent_trades(ticker, start_ts * 1000 - trade_window_ms)
            simulator = BacktestOrderSimulator(self.config, market_payload)
            market_template = self._market_template_from_payload(market_payload)
            previous_candle_end_ms = start_ts * 1000
            trade_index = 0
            markets_tested += 1

            for candle_index, candle in enumerate(candles.candles):
                candle_end_ms = candle.end_period_ts * 1000
                interval_trades: list[TradePrint] = []
                while trade_index < len(historical_trades) and historical_trades[trade_index].ts_ms <= candle_end_ms:
                    trade = historical_trades[trade_index]
                    if trade.ts_ms > previous_candle_end_ms:
                        interval_trades.append(trade)
                    trade_index += 1

                market = self._market_from_candle(market_template, candle)
                now = datetime.fromtimestamp(candle.end_period_ts, tz=UTC)
                simulator.process_until(now, interval_trades, metrics)

                recent_trades = [
                    trade
                    for trade in historical_trades
                    if candle_end_ms - trade_window_ms <= trade.ts_ms <= candle_end_ms
                ]
                visible_candles = CandleSeries(
                    ticker=candles.ticker,
                    interval_minutes=candles.interval_minutes,
                    candles=candles.candles[: candle_index + 1],
                )
                signal = self.strategy.evaluate(market, recent_trades, visible_candles)
                context = RiskContext(
                    mode=RunMode.BACKTEST,
                    open_market_count=0 if simulator.position.is_flat else 1,
                    total_notional_cents=int(simulator.position.position_cost_dollars * Decimal("100")),
                    daily_realized_pnl_cents=int(simulator.position.realized_pnl_dollars * Decimal("100")),
                    has_stale_data=False,
                )
                risk = self.risk_manager.evaluate(signal, market, simulator.position, context)
                intents = self.execution.plan_orders(
                    signal,
                    market,
                    simulator.position,
                    risk,
                    run_id="backtest",
                    now=now,
                )
                simulator.reconcile(intents, market, recent_trades, now, metrics)
                metrics.update_equity(simulator.position.mark_to_market_pnl(market.reference_yes_price))
                previous_candle_end_ms = candle_end_ms

        summary = metrics.as_summary()
        summary["markets_tested"] = markets_tested
        summary["simulated_trades"] = metrics.fills
        return BacktestResult(summary=summary)

    @staticmethod
    def _market_template_from_payload(payload: dict[str, Any]) -> MarketState:
        market = MarketState.from_api(payload, series_ticker=payload.get("series_ticker"))
        yes_bid_size = to_decimal(payload.get("yes_bid_size_fp"), Decimal("0")) or Decimal("0")
        yes_ask_size = to_decimal(payload.get("yes_ask_size_fp"), Decimal("0")) or Decimal("0")
        market.orderbook_top = OrderBookTop(
            ticker=market.ticker,
            best_yes_bid=market.yes_bid,
            best_yes_ask=market.yes_ask,
            best_no_bid=market.no_bid,
            best_no_ask=market.no_ask,
            best_yes_bid_size=yes_bid_size,
            best_yes_ask_size=yes_ask_size,
            best_no_bid_size=yes_ask_size,
            best_no_ask_size=yes_bid_size,
            updated_at=market.updated_at,
        )
        return market

    def _market_from_candle(self, market: MarketState, candle: Any) -> MarketState:
        yes_bid = candle.yes_bid_close
        yes_ask = candle.yes_ask_close
        no_bid = reciprocal_price(yes_ask) if yes_ask is not None else None
        no_ask = reciprocal_price(yes_bid) if yes_bid is not None else None
        existing_top = market.orderbook_top
        orderbook = OrderBookTop(
            ticker=market.ticker,
            best_yes_bid=yes_bid,
            best_yes_ask=yes_ask,
            best_no_bid=no_bid,
            best_no_ask=no_ask,
            best_yes_bid_size=existing_top.best_yes_bid_size if existing_top else None,
            best_yes_ask_size=existing_top.best_yes_ask_size if existing_top else None,
            best_no_bid_size=existing_top.best_no_bid_size if existing_top else None,
            best_no_ask_size=existing_top.best_no_ask_size if existing_top else None,
            updated_at=datetime.fromtimestamp(candle.end_period_ts, tz=UTC),
        )
        market.orderbook_top = orderbook
        market.last_price = candle.price_close
        market.yes_bid = yes_bid
        market.yes_ask = yes_ask
        market.no_bid = no_bid
        market.no_ask = no_ask
        market.volume_fp = candle.volume_fp
        market.open_interest_fp = candle.open_interest_fp
        market.updated_at = datetime.fromtimestamp(candle.end_period_ts, tz=UTC)
        return market
