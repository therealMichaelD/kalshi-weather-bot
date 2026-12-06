from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any, Literal

import pandas as pd

from .utils import ONE_DOLLAR, clamp_decimal, parse_datetime, reciprocal_price, to_decimal


class Side(StrEnum):
    YES = "yes"
    NO = "no"


class Action(StrEnum):
    BUY = "buy"
    SELL = "sell"


class RunMode(StrEnum):
    DRY_RUN = "dry-run"
    DEMO = "demo"
    PROD = "prod"
    BACKTEST = "backtest"


@dataclass(slots=True)
class OrderBookTop:
    ticker: str
    best_yes_bid: Decimal | None = None
    best_yes_ask: Decimal | None = None
    best_no_bid: Decimal | None = None
    best_no_ask: Decimal | None = None
    best_yes_bid_size: Decimal | None = None
    best_yes_ask_size: Decimal | None = None
    best_no_bid_size: Decimal | None = None
    best_no_ask_size: Decimal | None = None
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def yes_mid(self) -> Decimal | None:
        if self.best_yes_bid is None or self.best_yes_ask is None:
            return None
        return ((self.best_yes_bid + self.best_yes_ask) / Decimal("2")).quantize(Decimal("0.0001"))

    @property
    def no_mid(self) -> Decimal | None:
        if self.best_no_bid is None or self.best_no_ask is None:
            return None
        return ((self.best_no_bid + self.best_no_ask) / Decimal("2")).quantize(Decimal("0.0001"))

    @property
    def yes_spread(self) -> Decimal | None:
        if self.best_yes_bid is None or self.best_yes_ask is None:
            return None
        return self.best_yes_ask - self.best_yes_bid

    @property
    def no_spread(self) -> Decimal | None:
        if self.best_no_bid is None or self.best_no_ask is None:
            return None
        return self.best_no_ask - self.best_no_bid

    @classmethod
    def from_levels(
        cls,
        ticker: str,
        yes_levels: list[tuple[Decimal, Decimal]],
        no_levels: list[tuple[Decimal, Decimal]],
        updated_at: datetime | None = None,
    ) -> "OrderBookTop":
        updated_at = updated_at or datetime.now(UTC)
        best_yes_bid, best_yes_bid_size = yes_levels[-1] if yes_levels else (None, None)
        best_no_bid, best_no_bid_size = no_levels[-1] if no_levels else (None, None)
        best_yes_ask = reciprocal_price(best_no_bid)
        best_no_ask = reciprocal_price(best_yes_bid)
        best_yes_ask_size = best_no_bid_size
        best_no_ask_size = best_yes_bid_size
        return cls(
            ticker=ticker,
            best_yes_bid=best_yes_bid,
            best_yes_ask=best_yes_ask,
            best_no_bid=best_no_bid,
            best_no_ask=best_no_ask,
            best_yes_bid_size=best_yes_bid_size,
            best_yes_ask_size=best_yes_ask_size,
            best_no_bid_size=best_no_bid_size,
            best_no_ask_size=best_no_ask_size,
            updated_at=updated_at,
        )


@dataclass(slots=True)
class MarketState:
    ticker: str
    event_ticker: str | None
    series_ticker: str | None
    title: str | None
    status: str
    close_time: datetime | None
    last_price: Decimal | None
    yes_bid: Decimal | None
    yes_ask: Decimal | None
    no_bid: Decimal | None
    no_ask: Decimal | None
    volume_fp: Decimal
    open_interest_fp: Decimal
    liquidity_dollars: Decimal | None
    tick_size: Decimal
    orderbook_top: OrderBookTop | None = None
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def reference_yes_price(self) -> Decimal | None:
        if self.orderbook_top and self.orderbook_top.yes_mid is not None:
            return self.orderbook_top.yes_mid
        if self.last_price is not None:
            return self.last_price
        if self.yes_bid is not None and self.yes_ask is not None:
            return ((self.yes_bid + self.yes_ask) / Decimal("2")).quantize(Decimal("0.0001"))
        return self.yes_bid or self.yes_ask

    @property
    def seconds_to_close(self) -> int | None:
        if self.close_time is None:
            return None
        return int((self.close_time - datetime.now(UTC)).total_seconds())

    @classmethod
    def from_api(cls, payload: dict[str, Any], series_ticker: str | None = None) -> "MarketState":
        tick_size = to_decimal(payload.get("tick_size"))
        if tick_size and tick_size > 1:
            tick_size = (tick_size / Decimal("100")).quantize(Decimal("0.0001"))
        if tick_size is None:
            price_ranges = payload.get("price_ranges") or []
            step = next((entry.get("step") for entry in price_ranges if entry.get("step")), None)
            tick_size = to_decimal(step, Decimal("0.01")) or Decimal("0.01")
        market = cls(
            ticker=payload["ticker"],
            event_ticker=payload.get("event_ticker"),
            series_ticker=series_ticker or payload.get("series_ticker"),
            title=payload.get("title"),
            status=payload.get("status", "unknown"),
            close_time=parse_datetime(payload.get("close_time")),
            last_price=to_decimal(payload.get("last_price_dollars")),
            yes_bid=to_decimal(payload.get("yes_bid_dollars")),
            yes_ask=to_decimal(payload.get("yes_ask_dollars")),
            no_bid=to_decimal(payload.get("no_bid_dollars")),
            no_ask=to_decimal(payload.get("no_ask_dollars")),
            volume_fp=to_decimal(payload.get("volume_fp"), Decimal("0")) or Decimal("0"),
            open_interest_fp=to_decimal(payload.get("open_interest_fp"), Decimal("0")) or Decimal("0"),
            liquidity_dollars=to_decimal(payload.get("liquidity_dollars")),
            tick_size=tick_size,
        )
        top_payload = payload.get("orderbook_top") or {}
        if top_payload:
            market.orderbook_top = OrderBookTop(
                ticker=payload["ticker"],
                best_yes_bid=to_decimal(top_payload.get("best_yes_bid")),
                best_yes_ask=to_decimal(top_payload.get("best_yes_ask")),
                best_no_bid=to_decimal(top_payload.get("best_no_bid")),
                best_no_ask=to_decimal(top_payload.get("best_no_ask")),
                best_yes_bid_size=to_decimal(top_payload.get("best_yes_bid_size")),
                best_yes_ask_size=to_decimal(top_payload.get("best_yes_ask_size")),
                best_no_bid_size=to_decimal(top_payload.get("best_no_bid_size")),
                best_no_ask_size=to_decimal(top_payload.get("best_no_ask_size")),
                updated_at=parse_datetime(top_payload.get("updated_at")) or datetime.now(UTC),
            )
        return market


@dataclass(slots=True)
class TradePrint:
    ticker: str
    yes_price: Decimal
    no_price: Decimal
    count_fp: Decimal
    taker_side: Literal["yes", "no"]
    ts_ms: int

    @classmethod
    def from_api(cls, payload: dict[str, Any]) -> "TradePrint":
        return cls(
            ticker=payload.get("ticker") or payload["market_ticker"],
            yes_price=to_decimal(payload.get("yes_price_dollars"), Decimal("0")) or Decimal("0"),
            no_price=to_decimal(payload.get("no_price_dollars"), Decimal("0")) or Decimal("0"),
            count_fp=to_decimal(payload.get("count_fp"), Decimal("0")) or Decimal("0"),
            taker_side=payload.get("taker_side", "yes"),
            ts_ms=int(payload.get("ts_ms") or payload.get("ts", 0) * 1000),
        )


@dataclass(slots=True)
class Candle:
    end_period_ts: int
    price_open: Decimal | None
    price_low: Decimal | None
    price_high: Decimal | None
    price_close: Decimal | None
    price_mean: Decimal | None
    yes_bid_close: Decimal | None
    yes_ask_close: Decimal | None
    volume_fp: Decimal
    open_interest_fp: Decimal

    @classmethod
    def from_api(cls, payload: dict[str, Any]) -> "Candle":
        price = payload.get("price", {})
        yes_bid = payload.get("yes_bid", {})
        yes_ask = payload.get("yes_ask", {})
        return cls(
            end_period_ts=int(payload["end_period_ts"]),
            price_open=to_decimal(price.get("open_dollars") or price.get("open")),
            price_low=to_decimal(price.get("low_dollars") or price.get("low")),
            price_high=to_decimal(price.get("high_dollars") or price.get("high")),
            price_close=to_decimal(price.get("close_dollars") or price.get("close")),
            price_mean=to_decimal(price.get("mean_dollars") or price.get("mean")),
            yes_bid_close=to_decimal(yes_bid.get("close_dollars") or yes_bid.get("close")),
            yes_ask_close=to_decimal(yes_ask.get("close_dollars") or yes_ask.get("close")),
            volume_fp=to_decimal(payload.get("volume_fp") or payload.get("volume"), Decimal("0")) or Decimal("0"),
            open_interest_fp=to_decimal(payload.get("open_interest_fp") or payload.get("open_interest"), Decimal("0")) or Decimal("0"),
        )


@dataclass(slots=True)
class CandleSeries:
    ticker: str
    interval_minutes: int
    candles: list[Candle]

    def to_dataframe(self) -> pd.DataFrame:
        rows = [
            {
                "end_period_ts": candle.end_period_ts,
                "price_open": float(candle.price_open) if candle.price_open is not None else None,
                "price_low": float(candle.price_low) if candle.price_low is not None else None,
                "price_high": float(candle.price_high) if candle.price_high is not None else None,
                "price_close": float(candle.price_close) if candle.price_close is not None else None,
                "price_mean": float(candle.price_mean) if candle.price_mean is not None else None,
                "yes_bid_close": float(candle.yes_bid_close) if candle.yes_bid_close is not None else None,
                "yes_ask_close": float(candle.yes_ask_close) if candle.yes_ask_close is not None else None,
                "volume_fp": float(candle.volume_fp),
                "open_interest_fp": float(candle.open_interest_fp),
            }
            for candle in self.candles
        ]
        return pd.DataFrame(rows)


@dataclass(slots=True)
class SignalDecision:
    ticker: str
    generated_at: datetime
    score: Decimal
    fair_yes_price: Decimal | None
    reference_yes_price: Decimal | None
    desired_side: Side | None
    edge_cents: Decimal
    should_trade: bool
    aggressive: bool
    reasons: dict[str, Decimal | str]

    @classmethod
    def no_trade(cls, ticker: str, reason: str) -> "SignalDecision":
        return cls(
            ticker=ticker,
            generated_at=datetime.now(UTC),
            score=Decimal("0"),
            fair_yes_price=None,
            reference_yes_price=None,
            desired_side=None,
            edge_cents=Decimal("0"),
            should_trade=False,
            aggressive=False,
            reasons={"reason": reason},
        )


@dataclass(slots=True)
class OrderIntent:
    ticker: str
    side: Side
    action: Action
    count_fp: Decimal
    price: Decimal
    post_only: bool
    reduce_only: bool
    time_in_force: str
    client_order_id: str
    reason: str
    aggressive: bool = False


@dataclass(slots=True)
class RiskDecision:
    allowed: bool
    reason: str
    approved_count_fp: Decimal
    reduce_only: bool = False
    force_flatten: bool = False
    block_new_entries: bool = False


@dataclass(slots=True)
class PositionState:
    ticker: str
    side: Side | None
    position_fp: Decimal
    position_cost_dollars: Decimal
    realized_pnl_dollars: Decimal
    fees_paid_dollars: Decimal
    average_price: Decimal | None = None
    opened_at: datetime | None = None
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def is_flat(self) -> bool:
        return self.position_fp == 0 or self.side is None

    @classmethod
    def flat(cls, ticker: str) -> "PositionState":
        return cls(
            ticker=ticker,
            side=None,
            position_fp=Decimal("0"),
            position_cost_dollars=Decimal("0"),
            realized_pnl_dollars=Decimal("0"),
            fees_paid_dollars=Decimal("0"),
        )

    def mark_to_market_pnl(self, yes_reference: Decimal | None) -> Decimal:
        if self.is_flat or yes_reference is None or self.average_price is None:
            return self.realized_pnl_dollars
        if self.side == Side.YES:
            unrealized = (yes_reference - self.average_price) * self.position_fp
        else:
            no_reference = clamp_decimal(ONE_DOLLAR - yes_reference, Decimal("0"), ONE_DOLLAR)
            unrealized = (no_reference - self.average_price) * self.position_fp
        return self.realized_pnl_dollars + unrealized - self.fees_paid_dollars
