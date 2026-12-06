from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pandas as pd

from ..config import StrategyConfig
from ..domain import CandleSeries, MarketState, Side, SignalDecision, TradePrint
from ..utils import CENT, clamp_decimal, reciprocal_price, safe_ratio


class DirectionalStrategy:
    def __init__(self, config: StrategyConfig) -> None:
        self.config = config

    def evaluate(self, market: MarketState, trades: list[TradePrint], candles: CandleSeries) -> SignalDecision:
        frame = self._dense_frame(candles)
        if frame.empty or len(frame) < max(self.config.lookback_candles // 2, self.config.momentum_long_window + 2):
            return SignalDecision.no_trade(market.ticker, "insufficient_history")

        frame = frame.dropna(subset=["price_close"])
        close = frame["price_close"]
        if len(close) < self.config.momentum_long_window + 1:
            return SignalDecision.no_trade(market.ticker, "insufficient_close_series")

        reference_yes_price = market.reference_yes_price
        if reference_yes_price is None:
            reference_yes_price = Decimal(str(close.iloc[-1]))

        momentum_short = Decimal(str(close.iloc[-1] - close.iloc[-1 - self.config.momentum_short_window]))
        momentum_long = Decimal(str(close.iloc[-1] - close.iloc[-1 - self.config.momentum_long_window]))
        momentum_feature = safe_ratio(momentum_short * Decimal("0.6") + momentum_long * Decimal("0.4"), reference_yes_price)

        recent_volume = Decimal(str(frame["volume_fp"].iloc[-1]))
        trailing_volume = Decimal(str(frame["volume_fp"].tail(self.config.volume_window).mean()))
        volume_surprise = safe_ratio(recent_volume - trailing_volume, trailing_volume if trailing_volume > 0 else Decimal("1"))

        oi_delta = Decimal(str(frame["open_interest_fp"].iloc[-1] - frame["open_interest_fp"].iloc[-2]))
        prior_oi = Decimal(str(frame["open_interest_fp"].iloc[-2])) if len(frame) >= 2 else Decimal("1")
        open_interest_feature = safe_ratio(oi_delta, prior_oi if prior_oi > 0 else Decimal("1"))

        recent_trades = trades[-self.config.vwap_window_trades :]
        total_size = sum((trade.count_fp for trade in recent_trades), Decimal("0"))
        yes_initiated = sum((trade.count_fp for trade in recent_trades if trade.taker_side == "yes"), Decimal("0"))
        no_initiated = sum((trade.count_fp for trade in recent_trades if trade.taker_side == "no"), Decimal("0"))
        imbalance_feature = safe_ratio(yes_initiated - no_initiated, total_size if total_size > 0 else Decimal("1"))

        if total_size > 0:
            vwap = sum((trade.yes_price * trade.count_fp for trade in recent_trades), Decimal("0")) / total_size
        else:
            vwap = Decimal(str(frame["price_mean"].dropna().tail(self.config.volume_window).mean()))
        vwap_feature = safe_ratio(reference_yes_price - vwap, Decimal("0.05"))

        score = (
            momentum_feature * self.config.momentum_weight
            + imbalance_feature * self.config.imbalance_weight
            + volume_surprise * self.config.volume_weight
            + open_interest_feature * self.config.open_interest_weight
            + vwap_feature * self.config.vwap_weight
        )
        fair_adjustment = (score * self.config.score_to_fair_cents) / Decimal("100")
        fair_yes_price = clamp_decimal(reference_yes_price + fair_adjustment, CENT, Decimal("0.99"))

        yes_ask = market.orderbook_top.best_yes_ask if market.orderbook_top else market.yes_ask
        no_ask = market.orderbook_top.best_no_ask if market.orderbook_top else market.no_ask
        if yes_ask is None and market.no_bid is not None:
            yes_ask = reciprocal_price(market.no_bid)
        if no_ask is None and market.yes_bid is not None:
            no_ask = reciprocal_price(market.yes_bid)

        yes_edge = ((fair_yes_price - yes_ask) * Decimal("100")) if yes_ask is not None else Decimal("0")
        no_edge = (((Decimal("1.00") - fair_yes_price) - no_ask) * Decimal("100")) if no_ask is not None else Decimal("0")

        desired_side = None
        edge_cents = Decimal("0")
        if yes_edge >= self.config.edge_threshold_cents and yes_edge >= no_edge:
            desired_side = Side.YES
            edge_cents = yes_edge
        elif no_edge >= self.config.edge_threshold_cents:
            desired_side = Side.NO
            edge_cents = no_edge

        aggressive = edge_cents >= self.config.aggressive_edge_threshold_cents
        return SignalDecision(
            ticker=market.ticker,
            generated_at=datetime.now(UTC),
            score=score,
            fair_yes_price=fair_yes_price,
            reference_yes_price=reference_yes_price,
            desired_side=desired_side,
            edge_cents=edge_cents,
            should_trade=desired_side is not None,
            aggressive=aggressive,
            reasons={
                "momentum_feature": momentum_feature,
                "imbalance_feature": imbalance_feature,
                "volume_surprise": volume_surprise,
                "open_interest_feature": open_interest_feature,
                "vwap_feature": vwap_feature,
            },
        )

    def _dense_frame(self, candles: CandleSeries) -> pd.DataFrame:
        frame = candles.to_dataframe()
        if frame.empty:
            return frame

        frame = frame.sort_values("end_period_ts").drop_duplicates("end_period_ts", keep="last")
        bid_ask_mid = (frame["yes_bid_close"] + frame["yes_ask_close"]) / 2
        frame["price_close"] = (
            frame["price_close"]
            .combine_first(frame["price_mean"])
            .combine_first(frame["price_open"])
            .combine_first(bid_ask_mid)
        )
        frame["price_mean"] = frame["price_mean"].combine_first(frame["price_close"])
        frame["price_open"] = frame["price_open"].combine_first(frame["price_close"])
        frame["price_low"] = frame["price_low"].combine_first(frame["price_close"])
        frame["price_high"] = frame["price_high"].combine_first(frame["price_close"])

        frame["period"] = pd.to_datetime(frame["end_period_ts"], unit="s", utc=True)
        frame = frame.set_index("period").sort_index()
        rule = f"{self.config.candle_interval_minutes}min"
        dense = frame.resample(rule).last()

        price_columns = [
            "price_open",
            "price_low",
            "price_high",
            "price_close",
            "price_mean",
            "yes_bid_close",
            "yes_ask_close",
        ]
        for column in price_columns:
            dense[column] = dense[column].ffill()
        dense["volume_fp"] = dense["volume_fp"].fillna(0)
        dense["open_interest_fp"] = dense["open_interest_fp"].ffill().fillna(0)
        return dense.tail(self.config.lookback_candles)
