from __future__ import annotations

from decimal import Decimal
from typing import Any

from ..config import AppConfig
from ..domain import MarketState
from ..utils import decimal_to_cents, reciprocal_price


class UniverseSelector:
    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def filter_markets(self, markets: list[dict]) -> list[MarketState]:
        selected: list[MarketState] = []
        for payload in markets:
            market = MarketState.from_api(payload, series_ticker=self.config.universe.series_ticker)
            if not self._is_tradable_status(market.status):
                continue
            if market.volume_fp < self.config.universe.min_volume_fp:
                continue
            if market.open_interest_fp < self.config.universe.min_open_interest_fp:
                continue
            seconds_to_close = market.seconds_to_close
            if seconds_to_close is None:
                continue
            if seconds_to_close < self.config.universe.min_seconds_to_close:
                continue
            if seconds_to_close > self.config.universe.max_seconds_to_close:
                continue
            spread = self._spread_cents(market)
            if spread is not None and spread > self.config.universe.max_spread_cents:
                continue
            selected.append(market)
        selected.sort(key=lambda item: (item.seconds_to_close or 0, -(item.volume_fp or Decimal("0"))))
        return selected[: self.config.universe.max_markets]

    async def refresh(self, rest_client: Any, store: Any) -> list[MarketState]:
        markets = await rest_client.get_markets(series_ticker=self.config.universe.series_ticker, status="open")
        store.save_markets(markets, self.config.universe.series_ticker)
        return self.filter_markets(markets)

    @staticmethod
    def _is_tradable_status(status: str) -> bool:
        return status in {"open", "active"}

    @staticmethod
    def _spread_cents(market: MarketState) -> int | None:
        yes_bid = market.yes_bid
        yes_ask = market.yes_ask
        if yes_ask is None and market.no_bid is not None:
            yes_ask = reciprocal_price(market.no_bid)
        if yes_bid is None or yes_ask is None:
            return None
        return decimal_to_cents(yes_ask - yes_bid)
