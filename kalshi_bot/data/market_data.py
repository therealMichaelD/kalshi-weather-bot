from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from ..config import AppConfig
from ..clients.websocket import OrderBookBook
from ..domain import Candle, CandleSeries, MarketState, OrderBookTop, PositionState, TradePrint
from ..storage.sqlite import SQLiteStore
from ..utils import parse_datetime, to_decimal


@dataclass(slots=True)
class LiveSnapshot:
    market: MarketState
    trades: list[TradePrint]
    candles: CandleSeries
    position: PositionState
    open_orders: list[dict[str, Any]]


class LiveMarketDataCache:
    def __init__(self, config: AppConfig, store: SQLiteStore) -> None:
        self.config = config
        self.store = store
        self.markets: dict[str, MarketState] = {}
        self.trades: dict[str, deque[TradePrint]] = defaultdict(lambda: deque(maxlen=1000))
        self.books: dict[str, OrderBookBook] = {}

    def seed_markets(self, markets: list[dict[str, Any] | MarketState]) -> None:
        for payload in markets:
            if isinstance(payload, MarketState):
                market = payload
            else:
                market = MarketState.from_api(payload, series_ticker=self.config.universe.series_ticker)
            self.markets[market.ticker] = market

    def update_ticker(self, payload: dict[str, Any]) -> None:
        ticker = payload["market_ticker"]
        market = self.markets.get(ticker)
        if market is None:
            market = MarketState(
                ticker=ticker,
                event_ticker=None,
                series_ticker=self.config.universe.series_ticker,
                title=None,
                status="open",
                close_time=None,
                last_price=None,
                yes_bid=None,
                yes_ask=None,
                no_bid=None,
                no_ask=None,
                volume_fp=Decimal("0"),
                open_interest_fp=Decimal("0"),
                liquidity_dollars=None,
                tick_size=Decimal("0.01"),
            )
        market.last_price = to_decimal(payload.get("price_dollars"))
        market.yes_bid = to_decimal(payload.get("yes_bid_dollars"))
        market.yes_ask = to_decimal(payload.get("yes_ask_dollars"))
        market.volume_fp = to_decimal(payload.get("volume_fp"), Decimal("0")) or Decimal("0")
        market.open_interest_fp = to_decimal(payload.get("open_interest_fp"), Decimal("0")) or Decimal("0")
        market.updated_at = parse_datetime(payload.get("time")) or datetime.now(UTC)
        self.markets[ticker] = market
        self._save_live_candle(market, market.updated_at)

    def update_trade(self, payload: dict[str, Any]) -> TradePrint:
        trade = TradePrint.from_api(payload)
        self.trades[trade.ticker].append(trade)
        self.store.save_trades([payload])
        market = self.markets.get(trade.ticker)
        if market is not None:
            market.last_price = trade.yes_price
            observed_at = parse_datetime(trade.ts_ms) if trade.ts_ms > 0 else None
            self._refresh_market_timestamp(market, observed_at)
            self._save_live_candle(market, observed_at, volume_fp=trade.count_fp)
        return trade

    def update_orderbook_snapshot(self, payload: dict[str, Any]) -> OrderBookTop:
        ticker = payload["market_ticker"]
        book = self.books.setdefault(ticker, OrderBookBook(ticker))
        top = book.apply_snapshot(payload)
        market = self.markets.get(ticker)
        if market is not None:
            market.orderbook_top = top
            self._refresh_market_timestamp(market, top.updated_at)
            self._save_live_candle(market, top.updated_at)
        return top

    def update_orderbook_delta(self, payload: dict[str, Any]) -> OrderBookTop:
        ticker = payload["market_ticker"]
        book = self.books.setdefault(ticker, OrderBookBook(ticker))
        top = book.apply_delta(payload)
        market = self.markets.get(ticker)
        if market is not None:
            market.orderbook_top = top
            self._refresh_market_timestamp(market, top.updated_at)
            self._save_live_candle(market, top.updated_at)
        return top

    @staticmethod
    def _refresh_market_timestamp(market: MarketState, observed_at: datetime | None = None) -> None:
        observed_at = observed_at or datetime.now(UTC)
        if observed_at > market.updated_at:
            market.updated_at = observed_at

    def _save_live_candle(
        self,
        market: MarketState,
        observed_at: datetime | None = None,
        *,
        volume_fp: Decimal = Decimal("0"),
    ) -> None:
        observed_at = observed_at or datetime.now(UTC)
        price = market.reference_yes_price
        if price is None:
            return
        interval_seconds = self.config.strategy.candle_interval_minutes * 60
        end_period_ts = (int(observed_at.timestamp()) // interval_seconds) * interval_seconds
        candle = Candle(
            end_period_ts=end_period_ts,
            price_open=price,
            price_low=price,
            price_high=price,
            price_close=price,
            price_mean=price,
            yes_bid_close=market.orderbook_top.best_yes_bid if market.orderbook_top else market.yes_bid,
            yes_ask_close=market.orderbook_top.best_yes_ask if market.orderbook_top else market.yes_ask,
            volume_fp=volume_fp,
            open_interest_fp=market.open_interest_fp,
        )
        self.store.save_candles(market.ticker, self.config.strategy.candle_interval_minutes, [candle])

    def snapshot(self, ticker: str) -> LiveSnapshot:
        market = self.markets[ticker]
        trades = list(self.trades[ticker])
        lookback_seconds = self.config.strategy.lookback_candles * self.config.strategy.candle_interval_minutes * 60
        candles = self.store.load_candles(
            ticker,
            self.config.strategy.candle_interval_minutes,
            start_ts=int(datetime.now(UTC).timestamp()) - lookback_seconds,
            include_latest_before_start=True,
        )
        position = self.store.get_position(ticker)
        open_orders = self.store.list_open_orders(ticker)
        return LiveSnapshot(market=market, trades=trades, candles=candles, position=position, open_orders=open_orders)


class HistoricalMarketDataAdapter:
    def __init__(self, store: SQLiteStore) -> None:
        self.store = store

    def load(self, ticker: str, interval_minutes: int, current_ts_ms: int, trade_window_seconds: int) -> tuple[CandleSeries, list[TradePrint], PositionState]:
        candles = self.store.load_candles(ticker, interval_minutes, end_ts=current_ts_ms // 1000)
        trades = self.store.load_recent_trades(ticker, current_ts_ms - trade_window_seconds * 1000)
        position = self.store.get_position(ticker)
        return candles, trades, position
