from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

from ..clients.rest import KalshiAPIError
from ..config import AppConfig
from ..domain import Candle
from ..storage.sqlite import SQLiteStore
from ..utils import parse_datetime
from ..weather.settlement import SettlementMetadataResolver

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class TimeSegment:
    source: str
    start_ts: int
    end_ts: int


def first_market_ts(market: dict[str, Any], *fields: str) -> int | None:
    for field in fields:
        value = parse_datetime(market.get(field))
        if value is not None:
            return int(value.timestamp())
    return None


def resolve_market_window(market: dict[str, Any], start_ts: int, end_ts: int) -> tuple[int, int] | None:
    market_start_ts = first_market_ts(market, "open_time", "created_time")
    market_end_ts = first_market_ts(
        market,
        "close_time",
        "settlement_ts",
        "expected_expiration_time",
        "expiration_time",
    )
    effective_start_ts = max(start_ts, market_start_ts) if market_start_ts is not None else start_ts
    effective_end_ts = min(end_ts, market_end_ts + 1) if market_end_ts is not None else end_ts
    if effective_start_ts >= effective_end_ts:
        return None
    return effective_start_ts, effective_end_ts


def route_time_segments(start_ts: int, end_ts: int, cutoff_ts: int) -> list[TimeSegment]:
    if end_ts <= cutoff_ts:
        return [TimeSegment("historical", start_ts, end_ts)]
    if start_ts >= cutoff_ts:
        return [TimeSegment("live", start_ts, end_ts)]
    return [
        TimeSegment("historical", start_ts, cutoff_ts - 1),
        TimeSegment("live", cutoff_ts, end_ts),
    ]


class BackfillService:
    def __init__(self, config: AppConfig, rest_client: Any, store: SQLiteStore) -> None:
        self.config = config
        self.rest_client = rest_client
        self.store = store

    async def run(self, *, start: date | None = None, end: date | None = None, days: int = 30) -> dict[str, Any]:
        end_date = end or datetime.now(UTC).date()
        start_date = start or (end_date - timedelta(days=days))
        start_ts = int(datetime.combine(start_date, datetime.min.time(), tzinfo=UTC).timestamp())
        end_ts = int(datetime.combine(end_date + timedelta(days=1), datetime.min.time(), tzinfo=UTC).timestamp())

        cutoff = await self.rest_client.get_historical_cutoff()
        market_cutoff = int(parse_datetime(cutoff["market_settled_ts"]).timestamp())
        trades_cutoff = int(parse_datetime(cutoff["trades_created_ts"]).timestamp())

        markets = [market for market in await self._load_markets() if resolve_market_window(market, start_ts, end_ts) is not None]
        self.store.save_markets(markets, self.config.universe.series_ticker)
        self._save_settlement_metadata(markets)

        candle_count = 0
        trade_count = 0
        failed_markets: list[str] = []
        for market in markets:
            ticker = market["ticker"]
            market_window = resolve_market_window(market, start_ts, end_ts)
            if market_window is None:
                continue
            market_start_ts, market_end_ts = market_window
            try:
                if await self._fetch_candles_for_market(market, market_cutoff, market_start_ts, market_end_ts):
                    candle_count += 1
                trades = await self._fetch_trades_for_market(ticker, trades_cutoff, market_start_ts, market_end_ts)
                if trades:
                    self.store.save_trades(trades)
                    trade_count += len(trades)
            except KalshiAPIError:
                LOGGER.warning("Skipping market during backfill", extra={"ticker": ticker, "start_ts": market_start_ts, "end_ts": market_end_ts})
                failed_markets.append(ticker)

        summary = {
            "market_count": len(markets),
            "markets_with_candles": candle_count,
            "trade_rows": trade_count,
            "start_ts": start_ts,
            "end_ts": end_ts,
            "failed_markets": failed_markets,
        }
        LOGGER.info("Backfill completed", extra=summary)
        return summary

    def _save_settlement_metadata(self, markets: list[dict[str, Any]]) -> None:
        resolver = SettlementMetadataResolver(self.config.weather)
        self.store.save_weather_station_mappings(resolver.station_mappings())
        metadata = resolver.parse_markets(markets)
        if metadata:
            self.store.save_market_settlement_metadata(metadata)

    async def _load_markets(self) -> list[dict[str, Any]]:
        live_markets = []
        for status in ("open", "closed", "settled"):
            live_markets.extend(
                await self.rest_client.get_markets(series_ticker=self.config.universe.series_ticker, status=status)
            )
        historical_markets = await self.rest_client.get_historical_markets(series_ticker=self.config.universe.series_ticker)
        deduped = {market["ticker"]: market for market in historical_markets}
        deduped.update({market["ticker"]: market for market in live_markets})
        return list(deduped.values())

    async def _fetch_candles_for_market(self, market: dict[str, Any], cutoff_ts: int, start_ts: int, end_ts: int) -> bool:
        settlement = parse_datetime(market.get("settlement_ts"))
        use_historical = settlement is not None and int(settlement.timestamp()) < cutoff_ts
        saved_any = False
        for interval in (1, 60, 1440):
            if use_historical:
                payload = await self.rest_client.get_historical_market_candlesticks(market["ticker"], start_ts, end_ts, interval)
            else:
                payload = await self.rest_client.get_market_candlesticks(
                    self.config.universe.series_ticker,
                    market["ticker"],
                    start_ts,
                    end_ts,
                    interval,
                )
            candles = [Candle.from_api(item) for item in payload.get("candlesticks", [])]
            if candles:
                self.store.save_candles(market["ticker"], interval, candles)
                saved_any = True
        return saved_any

    async def _fetch_trades_for_market(self, ticker: str, cutoff_ts: int, start_ts: int, end_ts: int) -> list[dict[str, Any]]:
        collected: list[dict[str, Any]] = []
        for segment in route_time_segments(start_ts, end_ts, cutoff_ts):
            params = {"ticker": ticker, "min_ts": segment.start_ts, "max_ts": segment.end_ts}
            if segment.source == "historical":
                collected.extend(await self.rest_client.get_historical_trades(**params))
            else:
                collected.extend(await self.rest_client.get_trades(**params))
        return collected
