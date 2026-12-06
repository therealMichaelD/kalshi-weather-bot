from __future__ import annotations

import gzip
import json
import logging
import re
import sqlite3
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable

from ..domain import Candle, CandleSeries, PositionState, Side, TradePrint
from ..utils import config_fingerprint, ensure_dir, parse_datetime, stable_json_dumps, to_decimal
from ..weather.models import DailyClimateRecord, ForecastPeriod, MarketSettlementMetadata, WeatherObservation, WeatherStationMapping

LOGGER = logging.getLogger(__name__)

RAW_EVENT_FILE_RE = re.compile(r"^(?P<date>\d{4}-\d{2}-\d{2})(?:\.(?P<index>\d+))?\.jsonl(?:\.gz)?$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS markets (
    ticker TEXT PRIMARY KEY,
    series_ticker TEXT,
    event_ticker TEXT,
    title TEXT,
    status TEXT,
    close_time TEXT,
    last_price_dollars TEXT,
    yes_bid_dollars TEXT,
    yes_ask_dollars TEXT,
    no_bid_dollars TEXT,
    no_ask_dollars TEXT,
    volume_fp TEXT,
    open_interest_fp TEXT,
    liquidity_dollars TEXT,
    tick_size TEXT,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS candles (
    ticker TEXT NOT NULL,
    interval_minutes INTEGER NOT NULL,
    end_period_ts INTEGER NOT NULL,
    price_open TEXT,
    price_low TEXT,
    price_high TEXT,
    price_close TEXT,
    price_mean TEXT,
    yes_bid_close TEXT,
    yes_ask_close TEXT,
    volume_fp TEXT NOT NULL,
    open_interest_fp TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (ticker, interval_minutes, end_period_ts)
);

CREATE TABLE IF NOT EXISTS trades (
    trade_id TEXT,
    ticker TEXT NOT NULL,
    ts_ms INTEGER NOT NULL,
    yes_price_dollars TEXT NOT NULL,
    no_price_dollars TEXT NOT NULL,
    count_fp TEXT NOT NULL,
    taker_side TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (ticker, ts_ms, count_fp, taker_side)
);

CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    ticker TEXT NOT NULL,
    client_order_id TEXT,
    status TEXT,
    side TEXT,
    action TEXT,
    yes_price_dollars TEXT,
    no_price_dollars TEXT,
    fill_count_fp TEXT,
    remaining_count_fp TEXT,
    initial_count_fp TEXT,
    taker_fill_cost_dollars TEXT,
    maker_fill_cost_dollars TEXT,
    taker_fees_dollars TEXT,
    maker_fees_dollars TEXT,
    created_time TEXT,
    last_update_time TEXT,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS fills (
    fill_id TEXT PRIMARY KEY,
    trade_id TEXT,
    order_id TEXT,
    ticker TEXT NOT NULL,
    market_ticker TEXT,
    side TEXT,
    action TEXT,
    count_fp TEXT,
    yes_price_dollars TEXT,
    no_price_dollars TEXT,
    is_taker INTEGER,
    fee_cost TEXT,
    created_time TEXT,
    ts INTEGER,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS positions (
    ticker TEXT PRIMARY KEY,
    side TEXT,
    position_fp TEXT NOT NULL,
    position_cost_dollars TEXT NOT NULL,
    realized_pnl_dollars TEXT NOT NULL,
    fees_paid_dollars TEXT NOT NULL,
    average_price TEXT,
    opened_at TEXT,
    updated_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS run_summaries (
    run_id TEXT PRIMARY KEY,
    mode TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    summary_json TEXT
);

CREATE TABLE IF NOT EXISTS run_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    level TEXT NOT NULL,
    created_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_run_events_run_id_created_at
ON run_events (run_id, created_at DESC);

CREATE TABLE IF NOT EXISTS weather_station_mappings (
    series_ticker TEXT PRIMARY KEY,
    city TEXT NOT NULL,
    settlement_station_name TEXT NOT NULL,
    nws_station_id TEXT NOT NULL,
    noaa_station_id TEXT NOT NULL,
    timezone TEXT NOT NULL,
    latitude TEXT,
    longitude TEXT,
    noaa_dataset_id TEXT NOT NULL,
    settlement_source TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS market_settlement_metadata (
    ticker TEXT PRIMARY KEY,
    event_ticker TEXT,
    series_ticker TEXT NOT NULL,
    target_date TEXT NOT NULL,
    station_name TEXT NOT NULL,
    nws_station_id TEXT,
    noaa_station_id TEXT,
    timezone TEXT NOT NULL,
    metric TEXT NOT NULL,
    unit TEXT NOT NULL,
    predicate_type TEXT NOT NULL,
    lower_f TEXT,
    upper_f TEXT,
    close_time_utc TEXT,
    last_trading_time_local TEXT,
    measurement_start_utc TEXT NOT NULL,
    measurement_end_utc TEXT NOT NULL,
    expected_expiration_time TEXT,
    latest_expiration_time TEXT,
    settlement_source TEXT NOT NULL,
    rule_text TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_market_settlement_series_event
ON market_settlement_metadata (series_ticker, event_ticker, target_date);

CREATE TABLE IF NOT EXISTS weather_observations (
    source TEXT NOT NULL,
    station_id TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    temperature_f TEXT,
    dewpoint_f TEXT,
    relative_humidity_pct TEXT,
    wind_speed_mph TEXT,
    wind_direction_degrees TEXT,
    barometric_pressure_pa TEXT,
    cloud_cover TEXT,
    text_description TEXT,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (source, station_id, observed_at)
);

CREATE INDEX IF NOT EXISTS idx_weather_observations_station_time
ON weather_observations (station_id, observed_at DESC);

CREATE TABLE IF NOT EXISTS weather_forecasts (
    source TEXT NOT NULL,
    series_ticker TEXT NOT NULL,
    station_id TEXT NOT NULL,
    forecast_start TEXT NOT NULL,
    forecast_end TEXT NOT NULL,
    generated_at TEXT NOT NULL,
    is_daytime INTEGER,
    temperature_f TEXT,
    probability_precip_pct TEXT,
    relative_humidity_pct TEXT,
    wind_speed_mph TEXT,
    wind_direction TEXT,
    short_forecast TEXT,
    detailed_forecast TEXT,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (source, series_ticker, station_id, forecast_start, generated_at)
);

CREATE INDEX IF NOT EXISTS idx_weather_forecasts_series_time
ON weather_forecasts (series_ticker, forecast_start ASC);

CREATE TABLE IF NOT EXISTS climate_daily (
    source TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    station_id TEXT NOT NULL,
    observation_date TEXT NOT NULL,
    timezone TEXT NOT NULL,
    tmax_f TEXT,
    tmin_f TEXT,
    prcp_in TEXT,
    snow_in TEXT,
    attributes_json TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (source, dataset_id, station_id, observation_date)
);

CREATE INDEX IF NOT EXISTS idx_climate_daily_station_date
ON climate_daily (station_id, observation_date ASC);
"""


class RawEventLogger:
    def __init__(
        self,
        base_dir: Path,
        *,
        max_file_size_mb: int = 128,
        retention_days: int = 14,
        compress_after_days: int = 1,
    ) -> None:
        self.base_dir = ensure_dir(base_dir)
        self.max_file_bytes = max_file_size_mb * 1024 * 1024
        self.retention_days = retention_days
        self.compress_after_days = compress_after_days

    def write(self, event_type: str, payload: dict[str, Any]) -> None:
        date_key = datetime.now(UTC).strftime("%Y-%m-%d")
        target = self._target_path(date_key)
        row = {"type": event_type, "ts": datetime.now(UTC).isoformat(), "payload": payload}
        with target.open("a", encoding="utf-8") as handle:
            handle.write(stable_json_dumps(row))
            handle.write("\n")

    def enforce_retention(self, *, now: datetime | None = None) -> dict[str, int]:
        now = now or datetime.now(UTC)
        compressed = 0
        deleted = 0
        for path in sorted(self.base_dir.iterdir()):
            if not path.is_file():
                continue
            file_date = self._file_date(path)
            if file_date is None:
                continue
            age_days = (now.date() - file_date.date()).days
            if age_days >= self.retention_days:
                path.unlink(missing_ok=True)
                deleted += 1
                continue
            if path.suffix == ".gz" or age_days <= 0 or age_days < self.compress_after_days:
                continue
            compressed_path = path.with_suffix(path.suffix + ".gz")
            with path.open("rb") as source, gzip.open(compressed_path, "wb") as target:
                target.write(source.read())
            path.unlink()
            compressed += 1
        return {"compressed": compressed, "deleted": deleted}

    def _target_path(self, date_key: str) -> Path:
        index = 0
        while True:
            suffix = "" if index == 0 else f".{index}"
            candidate = self.base_dir / f"{date_key}{suffix}.jsonl"
            if not candidate.exists() or candidate.stat().st_size < self.max_file_bytes:
                return candidate
            index += 1

    @staticmethod
    def _file_date(path: Path) -> datetime | None:
        match = RAW_EVENT_FILE_RE.match(path.name)
        if match is None:
            return None
        return datetime.fromisoformat(match.group("date")).replace(tzinfo=UTC)


class SQLiteStore:
    def __init__(self, database_path: Path) -> None:
        ensure_dir(database_path.parent)
        self.database_path = database_path
        self.connection = sqlite3.connect(database_path)
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript(SCHEMA)
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def start_run(self, run_id: str, mode: str, config: Any) -> None:
        self.connection.execute(
            "INSERT OR REPLACE INTO run_summaries (run_id, mode, config_hash, started_at) VALUES (?, ?, ?, ?)",
            (run_id, mode, config_fingerprint(config), datetime.now(UTC).isoformat()),
        )
        self.connection.commit()

    def finish_run(self, run_id: str, summary: dict[str, Any]) -> None:
        self.connection.execute(
            "UPDATE run_summaries SET finished_at = ?, summary_json = ? WHERE run_id = ?",
            (datetime.now(UTC).isoformat(), stable_json_dumps(summary), run_id),
        )
        self.connection.commit()

    def record_run_event(self, run_id: str, event_type: str, payload: dict[str, Any], level: str = "INFO") -> None:
        self.connection.execute(
            "INSERT INTO run_events (run_id, event_type, level, created_at, payload_json) VALUES (?, ?, ?, ?, ?)",
            (run_id, event_type, level.upper(), datetime.now(UTC).isoformat(), stable_json_dumps(payload)),
        )
        self.connection.commit()

    def save_markets(self, markets: Iterable[dict[str, Any]], series_ticker: str | None = None) -> None:
        rows = []
        now_iso = datetime.now(UTC).isoformat()
        for payload in markets:
            rows.append(
                (
                    payload["ticker"],
                    series_ticker or payload.get("series_ticker"),
                    payload.get("event_ticker"),
                    payload.get("title"),
                    payload.get("status"),
                    payload.get("close_time"),
                    payload.get("last_price_dollars"),
                    payload.get("yes_bid_dollars"),
                    payload.get("yes_ask_dollars"),
                    payload.get("no_bid_dollars"),
                    payload.get("no_ask_dollars"),
                    payload.get("volume_fp") or "0",
                    payload.get("open_interest_fp") or "0",
                    payload.get("liquidity_dollars"),
                    str(payload.get("tick_size") or "0.01"),
                    stable_json_dumps(payload),
                    now_iso,
                )
            )
        self.connection.executemany(
            """
            INSERT INTO markets (
                ticker, series_ticker, event_ticker, title, status, close_time,
                last_price_dollars, yes_bid_dollars, yes_ask_dollars, no_bid_dollars, no_ask_dollars,
                volume_fp, open_interest_fp, liquidity_dollars, tick_size, payload_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(ticker) DO UPDATE SET
                series_ticker=excluded.series_ticker,
                event_ticker=excluded.event_ticker,
                title=excluded.title,
                status=excluded.status,
                close_time=excluded.close_time,
                last_price_dollars=excluded.last_price_dollars,
                yes_bid_dollars=excluded.yes_bid_dollars,
                yes_ask_dollars=excluded.yes_ask_dollars,
                no_bid_dollars=excluded.no_bid_dollars,
                no_ask_dollars=excluded.no_ask_dollars,
                volume_fp=excluded.volume_fp,
                open_interest_fp=excluded.open_interest_fp,
                liquidity_dollars=excluded.liquidity_dollars,
                tick_size=excluded.tick_size,
                payload_json=excluded.payload_json,
                updated_at=excluded.updated_at
            """,
            rows,
        )
        self.connection.commit()

    def save_weather_station_mappings(self, mappings: Iterable[WeatherStationMapping]) -> None:
        rows = []
        now_iso = datetime.now(UTC).isoformat()
        for mapping in mappings:
            rows.append(
                (
                    mapping.series_ticker,
                    mapping.city,
                    mapping.settlement_station_name,
                    mapping.nws_station_id,
                    mapping.noaa_station_id,
                    mapping.timezone,
                    str(mapping.latitude) if mapping.latitude is not None else None,
                    str(mapping.longitude) if mapping.longitude is not None else None,
                    mapping.noaa_dataset_id,
                    mapping.settlement_source,
                    stable_json_dumps(mapping),
                    now_iso,
                )
            )
        self.connection.executemany(
            """
            INSERT INTO weather_station_mappings (
                series_ticker, city, settlement_station_name, nws_station_id, noaa_station_id,
                timezone, latitude, longitude, noaa_dataset_id, settlement_source, payload_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(series_ticker) DO UPDATE SET
                city=excluded.city,
                settlement_station_name=excluded.settlement_station_name,
                nws_station_id=excluded.nws_station_id,
                noaa_station_id=excluded.noaa_station_id,
                timezone=excluded.timezone,
                latitude=excluded.latitude,
                longitude=excluded.longitude,
                noaa_dataset_id=excluded.noaa_dataset_id,
                settlement_source=excluded.settlement_source,
                payload_json=excluded.payload_json,
                updated_at=excluded.updated_at
            """,
            rows,
        )
        self.connection.commit()

    def save_market_settlement_metadata(self, metadata: Iterable[MarketSettlementMetadata]) -> None:
        rows = []
        now_iso = datetime.now(UTC).isoformat()
        for item in metadata:
            rows.append(
                (
                    item.ticker,
                    item.event_ticker,
                    item.series_ticker,
                    item.target_date.isoformat(),
                    item.station_name,
                    item.nws_station_id,
                    item.noaa_station_id,
                    item.timezone,
                    item.metric.value,
                    item.unit,
                    item.predicate.type.value,
                    str(item.predicate.lower_f) if item.predicate.lower_f is not None else None,
                    str(item.predicate.upper_f) if item.predicate.upper_f is not None else None,
                    item.close_time_utc.isoformat() if item.close_time_utc else None,
                    item.last_trading_time_local.isoformat() if item.last_trading_time_local else None,
                    item.measurement_start_utc.isoformat(),
                    item.measurement_end_utc.isoformat(),
                    item.expected_expiration_time.isoformat() if item.expected_expiration_time else None,
                    item.latest_expiration_time.isoformat() if item.latest_expiration_time else None,
                    item.settlement_source,
                    item.rule_text,
                    stable_json_dumps(item),
                    now_iso,
                )
            )
        self.connection.executemany(
            """
            INSERT INTO market_settlement_metadata (
                ticker, event_ticker, series_ticker, target_date, station_name, nws_station_id,
                noaa_station_id, timezone, metric, unit, predicate_type, lower_f, upper_f,
                close_time_utc, last_trading_time_local, measurement_start_utc, measurement_end_utc,
                expected_expiration_time, latest_expiration_time, settlement_source, rule_text,
                payload_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(ticker) DO UPDATE SET
                event_ticker=excluded.event_ticker,
                series_ticker=excluded.series_ticker,
                target_date=excluded.target_date,
                station_name=excluded.station_name,
                nws_station_id=excluded.nws_station_id,
                noaa_station_id=excluded.noaa_station_id,
                timezone=excluded.timezone,
                metric=excluded.metric,
                unit=excluded.unit,
                predicate_type=excluded.predicate_type,
                lower_f=excluded.lower_f,
                upper_f=excluded.upper_f,
                close_time_utc=excluded.close_time_utc,
                last_trading_time_local=excluded.last_trading_time_local,
                measurement_start_utc=excluded.measurement_start_utc,
                measurement_end_utc=excluded.measurement_end_utc,
                expected_expiration_time=excluded.expected_expiration_time,
                latest_expiration_time=excluded.latest_expiration_time,
                settlement_source=excluded.settlement_source,
                rule_text=excluded.rule_text,
                payload_json=excluded.payload_json,
                updated_at=excluded.updated_at
            """,
            rows,
        )
        self.connection.commit()

    def save_weather_observations(self, observations: Iterable[WeatherObservation]) -> None:
        rows = [
            (
                observation.source,
                observation.station_id,
                observation.observed_at.isoformat(),
                str(observation.temperature_f) if observation.temperature_f is not None else None,
                str(observation.dewpoint_f) if observation.dewpoint_f is not None else None,
                str(observation.relative_humidity_pct) if observation.relative_humidity_pct is not None else None,
                str(observation.wind_speed_mph) if observation.wind_speed_mph is not None else None,
                str(observation.wind_direction_degrees) if observation.wind_direction_degrees is not None else None,
                str(observation.barometric_pressure_pa) if observation.barometric_pressure_pa is not None else None,
                observation.cloud_cover,
                observation.text_description,
                stable_json_dumps(observation),
            )
            for observation in observations
        ]
        self.connection.executemany(
            """
            INSERT OR REPLACE INTO weather_observations (
                source, station_id, observed_at, temperature_f, dewpoint_f, relative_humidity_pct,
                wind_speed_mph, wind_direction_degrees, barometric_pressure_pa, cloud_cover,
                text_description, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.connection.commit()

    def save_weather_forecasts(self, forecasts: Iterable[ForecastPeriod]) -> None:
        rows = [
            (
                forecast.source,
                forecast.series_ticker,
                forecast.station_id,
                forecast.forecast_start.isoformat(),
                forecast.forecast_end.isoformat(),
                forecast.generated_at.isoformat(),
                None if forecast.is_daytime is None else int(forecast.is_daytime),
                str(forecast.temperature_f) if forecast.temperature_f is not None else None,
                str(forecast.probability_precip_pct) if forecast.probability_precip_pct is not None else None,
                str(forecast.relative_humidity_pct) if forecast.relative_humidity_pct is not None else None,
                str(forecast.wind_speed_mph) if forecast.wind_speed_mph is not None else None,
                forecast.wind_direction,
                forecast.short_forecast,
                forecast.detailed_forecast,
                stable_json_dumps(forecast),
            )
            for forecast in forecasts
        ]
        self.connection.executemany(
            """
            INSERT OR REPLACE INTO weather_forecasts (
                source, series_ticker, station_id, forecast_start, forecast_end, generated_at,
                is_daytime, temperature_f, probability_precip_pct, relative_humidity_pct,
                wind_speed_mph, wind_direction, short_forecast, detailed_forecast, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.connection.commit()

    def save_climate_daily(self, records: Iterable[DailyClimateRecord]) -> None:
        rows = []
        now_iso = datetime.now(UTC).isoformat()
        for record in records:
            rows.append(
                (
                    record.source,
                    record.dataset_id,
                    record.station_id,
                    record.observation_date.isoformat(),
                    record.timezone,
                    str(record.tmax_f) if record.tmax_f is not None else None,
                    str(record.tmin_f) if record.tmin_f is not None else None,
                    str(record.prcp_in) if record.prcp_in is not None else None,
                    str(record.snow_in) if record.snow_in is not None else None,
                    stable_json_dumps(record.attributes),
                    stable_json_dumps(record),
                    now_iso,
                )
            )
        self.connection.executemany(
            """
            INSERT INTO climate_daily (
                source, dataset_id, station_id, observation_date, timezone, tmax_f, tmin_f,
                prcp_in, snow_in, attributes_json, payload_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source, dataset_id, station_id, observation_date) DO UPDATE SET
                timezone=excluded.timezone,
                tmax_f=excluded.tmax_f,
                tmin_f=excluded.tmin_f,
                prcp_in=excluded.prcp_in,
                snow_in=excluded.snow_in,
                attributes_json=excluded.attributes_json,
                payload_json=excluded.payload_json,
                updated_at=excluded.updated_at
            """,
            rows,
        )
        self.connection.commit()

    def save_candles(self, ticker: str, interval_minutes: int, candles: Iterable[Candle]) -> None:
        rows = [
            (
                ticker,
                interval_minutes,
                candle.end_period_ts,
                str(candle.price_open) if candle.price_open is not None else None,
                str(candle.price_low) if candle.price_low is not None else None,
                str(candle.price_high) if candle.price_high is not None else None,
                str(candle.price_close) if candle.price_close is not None else None,
                str(candle.price_mean) if candle.price_mean is not None else None,
                str(candle.yes_bid_close) if candle.yes_bid_close is not None else None,
                str(candle.yes_ask_close) if candle.yes_ask_close is not None else None,
                str(candle.volume_fp),
                str(candle.open_interest_fp),
                stable_json_dumps(candle),
            )
            for candle in candles
        ]
        self.connection.executemany(
            """
            INSERT OR REPLACE INTO candles (
                ticker, interval_minutes, end_period_ts, price_open, price_low, price_high,
                price_close, price_mean, yes_bid_close, yes_ask_close, volume_fp, open_interest_fp, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.connection.commit()

    def save_trades(self, trades: Iterable[dict[str, Any] | TradePrint]) -> None:
        rows = []
        for trade in trades:
            payload = trade if isinstance(trade, dict) else trade.__dict__
            rows.append(
                (
                    payload.get("trade_id"),
                    payload.get("ticker") or payload.get("market_ticker"),
                    int(payload.get("ts_ms") or payload.get("ts", 0) * 1000),
                    str(payload.get("yes_price_dollars") or payload.get("yes_price")),
                    str(payload.get("no_price_dollars") or payload.get("no_price")),
                    str(payload.get("count_fp")),
                    payload.get("taker_side"),
                    stable_json_dumps(payload),
                )
            )
        self.connection.executemany(
            """
            INSERT OR REPLACE INTO trades (
                trade_id, ticker, ts_ms, yes_price_dollars, no_price_dollars, count_fp, taker_side, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.connection.commit()

    def save_order(self, payload: dict[str, Any]) -> None:
        order = payload["order"] if "order" in payload else payload
        self.connection.execute(
            """
            INSERT OR REPLACE INTO orders (
                order_id, ticker, client_order_id, status, side, action, yes_price_dollars, no_price_dollars,
                fill_count_fp, remaining_count_fp, initial_count_fp, taker_fill_cost_dollars, maker_fill_cost_dollars,
                taker_fees_dollars, maker_fees_dollars, created_time, last_update_time, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                order["order_id"],
                order["ticker"],
                order.get("client_order_id"),
                order.get("status"),
                order.get("side"),
                order.get("action"),
                order.get("yes_price_dollars"),
                order.get("no_price_dollars"),
                order.get("fill_count_fp"),
                order.get("remaining_count_fp"),
                order.get("initial_count_fp"),
                order.get("taker_fill_cost_dollars"),
                order.get("maker_fill_cost_dollars"),
                order.get("taker_fees_dollars"),
                order.get("maker_fees_dollars"),
                order.get("created_time"),
                order.get("last_update_time"),
                stable_json_dumps(order),
            ),
        )
        self.connection.commit()

    def save_fill(self, payload: dict[str, Any]) -> None:
        fill = payload["fill"] if "fill" in payload else payload
        fill_id = fill.get("fill_id") or f"{fill.get('trade_id')}:{fill.get('order_id')}:{fill.get('ts') or fill.get('ts_ms')}"
        self.connection.execute(
            """
            INSERT OR REPLACE INTO fills (
                fill_id, trade_id, order_id, ticker, market_ticker, side, action, count_fp,
                yes_price_dollars, no_price_dollars, is_taker, fee_cost, created_time, ts, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fill_id,
                fill.get("trade_id"),
                fill.get("order_id"),
                fill.get("ticker") or fill.get("market_ticker"),
                fill.get("market_ticker"),
                fill.get("side"),
                fill.get("action"),
                fill.get("count_fp"),
                fill.get("yes_price_dollars"),
                fill.get("no_price_dollars"),
                int(bool(fill.get("is_taker"))),
                fill.get("fee_cost") or fill.get("fee_cost_dollars"),
                fill.get("created_time"),
                fill.get("ts") or fill.get("ts_ms"),
                stable_json_dumps(fill),
            ),
        )
        self.connection.commit()

    def save_position(self, position: PositionState) -> None:
        self.connection.execute(
            """
            INSERT OR REPLACE INTO positions (
                ticker, side, position_fp, position_cost_dollars, realized_pnl_dollars,
                fees_paid_dollars, average_price, opened_at, updated_at, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                position.ticker,
                position.side.value if position.side else None,
                str(position.position_fp),
                str(position.position_cost_dollars),
                str(position.realized_pnl_dollars),
                str(position.fees_paid_dollars),
                str(position.average_price) if position.average_price is not None else None,
                position.opened_at.isoformat() if position.opened_at else None,
                position.updated_at.isoformat(),
                stable_json_dumps(position),
            ),
        )
        self.connection.commit()

    def load_candles(
        self,
        ticker: str,
        interval_minutes: int,
        start_ts: int | None = None,
        end_ts: int | None = None,
        *,
        include_latest_before_start: bool = False,
    ) -> CandleSeries:
        query = "SELECT * FROM candles WHERE ticker = ? AND interval_minutes = ?"
        params: list[Any] = [ticker, interval_minutes]
        if start_ts is not None:
            query += " AND end_period_ts >= ?"
            params.append(start_ts)
        if end_ts is not None:
            query += " AND end_period_ts <= ?"
            params.append(end_ts)
        query += " ORDER BY end_period_ts ASC"
        rows = list(self.connection.execute(query, params).fetchall())
        if include_latest_before_start and start_ts is not None:
            previous = self.connection.execute(
                """
                SELECT * FROM candles
                WHERE ticker = ? AND interval_minutes = ? AND end_period_ts < ?
                ORDER BY end_period_ts DESC
                LIMIT 1
                """,
                (ticker, interval_minutes, start_ts),
            ).fetchone()
            if previous is not None:
                rows.insert(0, previous)
        candles = [
            Candle(
                end_period_ts=row["end_period_ts"],
                price_open=to_decimal(row["price_open"]),
                price_low=to_decimal(row["price_low"]),
                price_high=to_decimal(row["price_high"]),
                price_close=to_decimal(row["price_close"]),
                price_mean=to_decimal(row["price_mean"]),
                yes_bid_close=to_decimal(row["yes_bid_close"]),
                yes_ask_close=to_decimal(row["yes_ask_close"]),
                volume_fp=to_decimal(row["volume_fp"]) or 0,
                open_interest_fp=to_decimal(row["open_interest_fp"]) or 0,
            )
            for row in rows
        ]
        return CandleSeries(ticker=ticker, interval_minutes=interval_minutes, candles=candles)

    def load_recent_trades(self, ticker: str, min_ts_ms: int) -> list[TradePrint]:
        rows = self.connection.execute(
            "SELECT * FROM trades WHERE ticker = ? AND ts_ms >= ? ORDER BY ts_ms ASC",
            (ticker, min_ts_ms),
        ).fetchall()
        return [
            TradePrint(
                ticker=row["ticker"],
                yes_price=to_decimal(row["yes_price_dollars"]) or 0,
                no_price=to_decimal(row["no_price_dollars"]) or 0,
                count_fp=to_decimal(row["count_fp"]) or 0,
                taker_side=row["taker_side"],
                ts_ms=row["ts_ms"],
            )
            for row in rows
        ]

    def get_position(self, ticker: str) -> PositionState:
        row = self.connection.execute("SELECT * FROM positions WHERE ticker = ?", (ticker,)).fetchone()
        if row is None:
            return PositionState.flat(ticker)
        side = row["side"]
        return PositionState(
            ticker=row["ticker"],
            side=None if side is None else Side(side),
            position_fp=to_decimal(row["position_fp"], Decimal("0")) or Decimal("0"),
            position_cost_dollars=to_decimal(row["position_cost_dollars"], Decimal("0")) or Decimal("0"),
            realized_pnl_dollars=to_decimal(row["realized_pnl_dollars"], Decimal("0")) or Decimal("0"),
            fees_paid_dollars=to_decimal(row["fees_paid_dollars"], Decimal("0")) or Decimal("0"),
            average_price=to_decimal(row["average_price"]),
            opened_at=parse_datetime(row["opened_at"]),
            updated_at=parse_datetime(row["updated_at"]) or datetime.now(UTC),
        )

    def list_open_orders(self, ticker: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT payload_json FROM orders WHERE status = 'resting'"
        params: list[Any] = []
        if ticker is not None:
            query += " AND ticker = ?"
            params.append(ticker)
        rows = self.connection.execute(query, params).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]

    def list_fills(self, ticker: str | None = None, order_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT payload_json FROM fills WHERE 1=1"
        params: list[Any] = []
        if ticker is not None:
            query += " AND ticker = ?"
            params.append(ticker)
        if order_id is not None:
            query += " AND order_id = ?"
            params.append(order_id)
        query += " ORDER BY COALESCE(ts, 0) ASC, created_time ASC"
        rows = self.connection.execute(query, params).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]

    def latest_fill_ts(self, ticker: str | None = None) -> int | None:
        query = "SELECT MAX(ts) AS max_ts FROM fills WHERE 1=1"
        params: list[Any] = []
        if ticker is not None:
            query += " AND ticker = ?"
            params.append(ticker)
        row = self.connection.execute(query, params).fetchone()
        if row is None or row["max_ts"] is None:
            return None
        return int(row["max_ts"])

    def mark_orders_status(self, order_ids: Iterable[str], status: str) -> int:
        updated = 0
        now_iso = datetime.now(UTC).isoformat()
        for order_id in order_ids:
            row = self.connection.execute("SELECT payload_json FROM orders WHERE order_id = ?", (order_id,)).fetchone()
            if row is None:
                continue
            payload = json.loads(row["payload_json"])
            payload["status"] = status
            payload["last_update_time"] = now_iso
            self.connection.execute(
                "UPDATE orders SET status = ?, last_update_time = ?, payload_json = ? WHERE order_id = ?",
                (status, now_iso, stable_json_dumps(payload), order_id),
            )
            updated += 1
        self.connection.commit()
        return updated

    def list_positions(self, *, active_only: bool = False) -> list[PositionState]:
        rows = self.connection.execute("SELECT * FROM positions ORDER BY ticker ASC").fetchall()
        positions: list[PositionState] = []
        for row in rows:
            side = row["side"]
            position = PositionState(
                ticker=row["ticker"],
                side=None if side is None else Side(side),
                position_fp=to_decimal(row["position_fp"], Decimal("0")) or Decimal("0"),
                position_cost_dollars=to_decimal(row["position_cost_dollars"], Decimal("0")) or Decimal("0"),
                realized_pnl_dollars=to_decimal(row["realized_pnl_dollars"], Decimal("0")) or Decimal("0"),
                fees_paid_dollars=to_decimal(row["fees_paid_dollars"], Decimal("0")) or Decimal("0"),
                average_price=to_decimal(row["average_price"]),
                opened_at=parse_datetime(row["opened_at"]),
                updated_at=parse_datetime(row["updated_at"]) or datetime.now(UTC),
            )
            if active_only and position.position_fp == 0:
                continue
            positions.append(position)
        return positions

    def latest_run_summaries(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM run_summaries ORDER BY started_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            {
                "run_id": row["run_id"],
                "mode": row["mode"],
                "config_hash": row["config_hash"],
                "started_at": row["started_at"],
                "finished_at": row["finished_at"],
                "summary": json.loads(row["summary_json"]) if row["summary_json"] else None,
            }
            for row in rows
        ]

    def active_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM run_summaries WHERE finished_at IS NULL ORDER BY started_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            {
                "run_id": row["run_id"],
                "mode": row["mode"],
                "config_hash": row["config_hash"],
                "started_at": row["started_at"],
                "finished_at": row["finished_at"],
                "summary": json.loads(row["summary_json"]) if row["summary_json"] else None,
            }
            for row in rows
        ]

    def latest_run_events(
        self,
        *,
        limit: int = 20,
        run_id: str | None = None,
        event_type: str | None = None,
        levels: Iterable[str] | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM run_events WHERE 1=1"
        params: list[Any] = []
        if run_id is not None:
            query += " AND run_id = ?"
            params.append(run_id)
        if event_type is not None:
            query += " AND event_type = ?"
            params.append(event_type)
        if levels:
            normalized = [level.upper() for level in levels]
            placeholders = ", ".join("?" for _ in normalized)
            query += f" AND level IN ({placeholders})"
            params.extend(normalized)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        rows = self.connection.execute(query, params).fetchall()
        return [
            {
                "id": row["id"],
                "run_id": row["run_id"],
                "event_type": row["event_type"],
                "level": row["level"],
                "created_at": row["created_at"],
                "payload": json.loads(row["payload_json"]),
            }
            for row in rows
        ]

    def distinct_market_tickers(self, series_ticker: str) -> list[str]:
        rows = self.connection.execute(
            "SELECT ticker FROM markets WHERE series_ticker = ? ORDER BY close_time ASC",
            (series_ticker,),
        ).fetchall()
        return [row["ticker"] for row in rows]

    def latest_market_update(self, series_ticker: str) -> datetime | None:
        row = self.connection.execute(
            "SELECT MAX(updated_at) AS updated_at FROM markets WHERE series_ticker = ?",
            (series_ticker,),
        ).fetchone()
        if row is None or row["updated_at"] is None:
            return None
        return parse_datetime(row["updated_at"])

    def list_markets(self, series_ticker: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT payload_json FROM markets WHERE 1=1"
        params: list[Any] = []
        if series_ticker is not None:
            query += " AND series_ticker = ?"
            params.append(series_ticker)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        rows = self.connection.execute(query, params).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]

    def list_weather_station_mappings(self) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT payload_json FROM weather_station_mappings ORDER BY series_ticker ASC"
        ).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]

    def list_market_settlement_metadata(
        self,
        *,
        series_ticker: str | None = None,
        event_ticker: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT payload_json FROM market_settlement_metadata WHERE 1=1"
        params: list[Any] = []
        if series_ticker is not None:
            query += " AND series_ticker = ?"
            params.append(series_ticker)
        if event_ticker is not None:
            query += " AND event_ticker = ?"
            params.append(event_ticker)
        query += " ORDER BY target_date ASC, ticker ASC"
        rows = self.connection.execute(query, params).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]

    def latest_weather_observation(self, station_id: str, *, source: str = "nws") -> dict[str, Any] | None:
        row = self.connection.execute(
            """
            SELECT payload_json FROM weather_observations
            WHERE station_id = ? AND source = ?
            ORDER BY observed_at DESC
            LIMIT 1
            """,
            (station_id, source),
        ).fetchone()
        return None if row is None else json.loads(row["payload_json"])

    def load_weather_observations(
        self,
        station_id: str,
        *,
        start: str | None = None,
        end: str | None = None,
        source: str = "nws",
    ) -> list[dict[str, Any]]:
        query = "SELECT payload_json FROM weather_observations WHERE station_id = ? AND source = ?"
        params: list[Any] = [station_id, source]
        if start is not None:
            query += " AND observed_at >= ?"
            params.append(start)
        if end is not None:
            query += " AND observed_at <= ?"
            params.append(end)
        query += " ORDER BY observed_at ASC"
        rows = self.connection.execute(query, params).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]

    def load_weather_forecasts(
        self,
        *,
        series_ticker: str | None = None,
        station_id: str | None = None,
        start: str | None = None,
        end: str | None = None,
        generated_before: str | None = None,
        source: str = "nws",
    ) -> list[dict[str, Any]]:
        query = "SELECT payload_json FROM weather_forecasts WHERE source = ?"
        params: list[Any] = [source]
        if series_ticker is not None:
            query += " AND series_ticker = ?"
            params.append(series_ticker)
        if station_id is not None:
            query += " AND station_id = ?"
            params.append(station_id)
        if start is not None:
            query += " AND forecast_end > ?"
            params.append(start)
        if end is not None:
            query += " AND forecast_start < ?"
            params.append(end)
        if generated_before is not None:
            query += " AND generated_at <= ?"
            params.append(generated_before)
        query += " ORDER BY generated_at ASC, forecast_start ASC"
        rows = self.connection.execute(query, params).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]

    def load_climate_daily(
        self,
        station_id: str,
        *,
        start: str | None = None,
        end: str | None = None,
        source: str = "noaa_cdo",
    ) -> list[dict[str, Any]]:
        query = "SELECT payload_json FROM climate_daily WHERE station_id = ? AND source = ?"
        params: list[Any] = [station_id, source]
        if start is not None:
            query += " AND observation_date >= ?"
            params.append(start)
        if end is not None:
            query += " AND observation_date <= ?"
            params.append(end)
        query += " ORDER BY observation_date ASC"
        rows = self.connection.execute(query, params).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]
