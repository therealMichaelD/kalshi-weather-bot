from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any


class WeatherMetric(StrEnum):
    MAX_TEMPERATURE_F = "max_temperature_f"


class SettlementPredicateType(StrEnum):
    GREATER_THAN = "greater_than"
    LESS_THAN = "less_than"
    BETWEEN_INCLUSIVE = "between_inclusive"
    UNKNOWN = "unknown"


@dataclass(slots=True)
class WeatherStationMapping:
    series_ticker: str
    city: str
    settlement_station_name: str
    nws_station_id: str
    noaa_station_id: str
    timezone: str
    latitude: Decimal | None = None
    longitude: Decimal | None = None
    noaa_dataset_id: str = "GHCND"
    settlement_source: str = "NWS Climatological Report (Daily)"
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True, slots=True)
class SettlementPredicate:
    type: SettlementPredicateType
    lower_f: Decimal | None = None
    upper_f: Decimal | None = None

    def resolves_yes(self, value_f: Decimal) -> bool:
        if self.type == SettlementPredicateType.GREATER_THAN:
            return self.lower_f is not None and value_f > self.lower_f
        if self.type == SettlementPredicateType.LESS_THAN:
            return self.upper_f is not None and value_f < self.upper_f
        if self.type == SettlementPredicateType.BETWEEN_INCLUSIVE:
            return (
                self.lower_f is not None
                and self.upper_f is not None
                and self.lower_f <= value_f <= self.upper_f
            )
        return False


@dataclass(slots=True)
class MarketSettlementMetadata:
    ticker: str
    event_ticker: str | None
    series_ticker: str
    target_date: date
    station_name: str
    nws_station_id: str | None
    noaa_station_id: str | None
    timezone: str
    metric: WeatherMetric
    unit: str
    predicate: SettlementPredicate
    close_time_utc: datetime | None
    last_trading_time_local: datetime | None
    measurement_start_utc: datetime
    measurement_end_utc: datetime
    expected_expiration_time: datetime | None
    latest_expiration_time: datetime | None
    settlement_source: str
    rule_text: str
    raw_market: dict[str, Any]
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(slots=True)
class WeatherObservation:
    station_id: str
    observed_at: datetime
    source: str
    temperature_f: Decimal | None = None
    dewpoint_f: Decimal | None = None
    relative_humidity_pct: Decimal | None = None
    wind_speed_mph: Decimal | None = None
    wind_direction_degrees: Decimal | None = None
    barometric_pressure_pa: Decimal | None = None
    cloud_cover: str | None = None
    text_description: str | None = None
    raw_payload: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ForecastPeriod:
    series_ticker: str
    station_id: str
    source: str
    forecast_start: datetime
    forecast_end: datetime
    generated_at: datetime
    is_daytime: bool | None = None
    temperature_f: Decimal | None = None
    probability_precip_pct: Decimal | None = None
    relative_humidity_pct: Decimal | None = None
    wind_speed_mph: Decimal | None = None
    wind_direction: str | None = None
    short_forecast: str | None = None
    detailed_forecast: str | None = None
    raw_payload: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DailyClimateRecord:
    station_id: str
    observation_date: date
    source: str
    dataset_id: str
    timezone: str
    tmax_f: Decimal | None = None
    tmin_f: Decimal | None = None
    prcp_in: Decimal | None = None
    snow_in: Decimal | None = None
    attributes: dict[str, str | None] = field(default_factory=dict)
    raw_payload: list[dict[str, Any]] = field(default_factory=list)
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
