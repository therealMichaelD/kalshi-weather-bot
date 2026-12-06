from __future__ import annotations

import re
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

from ..config import WeatherConfig, WeatherSeriesConfig
from ..utils import parse_datetime, to_decimal
from .models import (
    MarketSettlementMetadata,
    SettlementPredicate,
    SettlementPredicateType,
    WeatherMetric,
    WeatherStationMapping,
)

MONTHS = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}

EVENT_DATE_RE = re.compile(r"-(?P<yy>\d{2})(?P<month>JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)(?P<day>\d{2})")
RULE_STATION_RE = re.compile(r"recorded in (?P<station>.+?) for [A-Z][a-z]+ \d{1,2}, \d{4}", re.IGNORECASE)
BETWEEN_RE = re.compile(r"between\s+(?P<low>-?\d+(?:\.\d+)?)\s*-\s*(?P<high>-?\d+(?:\.\d+)?)", re.IGNORECASE)
GREATER_RE = re.compile(r"greater than\s+(?P<threshold>-?\d+(?:\.\d+)?)", re.IGNORECASE)
LESS_RE = re.compile(r"less than\s+(?P<threshold>-?\d+(?:\.\d+)?)", re.IGNORECASE)
TITLE_BETWEEN_RE = re.compile(r"be\s+(?P<low>-?\d+(?:\.\d+)?)\s*-\s*(?P<high>-?\d+(?:\.\d+)?)\s*°", re.IGNORECASE)
TITLE_GREATER_RE = re.compile(r"be\s*>\s*(?P<threshold>-?\d+(?:\.\d+)?)\s*°", re.IGNORECASE)
TITLE_LESS_RE = re.compile(r"be\s*<\s*(?P<threshold>-?\d+(?:\.\d+)?)\s*°", re.IGNORECASE)


class SettlementMetadataError(ValueError):
    pass


class SettlementMetadataResolver:
    def __init__(self, config: WeatherConfig) -> None:
        self.config = config
        self._mappings = {mapping.series_ticker: mapping for mapping in config.series}

    def station_mappings(self) -> list[WeatherStationMapping]:
        return [station_mapping_from_config(mapping) for mapping in self.config.series]

    def parse_market(self, market: dict) -> MarketSettlementMetadata:
        ticker = market["ticker"]
        series_ticker = market.get("series_ticker") or self._series_from_ticker(ticker)
        if series_ticker is None:
            raise SettlementMetadataError(f"Cannot infer series ticker for {ticker}")
        mapping = self._mappings.get(series_ticker)
        if mapping is None:
            raise SettlementMetadataError(f"No weather station mapping configured for {series_ticker}")

        rule_text = market.get("rules_primary") or market.get("title") or ""
        target_date = parse_target_date(market)
        station_name = parse_station_name(rule_text) or mapping.settlement_station_name
        predicate = parse_predicate(market, rule_text)
        timezone = ZoneInfo(mapping.timezone)
        measurement_start_local = datetime.combine(target_date, time.min, tzinfo=timezone)
        measurement_end_local = measurement_start_local + timedelta(days=1)
        close_time_utc = parse_datetime(market.get("close_time"))
        expected_expiration_time = parse_datetime(market.get("expected_expiration_time") or market.get("expiration_time"))
        latest_expiration_time = parse_datetime(market.get("latest_expiration_time") or market.get("expiration_time"))

        return MarketSettlementMetadata(
            ticker=ticker,
            event_ticker=market.get("event_ticker"),
            series_ticker=series_ticker,
            target_date=target_date,
            station_name=station_name,
            nws_station_id=mapping.nws_station_id,
            noaa_station_id=mapping.noaa_station_id,
            timezone=mapping.timezone,
            metric=WeatherMetric.MAX_TEMPERATURE_F,
            unit="F",
            predicate=predicate,
            close_time_utc=close_time_utc,
            last_trading_time_local=close_time_utc.astimezone(timezone) if close_time_utc else None,
            measurement_start_utc=measurement_start_local.astimezone(UTC),
            measurement_end_utc=measurement_end_local.astimezone(UTC),
            expected_expiration_time=expected_expiration_time,
            latest_expiration_time=latest_expiration_time,
            settlement_source=mapping.settlement_source,
            rule_text=rule_text,
            raw_market=market,
        )

    def parse_markets(self, markets: list[dict]) -> list[MarketSettlementMetadata]:
        metadata: list[MarketSettlementMetadata] = []
        for market in markets:
            try:
                metadata.append(self.parse_market(market))
            except SettlementMetadataError:
                continue
        return metadata

    @staticmethod
    def _series_from_ticker(ticker: str) -> str | None:
        parts = ticker.split("-")
        return parts[0] if parts else None


def station_mapping_from_config(mapping: WeatherSeriesConfig) -> WeatherStationMapping:
    return WeatherStationMapping(
        series_ticker=mapping.series_ticker,
        city=mapping.city,
        settlement_station_name=mapping.settlement_station_name,
        nws_station_id=mapping.nws_station_id,
        noaa_station_id=mapping.noaa_station_id,
        timezone=mapping.timezone,
        latitude=mapping.latitude,
        longitude=mapping.longitude,
        noaa_dataset_id=mapping.noaa_dataset_id,
        settlement_source=mapping.settlement_source,
    )


def parse_target_date(market: dict) -> date:
    event_ticker = market.get("event_ticker") or market.get("ticker")
    if event_ticker:
        match = EVENT_DATE_RE.search(event_ticker)
        if match:
            year = 2000 + int(match.group("yy"))
            month = MONTHS[match.group("month")]
            day = int(match.group("day"))
            return date(year, month, day)
    rule_text = market.get("rules_primary") or ""
    match = re.search(r"for ([A-Z][a-z]+ \d{1,2}, \d{4})", rule_text)
    if match:
        return datetime.strptime(match.group(1), "%B %d, %Y").date()
    raise SettlementMetadataError(f"Cannot infer target date for {market.get('ticker')}")


def parse_station_name(rule_text: str) -> str | None:
    match = RULE_STATION_RE.search(rule_text)
    if match:
        return " ".join(match.group("station").split())
    return None


def parse_predicate(market: dict, rule_text: str) -> SettlementPredicate:
    floor = normalize_strike(to_decimal(market.get("floor_strike")))
    cap = normalize_strike(to_decimal(market.get("cap_strike")))
    if floor is not None and cap is not None:
        return SettlementPredicate(
            type=SettlementPredicateType.BETWEEN_INCLUSIVE,
            lower_f=floor,
            upper_f=cap,
        )
    if floor is not None:
        return SettlementPredicate(type=SettlementPredicateType.GREATER_THAN, lower_f=floor)
    if cap is not None:
        return SettlementPredicate(type=SettlementPredicateType.LESS_THAN, upper_f=cap)

    between = BETWEEN_RE.search(rule_text) or TITLE_BETWEEN_RE.search(rule_text)
    if between:
        return SettlementPredicate(
            type=SettlementPredicateType.BETWEEN_INCLUSIVE,
            lower_f=Decimal(between.group("low")),
            upper_f=Decimal(between.group("high")),
        )
    greater = GREATER_RE.search(rule_text) or TITLE_GREATER_RE.search(rule_text)
    if greater:
        return SettlementPredicate(
            type=SettlementPredicateType.GREATER_THAN,
            lower_f=Decimal(greater.group("threshold")),
        )
    less = LESS_RE.search(rule_text) or TITLE_LESS_RE.search(rule_text)
    if less:
        return SettlementPredicate(
            type=SettlementPredicateType.LESS_THAN,
            upper_f=Decimal(less.group("threshold")),
        )
    return SettlementPredicate(type=SettlementPredicateType.UNKNOWN)


def normalize_strike(value: Decimal | None) -> Decimal | None:
    if value is None:
        return None
    if Decimal("0") < abs(value) < Decimal("1"):
        return value * Decimal("1000000")
    return value
