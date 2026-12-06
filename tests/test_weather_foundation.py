from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

from kalshi_bot.clients.weather import date_chunks, normalize_noaa_daily_records, normalize_nws_observation
from kalshi_bot.config import AppConfig
from kalshi_bot.storage.sqlite import SQLiteStore
from kalshi_bot.weather.models import ForecastPeriod, SettlementPredicateType
from kalshi_bot.weather.settlement import SettlementMetadataResolver


def _config() -> AppConfig:
    return AppConfig.model_validate(
        {
            "kalshi": {"environment": "demo"},
            "universe": {"series_ticker": "KXHIGHNY"},
        }
    )


def _weather_market() -> dict:
    return {
        "ticker": "KXHIGHNY-26FEB20-T46",
        "event_ticker": "KXHIGHNY-26FEB20",
        "series_ticker": "KXHIGHNY",
        "close_time": "2026-02-21T04:59:00Z",
        "expected_expiration_time": "2026-02-21T15:00:00Z",
        "latest_expiration_time": "2026-02-27T15:00:00Z",
        "floor_strike": 46,
        "rules_primary": (
            "If the highest temperature recorded in Central Park, New York for February 20, 2026 "
            "as reported by the National Weather Service's Climatological Report (Daily), "
            "is greater than 46°, then the market resolves to Yes."
        ),
    }


def test_settlement_metadata_extracts_station_timezone_cutoff_and_rule() -> None:
    metadata = SettlementMetadataResolver(_config().weather).parse_market(_weather_market())

    assert metadata.target_date.isoformat() == "2026-02-20"
    assert metadata.station_name == "Central Park, New York"
    assert metadata.nws_station_id == "KNYC"
    assert metadata.noaa_station_id == "GHCND:USW00094728"
    assert metadata.timezone == "America/New_York"
    assert metadata.last_trading_time_local is not None
    assert metadata.last_trading_time_local.isoformat() == "2026-02-20T23:59:00-05:00"
    assert metadata.measurement_start_utc.isoformat() == "2026-02-20T05:00:00+00:00"
    assert metadata.measurement_end_utc.isoformat() == "2026-02-21T05:00:00+00:00"
    assert metadata.predicate.type == SettlementPredicateType.GREATER_THAN
    assert metadata.predicate.lower_f == Decimal("46")
    assert metadata.predicate.resolves_yes(Decimal("47"))
    assert not metadata.predicate.resolves_yes(Decimal("46"))


def test_settlement_metadata_handles_ladder_buckets() -> None:
    market = {
        **_weather_market(),
        "ticker": "KXHIGHNY-26FEB20-B45.5",
        "floor_strike": 45,
        "cap_strike": 46,
        "rules_primary": (
            "If the highest temperature recorded in Central Park, New York for February 20, 2026 "
            "as reported by the National Weather Service's Climatological Report (Daily), "
            "is between 45-46°, then the market resolves to Yes."
        ),
    }

    metadata = SettlementMetadataResolver(_config().weather).parse_market(market)

    assert metadata.predicate.type == SettlementPredicateType.BETWEEN_INCLUSIVE
    assert metadata.predicate.resolves_yes(Decimal("45"))
    assert metadata.predicate.resolves_yes(Decimal("46"))
    assert not metadata.predicate.resolves_yes(Decimal("47"))


def test_settlement_metadata_parses_title_only_legacy_rules() -> None:
    market = {
        "ticker": "KXHIGHNY-24DEC11-B60.5",
        "event_ticker": "KXHIGHNY-24DEC11",
        "series_ticker": "KXHIGHNY",
        "status": "finalized",
        "result": "yes",
        "close_time": "2024-12-12T04:59:00Z",
        "title": "Will the **high temp in NYC** be 60-61° on Dec 11, 2024?",
    }

    metadata = SettlementMetadataResolver(_config().weather).parse_market(market)

    assert metadata.predicate.type == SettlementPredicateType.BETWEEN_INCLUSIVE
    assert metadata.predicate.lower_f == Decimal("60")
    assert metadata.predicate.upper_f == Decimal("61")
    assert metadata.predicate.resolves_yes(Decimal("60"))


def test_settlement_metadata_normalizes_scaled_api_strikes() -> None:
    market = {
        "ticker": "KXHIGHNY-25APR11-T55",
        "event_ticker": "KXHIGHNY-25APR11",
        "series_ticker": "KXHIGHNY",
        "status": "finalized",
        "result": "no",
        "close_time": "2025-04-12T03:59:00Z",
        "floor_strike": 0.000055,
        "rules_primary": (
            "If the highest temperature recorded in Central Park, New York for April 11, 2025 "
            "as reported by the National Weather Service's Climatological Report (Daily), "
            "is greater than 55°, then the market resolves to Yes."
        ),
    }

    metadata = SettlementMetadataResolver(_config().weather).parse_market(market)

    assert metadata.predicate.type == SettlementPredicateType.GREATER_THAN
    assert metadata.predicate.lower_f == Decimal("55.000000")
    assert metadata.predicate.resolves_yes(Decimal("56"))
    assert not metadata.predicate.resolves_yes(Decimal("55"))


def test_normalizes_nws_observation_units() -> None:
    observation = normalize_nws_observation(
        "KNYC",
        {
            "properties": {
                "timestamp": "2026-04-23T15:51:00+00:00",
                "temperature": {"value": 20, "unitCode": "wmoUnit:degC"},
                "dewpoint": {"value": 10, "unitCode": "wmoUnit:degC"},
                "relativeHumidity": {"value": 50},
                "windSpeed": {"value": 4.4704, "unitCode": "wmoUnit:m_s-1"},
                "windDirection": {"value": 180},
                "barometricPressure": {"value": 101325},
                "cloudLayers": [{"amount": "BKN"}],
                "textDescription": "Mostly Cloudy",
            }
        },
    )

    assert observation.temperature_f == Decimal("68.0")
    assert observation.dewpoint_f == Decimal("50.0")
    assert observation.wind_speed_mph == Decimal("10.00")
    assert observation.cloud_cover == "BKN"


def test_normalizes_noaa_daily_climate_rows() -> None:
    records = normalize_noaa_daily_records(
        [
            {"date": "2026-04-22T00:00:00", "datatype": "TMAX", "value": 75, "attributes": ",,W,"},
            {"date": "2026-04-22T00:00:00", "datatype": "TMIN", "value": 61, "attributes": ",,W,"},
            {"date": "2026-04-22T00:00:00", "datatype": "PRCP", "value": 0.12, "attributes": ",,W,"},
        ],
        station_id="GHCND:USW00094728",
        dataset_id="GHCND",
        timezone="America/New_York",
        units="standard",
    )

    assert len(records) == 1
    assert records[0].tmax_f == Decimal("75.0")
    assert records[0].tmin_f == Decimal("61.0")
    assert records[0].prcp_in == Decimal("0.12")


def test_noaa_date_chunks_stay_under_one_year() -> None:
    chunks = date_chunks(
        datetime(2024, 4, 24, tzinfo=UTC).date(),
        datetime(2026, 4, 24, tzinfo=UTC).date(),
    )

    assert chunks == [
        (datetime(2024, 4, 24, tzinfo=UTC).date(), datetime(2025, 4, 9, tzinfo=UTC).date()),
        (datetime(2025, 4, 10, tzinfo=UTC).date(), datetime(2026, 3, 26, tzinfo=UTC).date()),
        (datetime(2026, 3, 27, tzinfo=UTC).date(), datetime(2026, 4, 24, tzinfo=UTC).date()),
    ]


def test_store_persists_weather_foundation_tables(tmp_path) -> None:
    config = _config()
    resolver = SettlementMetadataResolver(config.weather)
    metadata = resolver.parse_market(_weather_market())
    observation = normalize_nws_observation(
        "KNYC",
        {"properties": {"timestamp": "2026-04-23T15:51:00Z", "temperature": {"value": 20, "unitCode": "wmoUnit:degC"}}},
    )
    forecast = ForecastPeriod(
        series_ticker="KXHIGHNY",
        station_id="KNYC",
        source="nws",
        forecast_start=datetime(2026, 4, 23, 16, tzinfo=UTC),
        forecast_end=datetime(2026, 4, 23, 17, tzinfo=UTC),
        generated_at=datetime(2026, 4, 23, 15, 55, tzinfo=UTC),
        temperature_f=Decimal("69.0"),
        short_forecast="Partly Sunny",
    )
    climate = normalize_noaa_daily_records(
        [{"date": "2026-04-22T00:00:00", "datatype": "TMAX", "value": 75}],
        station_id="GHCND:USW00094728",
        dataset_id="GHCND",
        timezone="America/New_York",
    )

    store = SQLiteStore(tmp_path / "weather.db")
    try:
        store.save_weather_station_mappings(resolver.station_mappings())
        store.save_market_settlement_metadata([metadata])
        store.save_weather_observations([observation])
        store.save_weather_forecasts([forecast])
        store.save_climate_daily(climate)

        assert store.list_weather_station_mappings()[0]["series_ticker"] == "KXHIGHNY"
        assert store.list_market_settlement_metadata(series_ticker="KXHIGHNY")[0]["ticker"] == metadata.ticker
        assert store.latest_weather_observation("KNYC")["temperature_f"] == "68.0"
        assert store.load_climate_daily("GHCND:USW00094728")[0]["tmax_f"] == "75.0"
    finally:
        store.close()
