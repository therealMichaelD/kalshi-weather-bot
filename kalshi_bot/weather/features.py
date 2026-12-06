from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from ..storage.sqlite import SQLiteStore
from ..utils import parse_datetime, to_decimal
from .dataset import build_weather_training_dataset


@dataclass(frozen=True, slots=True)
class NWSFeatureConfig:
    observation_lookback_hours: int = 6
    max_observation_age_minutes: int = 180
    max_forecast_age_minutes: int = 720


def build_nws_feature_index(
    store: SQLiteStore,
    rows: list[dict[str, Any]],
    *,
    config: NWSFeatureConfig | None = None,
    as_of_utc: datetime | None = None,
) -> dict[str, dict[str, Any]]:
    feature_config = config or NWSFeatureConfig()
    events = _event_rows(rows)
    return {
        event_ticker: build_nws_features_for_event(
            store,
            event,
            config=feature_config,
            as_of_utc=as_of_utc,
        )
        for event_ticker, event in events.items()
    }


def build_nws_features_for_event(
    store: SQLiteStore,
    event_row: dict[str, Any],
    *,
    config: NWSFeatureConfig | None = None,
    as_of_utc: datetime | None = None,
) -> dict[str, Any]:
    feature_config = config or NWSFeatureConfig()
    event_ticker = event_row.get("event_ticker")
    station_id = event_row.get("nws_station_id")
    measurement_start = parse_datetime(event_row.get("measurement_start_utc"))
    measurement_end = parse_datetime(event_row.get("measurement_end_utc"))
    as_of = as_of_utc or measurement_start
    if as_of is not None and as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=UTC)
    if not event_ticker or not station_id or measurement_start is None or measurement_end is None or as_of is None:
        return _feature_base(event_row, as_of, "missing_event_station_or_window")

    forecast_rows = store.load_weather_forecasts(
        series_ticker=event_row.get("series_ticker"),
        station_id=station_id,
        start=as_of.isoformat(),
        end=measurement_end.isoformat(),
        generated_before=as_of.isoformat(),
    )
    forecast_snapshot = _latest_forecast_snapshot(forecast_rows)

    observation_start = as_of - timedelta(hours=feature_config.observation_lookback_hours)
    observations = store.load_weather_observations(
        station_id,
        start=observation_start.isoformat(),
        end=as_of.isoformat(),
    )
    latest_observation = _latest_observation(observations)

    if not forecast_snapshot:
        features = _feature_base(event_row, as_of, "missing_forecast_snapshot")
        features.update(_observation_features(latest_observation, as_of, feature_config))
        return features

    features = _feature_base(event_row, as_of, "ok")
    features.update(_forecast_features(forecast_snapshot, as_of, measurement_end, feature_config))
    features.update(_observation_features(latest_observation, as_of, feature_config))
    forecast_high = features.get("forecast_high_f")
    current_temp = features.get("current_temp_f")
    if forecast_high is not None and current_temp is not None:
        features["modeled_forecast_high_f"] = max(float(forecast_high), float(current_temp))
        features["current_temp_gap_to_forecast_high_f"] = round(float(features["modeled_forecast_high_f"]) - float(current_temp), 6)
    elif forecast_high is not None:
        features["modeled_forecast_high_f"] = forecast_high
    else:
        features["feature_status"] = "missing_forecast_temperature"
    return features


def summarize_nws_feature_coverage(features_by_event: dict[str, dict[str, Any]]) -> dict[str, Any]:
    statuses = Counter(feature.get("feature_status") for feature in features_by_event.values())
    ok_features = [feature for feature in features_by_event.values() if feature.get("feature_status") == "ok"]
    return {
        "events_total": len(features_by_event),
        "events_with_ok_features": len(ok_features),
        "event_feature_rate": _ratio(len(ok_features), len(features_by_event)),
        "feature_status_counts": dict(statuses),
        "forecast_generated_start": min((feature.get("forecast_generated_at") for feature in ok_features if feature.get("forecast_generated_at")), default=None),
        "forecast_generated_end": max((feature.get("forecast_generated_at") for feature in ok_features if feature.get("forecast_generated_at")), default=None),
        "as_of_start": min((feature.get("as_of_utc") for feature in features_by_event.values() if feature.get("as_of_utc")), default=None),
        "as_of_end": max((feature.get("as_of_utc") for feature in features_by_event.values() if feature.get("as_of_utc")), default=None),
    }


def build_nws_feature_coverage_report(
    store: SQLiteStore,
    *,
    series_ticker: str,
    config: NWSFeatureConfig | None = None,
    include_events: bool = False,
) -> dict[str, Any]:
    dataset = build_weather_training_dataset(store, series_ticker=series_ticker, include_rows=True)
    trainable_rows = [
        row
        for row in dataset.get("contracts", [])
        if row.get("use_for_training") is True and row.get("training_label") in {0, 1}
    ]
    features = build_nws_feature_index(store, trainable_rows, config=config)
    coverage = summarize_nws_feature_coverage(features)
    forecast_rows = store.load_weather_forecasts(series_ticker=series_ticker)
    station_ids = sorted({row.get("nws_station_id") for row in trainable_rows if row.get("nws_station_id")})
    observation_rows = [
        observation
        for station_id in station_ids
        for observation in store.load_weather_observations(station_id)
    ]
    report: dict[str, Any] = {
        "series_ticker": series_ticker,
        "snapshot_inventory": {
            "forecast_snapshots": len({row.get("generated_at") for row in forecast_rows if row.get("generated_at")}),
            "forecast_periods": len(forecast_rows),
            "forecast_generated_start": _min_value(row.get("generated_at") for row in forecast_rows),
            "forecast_generated_end": _max_value(row.get("generated_at") for row in forecast_rows),
            "forecast_start": _min_value(row.get("forecast_start") for row in forecast_rows),
            "forecast_end": _max_value(row.get("forecast_end") for row in forecast_rows),
            "observations": len(observation_rows),
            "observation_start": _min_value(row.get("observed_at") for row in observation_rows),
            "observation_end": _max_value(row.get("observed_at") for row in observation_rows),
        },
        "trusted_training_coverage": {
            **coverage,
            "contracts_total": len(trainable_rows),
            "contracts_with_ok_features": sum(
                1 for row in trainable_rows if (features.get(row.get("event_ticker")) or {}).get("feature_status") == "ok"
            ),
        },
    }
    if include_events:
        report["events"] = [
            {
                "event_ticker": event_ticker,
                "target_date": feature.get("target_date"),
                "feature_status": feature.get("feature_status"),
                "as_of_utc": feature.get("as_of_utc"),
                "forecast_generated_at": feature.get("forecast_generated_at"),
                "forecast_high_f": feature.get("forecast_high_f"),
                "current_temp_f": feature.get("current_temp_f"),
            }
            for event_ticker, feature in sorted(features.items())
        ]
    return report


def _event_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    events = {}
    for row in sorted(rows, key=lambda item: (item.get("target_date") or "", item.get("event_ticker") or "")):
        event_ticker = row.get("event_ticker")
        if event_ticker and event_ticker not in events:
            events[event_ticker] = row
    return events


def _feature_base(event_row: dict[str, Any], as_of: datetime | None, status: str) -> dict[str, Any]:
    return {
        "series_ticker": event_row.get("series_ticker"),
        "event_ticker": event_row.get("event_ticker"),
        "target_date": event_row.get("target_date"),
        "nws_station_id": event_row.get("nws_station_id"),
        "noaa_station_id": event_row.get("noaa_station_id"),
        "as_of_utc": as_of.astimezone(UTC).isoformat() if as_of is not None else None,
        "measurement_start_utc": event_row.get("measurement_start_utc"),
        "measurement_end_utc": event_row.get("measurement_end_utc"),
        "feature_status": status,
    }


def _latest_forecast_snapshot(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_generated_at: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        generated_at = row.get("generated_at")
        if generated_at:
            by_generated_at.setdefault(generated_at, []).append(row)
    if not by_generated_at:
        return []
    latest_generated_at = max(by_generated_at)
    return sorted(by_generated_at[latest_generated_at], key=lambda item: item.get("forecast_start") or "")


def _latest_observation(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    return max(rows, key=lambda item: item.get("observed_at") or "")


def _forecast_features(
    rows: list[dict[str, Any]],
    as_of: datetime,
    measurement_end: datetime,
    config: NWSFeatureConfig,
) -> dict[str, Any]:
    generated_at = parse_datetime(rows[0].get("generated_at"))
    temperatures = [_float(row.get("temperature_f")) for row in rows]
    temperatures = [value for value in temperatures if value is not None]
    pop_values = [_float(row.get("probability_precip_pct")) for row in rows]
    pop_values = [value for value in pop_values if value is not None]
    humidity_values = [_float(row.get("relative_humidity_pct")) for row in rows]
    humidity_values = [value for value in humidity_values if value is not None]
    wind_values = [_float(row.get("wind_speed_mph")) for row in rows]
    wind_values = [value for value in wind_values if value is not None]
    descriptions = " ".join(str(row.get("short_forecast") or "") for row in rows).lower()
    forecast_age = _minutes_between(generated_at, as_of)
    hours_left = max((measurement_end - as_of).total_seconds() / 3600, 0)
    return {
        "forecast_generated_at": generated_at.astimezone(UTC).isoformat() if generated_at else None,
        "forecast_age_minutes": _round_float(forecast_age),
        "forecast_is_stale": None if forecast_age is None else forecast_age > config.max_forecast_age_minutes,
        "forecast_period_count": len(rows),
        "hours_until_measurement_end": round(hours_left, 6),
        "forecast_high_f": _round_float(max(temperatures)) if temperatures else None,
        "forecast_low_f": _round_float(min(temperatures)) if temperatures else None,
        "forecast_mean_f": _round_float(_mean(temperatures)),
        "forecast_max_pop_pct": _round_float(max(pop_values)) if pop_values else None,
        "forecast_mean_pop_pct": _round_float(_mean(pop_values)),
        "forecast_mean_humidity_pct": _round_float(_mean(humidity_values)),
        "forecast_mean_wind_mph": _round_float(_mean(wind_values)),
        "forecast_max_wind_mph": _round_float(max(wind_values)) if wind_values else None,
        "forecast_cloudy_period_count": _keyword_count(descriptions, ("cloud", "overcast")),
        "forecast_precip_period_count": _keyword_count(descriptions, ("rain", "shower", "thunder", "snow")),
    }


def _observation_features(
    observation: dict[str, Any] | None,
    as_of: datetime,
    config: NWSFeatureConfig,
) -> dict[str, Any]:
    if observation is None:
        return {
            "current_observed_at": None,
            "observation_age_minutes": None,
            "observation_is_stale": None,
            "current_temp_f": None,
            "current_dewpoint_f": None,
            "current_humidity_pct": None,
            "current_wind_mph": None,
            "current_cloud_cover": None,
        }
    observed_at = parse_datetime(observation.get("observed_at"))
    age = _minutes_between(observed_at, as_of)
    return {
        "current_observed_at": observed_at.astimezone(UTC).isoformat() if observed_at else None,
        "observation_age_minutes": _round_float(age),
        "observation_is_stale": None if age is None else age > config.max_observation_age_minutes,
        "current_temp_f": _round_float(_float(observation.get("temperature_f"))),
        "current_dewpoint_f": _round_float(_float(observation.get("dewpoint_f"))),
        "current_humidity_pct": _round_float(_float(observation.get("relative_humidity_pct"))),
        "current_wind_mph": _round_float(_float(observation.get("wind_speed_mph"))),
        "current_cloud_cover": observation.get("cloud_cover"),
    }


def _float(value: Any) -> float | None:
    decimal_value = to_decimal(value)
    return None if decimal_value is None else float(decimal_value)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _minutes_between(left: datetime | None, right: datetime) -> float | None:
    if left is None:
        return None
    return (right - left).total_seconds() / 60


def _keyword_count(text: str, keywords: tuple[str, ...]) -> int:
    if not text:
        return 0
    return sum(text.count(keyword) for keyword in keywords)


def _round_float(value: float | None) -> float | None:
    if value is None:
        return None
    return round(value, 6)


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator, 6)


def _min_value(values: Any) -> Any:
    items = [value for value in values if value is not None]
    return min(items) if items else None


def _max_value(values: Any) -> Any:
    items = [value for value in values if value is not None]
    return max(items) if items else None
