from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from kalshi_bot.clients.weather import normalize_noaa_daily_records
from kalshi_bot.config import AppConfig
from kalshi_bot.storage.sqlite import SQLiteStore
from kalshi_bot.utils import parse_datetime
from kalshi_bot.weather.dataset import build_weather_training_dataset
from kalshi_bot.weather.features import build_nws_feature_coverage_report, build_nws_features_for_event
from kalshi_bot.weather.fair_value import (
    FairValueModelConfig,
    HistoricalClimatologyFairValueModel,
    build_nws_enhanced_fair_value_report,
    build_offline_fair_value_report,
)
from kalshi_bot.weather.models import ForecastPeriod, WeatherObservation
from kalshi_bot.weather.settlement import SettlementMetadataResolver


def _config() -> AppConfig:
    return AppConfig.model_validate(
        {
            "kalshi": {"environment": "demo"},
            "universe": {"series_ticker": "KXHIGHNY"},
        }
    )


def _event_code(target_date: date) -> str:
    return f"KXHIGHNY-{target_date.strftime('%y%b%d').upper()}"


def _market(
    target_date: date,
    suffix: str,
    result: str,
    *,
    floor: int | None = None,
    cap: int | None = None,
) -> dict:
    event_ticker = _event_code(target_date)
    payload = {
        "ticker": f"{event_ticker}-{suffix}",
        "event_ticker": event_ticker,
        "series_ticker": "KXHIGHNY",
        "status": "finalized",
        "result": result,
        "close_time": f"{(target_date + timedelta(days=1)).isoformat()}T04:59:00Z",
        "rules_primary": (
            f"If the highest temperature recorded in Central Park, New York for {target_date:%B %d, %Y} "
            "as reported by the National Weather Service's Climatological Report (Daily), "
            "then the market resolves to Yes."
        ),
    }
    if floor is not None:
        payload["floor_strike"] = floor
    if cap is not None:
        payload["cap_strike"] = cap
    return payload


def _ladder(target_date: date, high_f: int) -> list[dict]:
    return [
        _market(target_date, f"T{high_f}", "no", cap=high_f),
        _market(target_date, f"B{high_f}", "yes", floor=high_f, cap=high_f),
        _market(target_date, f"G{high_f}", "no", floor=high_f),
    ]


def _save_store(tmp_path, highs_by_date: dict[date, int], *, include_prior_history: bool = True) -> SQLiteStore:
    resolver = SettlementMetadataResolver(_config().weather)
    markets = [market for target_date, high in highs_by_date.items() for market in _ladder(target_date, high)]
    climate_rows = []
    if include_prior_history:
        first_date = min(highs_by_date)
        for index in range(14):
            climate_date = first_date - timedelta(days=14 - index)
            climate_rows.append({"date": f"{climate_date.isoformat()}T00:00:00", "datatype": "TMAX", "value": 45 + (index % 5)})
    for target_date, high in highs_by_date.items():
        climate_rows.append({"date": f"{target_date.isoformat()}T00:00:00", "datatype": "TMAX", "value": high})

    store = SQLiteStore(tmp_path / "fair-value.db")
    store.save_weather_station_mappings(resolver.station_mappings())
    store.save_markets(markets, series_ticker="KXHIGHNY")
    store.save_market_settlement_metadata([resolver.parse_market(market) for market in markets])
    store.save_climate_daily(
        normalize_noaa_daily_records(
            climate_rows,
            station_id="GHCND:USW00094728",
            dataset_id="GHCND",
            timezone="America/New_York",
        )
    )
    return store


def _save_nws_snapshots(
    store: SQLiteStore,
    highs_by_date: dict[date, int],
    *,
    generated_after_start: bool = False,
    forecast_bias: int = 0,
) -> None:
    metadata_by_event = {}
    for metadata in store.list_market_settlement_metadata(series_ticker="KXHIGHNY"):
        metadata_by_event.setdefault(metadata["event_ticker"], metadata)

    forecasts = []
    observations = []
    for target_date, high in highs_by_date.items():
        metadata = metadata_by_event[_event_code(target_date)]
        measurement_start = parse_datetime(metadata["measurement_start_utc"])
        assert measurement_start is not None
        generated_at = measurement_start + timedelta(hours=1) if generated_after_start else measurement_start - timedelta(hours=1)
        forecasts.append(
            ForecastPeriod(
                series_ticker="KXHIGHNY",
                station_id="KNYC",
                source="nws",
                forecast_start=measurement_start,
                forecast_end=measurement_start + timedelta(hours=1),
                generated_at=generated_at,
                temperature_f=Decimal(str(high + forecast_bias)),
                probability_precip_pct=Decimal("10"),
                relative_humidity_pct=Decimal("50"),
                wind_speed_mph=Decimal("5"),
                short_forecast="Clear",
            )
        )
        observations.append(
            WeatherObservation(
                station_id="KNYC",
                observed_at=measurement_start - timedelta(minutes=30),
                source="nws",
                temperature_f=Decimal(str(high - 5)),
                relative_humidity_pct=Decimal("50"),
                wind_speed_mph=Decimal("4"),
                cloud_cover="CLR",
            )
        )
    store.save_weather_forecasts(forecasts)
    store.save_weather_observations(observations)


def test_historical_climatology_prediction_uses_only_prior_climate() -> None:
    model = HistoricalClimatologyFairValueModel(FairValueModelConfig(min_history_samples=1))
    row = {
        "series_ticker": "KXHIGHNY",
        "event_ticker": "KXHIGHNY-25JAN10",
        "ticker": "KXHIGHNY-25JAN10-T50",
        "target_date": "2025-01-10",
        "noaa_station_id": "GHCND:USW00094728",
        "predicate": "greater_than",
        "lower_f": "50",
        "upper_f": None,
        "best_effective_semantics": "raw_text_inclusive",
        "training_label": 1,
    }
    climate = {
        "GHCND:USW00094728": [
            {"observation_date": date(2025, 1, 10), "tmax_f": 80.0},
        ]
    }

    prediction = model.predict_contract(row, climate)

    assert prediction["prediction_status"] == "insufficient_prior_climate_history"
    assert prediction["history_sample_count"] == 0
    assert prediction["raw_probability"] is None


def test_historical_climatology_probability_resolves_contract_predicate() -> None:
    model = HistoricalClimatologyFairValueModel(
        FairValueModelConfig(min_history_samples=1, seasonal_window_days=183, smoothing_alpha=1.0)
    )
    row = {
        "series_ticker": "KXHIGHNY",
        "event_ticker": "KXHIGHNY-25JAN10",
        "ticker": "KXHIGHNY-25JAN10-T55",
        "target_date": "2025-01-10",
        "noaa_station_id": "GHCND:USW00094728",
        "predicate": "less_than",
        "lower_f": None,
        "upper_f": "55",
        "best_effective_semantics": "raw_text_inclusive",
        "training_label": 1,
    }
    climate = {
        "GHCND:USW00094728": [
            {"observation_date": date(2025, 1, 1), "tmax_f": 40.0},
            {"observation_date": date(2025, 1, 2), "tmax_f": 50.0},
            {"observation_date": date(2025, 1, 3), "tmax_f": 60.0},
        ]
    }

    prediction = model.predict_contract(row, climate)

    assert prediction["prediction_status"] == "ok"
    assert prediction["history_sample_count"] == 3
    assert prediction["history_yes_count"] == 2
    assert prediction["raw_probability"] == 0.6


def test_offline_fair_value_report_keeps_out_of_sample_dates_after_train_dates(tmp_path) -> None:
    start = date(2025, 1, 1)
    highs = {start + timedelta(days=index): 48 + (index % 6) for index in range(12)}
    store = _save_store(tmp_path, highs)
    try:
        report = build_offline_fair_value_report(
            store,
            series_ticker="KXHIGHNY",
            config=FairValueModelConfig(
                min_history_samples=3,
                seasonal_window_days=60,
                oos_fraction=0.25,
                calibration_bins=5,
                walk_forward_folds=2,
                min_walk_forward_train_events=3,
            ),
            include_predictions=True,
        )

        split = report["holdout"]["split"]
        assert split["train_end_date"] < split["test_start_date"]
        assert report["dataset"]["trainable_contracts"] == 36
        assert report["holdout"]["test_metrics_calibrated"]["count"] > 0
        assert report["walk_forward"]["fold_count"] > 0
        assert "official_high_f" not in report["predictions"][0]
        assert "tmax_f" not in report["predictions"][0]
    finally:
        store.close()


def test_offline_fair_value_report_skips_when_only_target_day_climate_exists(tmp_path) -> None:
    store = _save_store(tmp_path, {date(2025, 1, 10): 50}, include_prior_history=False)
    try:
        report = build_offline_fair_value_report(
            store,
            series_ticker="KXHIGHNY",
            config=FairValueModelConfig(min_history_samples=1),
        )

        assert report["dataset"]["trainable_contracts"] == 3
        assert report["dataset"]["predicted_contracts"] == 0
        assert report["dataset"]["skipped_contracts"] == 3
        assert report["dataset"]["skipped_reasons"]["insufficient_prior_climate_history"] == 3
    finally:
        store.close()


def test_nws_feature_builder_ignores_forecasts_generated_after_as_of(tmp_path) -> None:
    target = date(2025, 1, 10)
    store = _save_store(tmp_path, {target: 50})
    try:
        _save_nws_snapshots(store, {target: 50}, generated_after_start=True)
        dataset = build_weather_training_dataset(store, series_ticker="KXHIGHNY", include_rows=True)
        feature = build_nws_features_for_event(store, dataset["contracts"][0])

        assert feature["feature_status"] == "missing_forecast_snapshot"
        assert feature.get("forecast_high_f") is None
        assert feature["current_temp_f"] == 45.0
    finally:
        store.close()


def test_nws_feature_coverage_report_includes_snapshot_inventory(tmp_path) -> None:
    start = date(2025, 1, 1)
    highs = {start + timedelta(days=index): 48 + (index % 3) for index in range(4)}
    store = _save_store(tmp_path, highs)
    try:
        _save_nws_snapshots(store, highs)

        report = build_nws_feature_coverage_report(store, series_ticker="KXHIGHNY")

        assert report["snapshot_inventory"]["forecast_snapshots"] == 4
        assert report["snapshot_inventory"]["forecast_periods"] == 4
        assert report["snapshot_inventory"]["observations"] == 4
        assert report["trusted_training_coverage"]["events_with_ok_features"] == 4
        assert report["trusted_training_coverage"]["contracts_with_ok_features"] == 12
    finally:
        store.close()


def test_nws_enhanced_report_refuses_without_historical_feature_coverage(tmp_path) -> None:
    start = date(2025, 1, 1)
    highs = {start + timedelta(days=index): 48 + (index % 4) for index in range(8)}
    store = _save_store(tmp_path, highs)
    try:
        report = build_nws_enhanced_fair_value_report(
            store,
            series_ticker="KXHIGHNY",
            config=FairValueModelConfig(min_history_samples=3, nws_min_feature_train_events=3),
        )

        assert report["comparison"]["status"] == "not_evaluated"
        assert report["comparison"]["reason"] == "insufficient_historical_nws_feature_coverage"
        assert report["nws_feature_coverage"]["events_with_ok_features"] == 0
    finally:
        store.close()


def test_nws_enhanced_report_can_beat_climatology_when_clean_forecasts_exist(tmp_path) -> None:
    start = date(2025, 1, 1)
    highs = {start + timedelta(days=index): 42 + ((index * 7) % 26) for index in range(40)}
    store = _save_store(tmp_path, highs)
    try:
        _save_nws_snapshots(store, highs)

        report = build_nws_enhanced_fair_value_report(
            store,
            series_ticker="KXHIGHNY",
            config=FairValueModelConfig(
                min_history_samples=3,
                seasonal_window_days=60,
                oos_fraction=0.25,
                calibration_bins=5,
                nws_min_feature_train_events=5,
                nws_error_std_floor_f=0.25,
            ),
            include_predictions=True,
        )

        assert report["comparison"]["status"] == "evaluated"
        assert report["nws_feature_coverage"]["events_with_ok_features"] == 40
        assert report["comparison"]["enhanced_beats_baseline"] is True
        assert report["comparison"]["brier_improvement"] > 0
        assert report["enhanced_predictions"][0]["nws_forecast_high_f"] is not None
        assert "official_high_f" not in report["enhanced_predictions"][0]
    finally:
        store.close()
