from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from ..storage.sqlite import SQLiteStore
from ..utils import ensure_dir, stable_json_dumps, to_decimal
from .dataset import build_weather_training_dataset
from .features import NWSFeatureConfig, build_nws_feature_index, summarize_nws_feature_coverage


@dataclass(frozen=True, slots=True)
class FairValueModelConfig:
    seasonal_window_days: int = 45
    min_history_samples: int = 30
    smoothing_alpha: float = 1.0
    oos_fraction: float = 0.25
    calibration_bins: int = 10
    min_calibration_bin_size: int = 20
    walk_forward_folds: int = 4
    min_walk_forward_train_events: int = 60
    nws_min_feature_train_events: int = 30
    nws_error_std_floor_f: float = 3.0


class HistoricalClimatologyFairValueModel:
    name = "historical_climatology_v0"

    def __init__(self, config: FairValueModelConfig | None = None) -> None:
        self.config = config or FairValueModelConfig()

    def predict_contract(
        self,
        row: dict[str, Any],
        climate_by_station: dict[str, list[dict[str, Any]]],
    ) -> dict[str, Any]:
        target_date = _parse_date(row.get("target_date"))
        station_id = row.get("noaa_station_id")
        if target_date is None or not station_id:
            return _skipped_prediction(row, "missing_target_or_station")

        prior_records = [
            record
            for record in climate_by_station.get(station_id, [])
            if record["observation_date"] < target_date
        ]
        seasonal_records = [
            record
            for record in prior_records
            if _day_of_year_distance(record["observation_date"].timetuple().tm_yday, target_date.timetuple().tm_yday)
            <= self.config.seasonal_window_days
        ]
        sample_source = "seasonal_window"
        samples = [record["tmax_f"] for record in seasonal_records if record.get("tmax_f") is not None]
        if len(samples) < self.config.min_history_samples:
            sample_source = "all_prior_fallback"
            samples = [record["tmax_f"] for record in prior_records if record.get("tmax_f") is not None]
        if len(samples) < self.config.min_history_samples:
            prediction = _skipped_prediction(row, "insufficient_prior_climate_history")
            prediction["history_sample_count"] = len(samples)
            prediction["history_sample_source"] = sample_source
            return prediction

        yes_count = sum(1 for value in samples if _predicate_resolves_yes(row, value))
        alpha = self.config.smoothing_alpha
        raw_probability = (yes_count + alpha) / (len(samples) + (2 * alpha))
        return {
            **_prediction_base(row),
            "prediction_status": "ok",
            "raw_probability": round(raw_probability, 6),
            "fair_yes_probability": round(raw_probability, 6),
            "history_sample_count": len(samples),
            "history_yes_count": yes_count,
            "history_sample_source": sample_source,
            "history_mean_tmax_f": _round_float(_mean(samples)),
            "history_std_tmax_f": _round_float(_stddev(samples)),
            "history_min_tmax_f": _round_float(min(samples)),
            "history_max_tmax_f": _round_float(max(samples)),
        }


class HistogramCalibrator:
    def __init__(self, *, bins: int, min_bin_size: int, alpha: float = 1.0) -> None:
        self.bins = bins
        self.min_bin_size = min_bin_size
        self.alpha = alpha
        self.global_rate = 0.5
        self.table: list[dict[str, Any]] = []

    def fit(self, predictions: list[dict[str, Any]]) -> "HistogramCalibrator":
        usable = _usable_predictions(predictions, "raw_probability")
        if not usable:
            self.global_rate = 0.5
            self.table = []
            return self
        positives = sum(int(row["training_label"]) for row in usable)
        self.global_rate = (positives + self.alpha) / (len(usable) + (2 * self.alpha))
        table = []
        for bin_index in range(self.bins):
            low = bin_index / self.bins
            high = (bin_index + 1) / self.bins
            bucket = [
                row
                for row in usable
                if _probability_bin(float(row["raw_probability"]), self.bins) == bin_index
            ]
            if bucket:
                count = len(bucket)
                bucket_positive = sum(int(row["training_label"]) for row in bucket)
                observed_rate = (bucket_positive + self.alpha) / (count + (2 * self.alpha))
                average_probability = sum(float(row["raw_probability"]) for row in bucket) / count
                shrink = count / (count + self.min_bin_size)
                calibrated = (shrink * observed_rate) + ((1 - shrink) * average_probability)
            else:
                count = 0
                bucket_positive = 0
                observed_rate = None
                average_probability = None
                calibrated = None
            table.append(
                {
                    "bin": bin_index,
                    "low": round(low, 4),
                    "high": round(high, 4),
                    "count": count,
                    "positives": bucket_positive,
                    "observed_rate": _round_float(observed_rate),
                    "average_raw_probability": _round_float(average_probability),
                    "calibrated_probability": _round_float(calibrated),
                }
            )
        self.table = table
        return self

    def predict(self, probability: float) -> float:
        if not self.table:
            return _clamp_probability(probability)
        entry = self.table[_probability_bin(probability, self.bins)]
        calibrated = entry.get("calibrated_probability")
        if calibrated is None:
            return _clamp_probability(probability)
        return _clamp_probability(float(calibrated))

    def apply(self, predictions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        output = []
        for prediction in predictions:
            prediction = dict(prediction)
            if prediction.get("prediction_status") == "ok" and prediction.get("raw_probability") is not None:
                probability = self.predict(float(prediction["raw_probability"]))
                prediction["fair_yes_probability"] = round(probability, 6)
                prediction["calibration_bin"] = _probability_bin(float(prediction["raw_probability"]), self.bins)
            output.append(prediction)
        return output


class NWSForecastFairValueModel:
    name = "nws_forecast_error_v0"

    def __init__(self, config: FairValueModelConfig | None = None) -> None:
        self.config = config or FairValueModelConfig()
        self.bias_f = 0.0
        self.error_std_f = self.config.nws_error_std_floor_f
        self.train_event_count = 0

    def fit(self, rows: list[dict[str, Any]], features_by_event: dict[str, dict[str, Any]]) -> "NWSForecastFairValueModel":
        errors = []
        seen_events = set()
        for row in rows:
            event_ticker = row.get("event_ticker")
            if not event_ticker or event_ticker in seen_events:
                continue
            seen_events.add(event_ticker)
            feature = features_by_event.get(event_ticker) or {}
            forecast_high = _float_or_none(feature.get("modeled_forecast_high_f"))
            actual_high = _float_or_none(row.get("official_high_f") or row.get("tmax_f"))
            if feature.get("feature_status") != "ok" or forecast_high is None or actual_high is None:
                continue
            errors.append(actual_high - forecast_high)

        self.train_event_count = len(errors)
        if errors:
            self.bias_f = _mean(errors)
            self.error_std_f = max(_stddev(errors), self.config.nws_error_std_floor_f)
        return self

    def predict_contract(self, row: dict[str, Any], feature: dict[str, Any] | None) -> dict[str, Any]:
        if self.train_event_count < self.config.nws_min_feature_train_events:
            prediction = _skipped_prediction(row, "insufficient_nws_feature_train_events")
            prediction["nws_feature_train_events"] = self.train_event_count
            return prediction
        if not feature or feature.get("feature_status") != "ok":
            return _skipped_prediction(row, str((feature or {}).get("feature_status") or "missing_nws_features"))
        forecast_high = _float_or_none(feature.get("modeled_forecast_high_f"))
        if forecast_high is None:
            return _skipped_prediction(row, "missing_modeled_forecast_high")

        mean_high = forecast_high + self.bias_f
        raw_probability = _normal_predicate_probability(row, mean_high, self.error_std_f)
        return {
            **_prediction_base(row),
            "prediction_status": "ok",
            "raw_probability": round(raw_probability, 6),
            "fair_yes_probability": round(raw_probability, 6),
            "nws_forecast_high_f": feature.get("forecast_high_f"),
            "nws_modeled_forecast_high_f": round(forecast_high, 6),
            "nws_current_temp_f": feature.get("current_temp_f"),
            "nws_forecast_age_minutes": feature.get("forecast_age_minutes"),
            "nws_observation_age_minutes": feature.get("observation_age_minutes"),
            "nws_error_bias_f": round(self.bias_f, 6),
            "nws_error_std_f": round(self.error_std_f, 6),
            "nws_feature_train_events": self.train_event_count,
        }


def build_offline_fair_value_report(
    store: SQLiteStore,
    *,
    series_ticker: str,
    config: FairValueModelConfig | None = None,
    include_predictions: bool = False,
) -> dict[str, Any]:
    model_config = config or FairValueModelConfig()
    dataset = build_weather_training_dataset(store, series_ticker=series_ticker, include_rows=True)
    trainable_rows = [
        row
        for row in dataset.get("contracts", [])
        if row.get("use_for_training") is True and row.get("training_label") in {0, 1}
    ]
    climate_by_station = _load_climate_history(store, trainable_rows)
    model = HistoricalClimatologyFairValueModel(model_config)
    predictions = [
        model.predict_contract(row, climate_by_station)
        for row in sorted(trainable_rows, key=lambda item: (item.get("target_date") or "", item.get("ticker") or ""))
    ]
    ok_predictions = [row for row in predictions if row.get("prediction_status") == "ok"]

    split = _time_split(ok_predictions, model_config.oos_fraction)
    train_predictions = split["train"]
    test_predictions = split["test"]
    calibrator = HistogramCalibrator(
        bins=model_config.calibration_bins,
        min_bin_size=model_config.min_calibration_bin_size,
        alpha=model_config.smoothing_alpha,
    ).fit(train_predictions)
    calibrated_train = calibrator.apply(train_predictions)
    calibrated_test = calibrator.apply(test_predictions)
    holdout_predictions = calibrated_train + calibrated_test
    walk_forward = _walk_forward_report(ok_predictions, model_config, include_predictions=include_predictions)

    report: dict[str, Any] = {
        "series_ticker": series_ticker,
        "model": {
            "name": model.name,
            "config": asdict(model_config),
            "leakage_controls": [
                "Only rows with use_for_training=true are used.",
                "Historical climate samples require observation_date < target_date.",
                "Realized target-day weather and settlement results are labels/audit fields, not predictors.",
                "Calibration is fit on earlier split rows and evaluated on later rows.",
            ],
        },
        "dataset": {
            "events_total": dataset["summary"]["events_total"],
            "contracts_total": dataset["summary"]["contracts_total"],
            "trusted_events": dataset["summary"]["trusted_events"],
            "quarantined_events": dataset["summary"]["quarantined_events"],
            "trainable_contracts": len(trainable_rows),
            "predicted_contracts": len(ok_predictions),
            "skipped_contracts": len(predictions) - len(ok_predictions),
            "skipped_reasons": dict(Counter(row.get("prediction_status") for row in predictions if row.get("prediction_status") != "ok")),
        },
        "holdout": {
            "split": split["summary"],
            "train_metrics_raw": _metrics(calibrated_train, probability_key="raw_probability"),
            "train_metrics_calibrated": _metrics(calibrated_train, probability_key="fair_yes_probability"),
            "test_metrics_raw": _metrics(calibrated_test, probability_key="raw_probability"),
            "test_metrics_calibrated": _metrics(calibrated_test, probability_key="fair_yes_probability"),
            "test_metrics_by_predicate": _metrics_by_group(calibrated_test, "predicate", "fair_yes_probability"),
            "calibration_table": calibrator.table,
            "test_reliability_bins": _reliability_bins(calibrated_test, probability_key="fair_yes_probability", bins=model_config.calibration_bins),
        },
        "walk_forward": walk_forward,
    }
    if include_predictions:
        report["predictions"] = holdout_predictions
        report["walk_forward_predictions"] = walk_forward.get("predictions", [])
        walk_forward.pop("predictions", None)
    return report


def build_nws_enhanced_fair_value_report(
    store: SQLiteStore,
    *,
    series_ticker: str,
    config: FairValueModelConfig | None = None,
    feature_config: NWSFeatureConfig | None = None,
    include_predictions: bool = False,
) -> dict[str, Any]:
    model_config = config or FairValueModelConfig()
    dataset = build_weather_training_dataset(store, series_ticker=series_ticker, include_rows=True)
    trainable_rows = [
        row
        for row in dataset.get("contracts", [])
        if row.get("use_for_training") is True and row.get("training_label") in {0, 1}
    ]
    features_by_event = build_nws_feature_index(store, trainable_rows, config=feature_config)
    feature_coverage = summarize_nws_feature_coverage(features_by_event)
    rows_with_features = [
        row
        for row in trainable_rows
        if (features_by_event.get(row.get("event_ticker")) or {}).get("feature_status") == "ok"
    ]
    feature_events = _unique_dates(rows_with_features)
    baseline_summary = build_offline_fair_value_report(
        store,
        series_ticker=series_ticker,
        config=model_config,
        include_predictions=False,
    )
    report: dict[str, Any] = {
        "series_ticker": series_ticker,
        "model": {
            "baseline_name": HistoricalClimatologyFairValueModel.name,
            "enhanced_name": NWSForecastFairValueModel.name,
            "config": asdict(model_config),
            "feature_config": asdict(feature_config or NWSFeatureConfig()),
            "leakage_controls": [
                "Only rows with use_for_training=true are considered.",
                "Offline NWS features require forecast generated_at <= measurement_start_utc by default.",
                "NWS forecast error distribution is fit only on earlier split rows.",
                "Enhanced metrics are compared against climatology on the same feature-covered contracts.",
            ],
        },
        "dataset": {
            "events_total": dataset["summary"]["events_total"],
            "contracts_total": dataset["summary"]["contracts_total"],
            "trusted_events": dataset["summary"]["trusted_events"],
            "trainable_contracts": len(trainable_rows),
        },
        "nws_feature_coverage": {
            **feature_coverage,
            "contracts_with_ok_features": len(rows_with_features),
            "contract_feature_rate": _ratio(len(rows_with_features), len(trainable_rows)),
        },
        "climatology_baseline_all_trainable": {
            "holdout_test_metrics_calibrated": baseline_summary["holdout"]["test_metrics_calibrated"],
            "walk_forward_aggregate_metrics_calibrated": baseline_summary["walk_forward"]["aggregate_metrics_calibrated"],
        },
    }

    if len(feature_events) < 2 or len(rows_with_features) == 0:
        report["comparison"] = {
            "status": "not_evaluated",
            "reason": "insufficient_historical_nws_feature_coverage",
            "required_next_step": "Keep syncing NWS observations/forecasts through live market days, then rerun this report after finalized settlements are available.",
        }
        return report

    climate_by_station = _load_climate_history(store, rows_with_features)
    baseline_model = HistoricalClimatologyFairValueModel(model_config)
    baseline_predictions = [
        baseline_model.predict_contract(row, climate_by_station)
        for row in sorted(rows_with_features, key=lambda item: (item.get("target_date") or "", item.get("ticker") or ""))
    ]
    baseline_predictions = [row for row in baseline_predictions if row.get("prediction_status") == "ok"]
    if not baseline_predictions:
        report["comparison"] = {
            "status": "not_evaluated",
            "reason": "baseline_missing_for_feature_covered_rows",
        }
        return report

    split = _time_split(baseline_predictions, model_config.oos_fraction)
    baseline_train = split["train"]
    baseline_test = split["test"]
    train_tickers = {row["ticker"] for row in baseline_train}
    test_tickers = {row["ticker"] for row in baseline_test}
    feature_train_rows = [row for row in rows_with_features if row.get("ticker") in train_tickers]
    feature_test_rows = [row for row in rows_with_features if row.get("ticker") in test_tickers]

    train_feature_events = {row.get("event_ticker") for row in feature_train_rows}
    if len(train_feature_events) < model_config.nws_min_feature_train_events:
        report["comparison"] = {
            "status": "not_evaluated",
            "reason": "insufficient_nws_feature_train_events",
            "train_feature_events": len(train_feature_events),
            "required_train_feature_events": model_config.nws_min_feature_train_events,
        }
        return report

    baseline_calibrator = HistogramCalibrator(
        bins=model_config.calibration_bins,
        min_bin_size=model_config.min_calibration_bin_size,
        alpha=model_config.smoothing_alpha,
    ).fit(baseline_train)
    baseline_calibrated_train = baseline_calibrator.apply(baseline_train)
    baseline_calibrated_test = baseline_calibrator.apply(baseline_test)

    enhanced_model = NWSForecastFairValueModel(model_config).fit(feature_train_rows, features_by_event)
    enhanced_train = [
        enhanced_model.predict_contract(row, features_by_event.get(row.get("event_ticker")))
        for row in feature_train_rows
    ]
    enhanced_test = [
        enhanced_model.predict_contract(row, features_by_event.get(row.get("event_ticker")))
        for row in feature_test_rows
    ]
    enhanced_train = [row for row in enhanced_train if row.get("prediction_status") == "ok"]
    enhanced_test = [row for row in enhanced_test if row.get("prediction_status") == "ok"]
    enhanced_calibrator = HistogramCalibrator(
        bins=model_config.calibration_bins,
        min_bin_size=model_config.min_calibration_bin_size,
        alpha=model_config.smoothing_alpha,
    ).fit(enhanced_train)
    enhanced_calibrated_train = enhanced_calibrator.apply(enhanced_train)
    enhanced_calibrated_test = enhanced_calibrator.apply(enhanced_test)

    baseline_metrics = _metrics(baseline_calibrated_test, probability_key="fair_yes_probability")
    enhanced_metrics = _metrics(enhanced_calibrated_test, probability_key="fair_yes_probability")
    report["comparison"] = {
        "status": "evaluated",
        "split": split["summary"],
        "same_feature_rows_only": True,
        "baseline_train_metrics_calibrated": _metrics(baseline_calibrated_train, probability_key="fair_yes_probability"),
        "baseline_test_metrics_calibrated": baseline_metrics,
        "enhanced_train_metrics_calibrated": _metrics(enhanced_calibrated_train, probability_key="fair_yes_probability"),
        "enhanced_test_metrics_calibrated": enhanced_metrics,
        "brier_improvement": _metric_delta(baseline_metrics, enhanced_metrics, "brier_score"),
        "log_loss_improvement": _metric_delta(baseline_metrics, enhanced_metrics, "log_loss"),
        "enhanced_beats_baseline": _metric_delta(baseline_metrics, enhanced_metrics, "brier_score") is not None
        and (_metric_delta(baseline_metrics, enhanced_metrics, "brier_score") or 0) > 0,
        "nws_error_bias_f": round(enhanced_model.bias_f, 6),
        "nws_error_std_f": round(enhanced_model.error_std_f, 6),
        "nws_feature_train_events": enhanced_model.train_event_count,
    }
    if include_predictions:
        report["baseline_predictions"] = baseline_calibrated_train + baseline_calibrated_test
        report["enhanced_predictions"] = enhanced_calibrated_train + enhanced_calibrated_test
    return report


def write_fair_value_report(report: dict[str, Any], output: Path) -> None:
    ensure_dir(output.parent)
    output.write_text(stable_json_dumps(report) + "\n", encoding="utf-8")


def write_fair_value_predictions(predictions: list[dict[str, Any]], output: Path) -> int:
    ensure_dir(output.parent)
    with output.open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(stable_json_dumps(prediction))
            handle.write("\n")
    return len(predictions)


def _load_climate_history(store: SQLiteStore, rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    station_ids = sorted({row.get("noaa_station_id") for row in rows if row.get("noaa_station_id")})
    history: dict[str, list[dict[str, Any]]] = {}
    for station_id in station_ids:
        records = []
        for record in store.load_climate_daily(station_id):
            observation_date = _parse_date(record.get("observation_date"))
            tmax = to_decimal(record.get("tmax_f"))
            if observation_date is None or tmax is None:
                continue
            records.append({"observation_date": observation_date, "tmax_f": float(tmax)})
        history[station_id] = sorted(records, key=lambda item: item["observation_date"])
    return history


def _walk_forward_report(
    predictions: list[dict[str, Any]],
    config: FairValueModelConfig,
    *,
    include_predictions: bool = False,
) -> dict[str, Any]:
    dates = _unique_dates(predictions)
    if len(dates) < 2:
        return {"fold_count": 0, "reason": "insufficient_dates"}

    min_train_events = min(max(1, config.min_walk_forward_train_events), max(1, len(dates) - 1))
    test_dates = dates[min_train_events:]
    if not test_dates:
        return {"fold_count": 0, "reason": "insufficient_walk_forward_test_dates"}

    fold_size = max(1, math.ceil(len(test_dates) / max(1, config.walk_forward_folds)))
    folds = []
    all_test_predictions = []
    for fold_index, fold_dates in enumerate(_chunks(test_dates, fold_size), start=1):
        train_dates = {value for value in dates if value < fold_dates[0]}
        test_date_set = set(fold_dates)
        train_rows = [row for row in predictions if _parse_date(row.get("target_date")) in train_dates]
        test_rows = [row for row in predictions if _parse_date(row.get("target_date")) in test_date_set]
        if not train_rows or not test_rows:
            continue
        calibrator = HistogramCalibrator(
            bins=config.calibration_bins,
            min_bin_size=config.min_calibration_bin_size,
            alpha=config.smoothing_alpha,
        ).fit(train_rows)
        calibrated_test = calibrator.apply(test_rows)
        all_test_predictions.extend(calibrated_test)
        folds.append(
            {
                "fold": fold_index,
                "train_start_date": min(row["target_date"] for row in train_rows),
                "train_end_date": max(row["target_date"] for row in train_rows),
                "test_start_date": min(row["target_date"] for row in calibrated_test),
                "test_end_date": max(row["target_date"] for row in calibrated_test),
                "train_contracts": len(train_rows),
                "test_contracts": len(calibrated_test),
                "test_metrics_raw": _metrics(calibrated_test, probability_key="raw_probability"),
                "test_metrics_calibrated": _metrics(calibrated_test, probability_key="fair_yes_probability"),
            }
        )

    report: dict[str, Any] = {
        "fold_count": len(folds),
        "folds": folds,
        "aggregate_metrics_raw": _metrics(all_test_predictions, probability_key="raw_probability"),
        "aggregate_metrics_calibrated": _metrics(all_test_predictions, probability_key="fair_yes_probability"),
    }
    if include_predictions:
        report["predictions"] = all_test_predictions
    return report


def _time_split(predictions: list[dict[str, Any]], oos_fraction: float) -> dict[str, Any]:
    dates = _unique_dates(predictions)
    if len(dates) < 2:
        return {
            "train": predictions,
            "test": [],
            "summary": {"reason": "insufficient_dates", "train_contracts": len(predictions), "test_contracts": 0},
        }
    split_index = int(len(dates) * (1 - oos_fraction))
    split_index = min(max(split_index, 1), len(dates) - 1)
    train_dates = set(dates[:split_index])
    test_dates = set(dates[split_index:])
    train_rows = [row for row in predictions if _parse_date(row.get("target_date")) in train_dates]
    test_rows = [row for row in predictions if _parse_date(row.get("target_date")) in test_dates]
    return {
        "train": train_rows,
        "test": test_rows,
        "summary": {
            "oos_fraction": oos_fraction,
            "train_start_date": dates[0].isoformat(),
            "train_end_date": dates[split_index - 1].isoformat(),
            "test_start_date": dates[split_index].isoformat(),
            "test_end_date": dates[-1].isoformat(),
            "train_events": split_index,
            "test_events": len(dates) - split_index,
            "train_contracts": len(train_rows),
            "test_contracts": len(test_rows),
        },
    }


def _metrics(predictions: list[dict[str, Any]], *, probability_key: str) -> dict[str, Any]:
    usable = _usable_predictions(predictions, probability_key)
    if not usable:
        return {"count": 0}
    errors = []
    absolute_errors = []
    log_losses = []
    correct = 0
    positives = 0
    probability_sum = 0.0
    for row in usable:
        probability = _clamp_probability(float(row[probability_key]))
        label = int(row["training_label"])
        probability_sum += probability
        positives += label
        errors.append((probability - label) ** 2)
        absolute_errors.append(abs(probability - label))
        log_losses.append(-(label * math.log(probability) + (1 - label) * math.log(1 - probability)))
        correct += int((probability >= 0.5) == bool(label))
    return {
        "count": len(usable),
        "positive_rate": _round_float(positives / len(usable)),
        "average_probability": _round_float(probability_sum / len(usable)),
        "brier_score": _round_float(sum(errors) / len(errors)),
        "mae": _round_float(sum(absolute_errors) / len(absolute_errors)),
        "log_loss": _round_float(sum(log_losses) / len(log_losses)),
        "accuracy_at_50pct": _round_float(correct / len(usable)),
    }


def _metrics_by_group(predictions: list[dict[str, Any]], group_key: str, probability_key: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for prediction in predictions:
        grouped.setdefault(str(prediction.get(group_key)), []).append(prediction)
    return {
        key: _metrics(rows, probability_key=probability_key)
        for key, rows in sorted(grouped.items())
    }


def _reliability_bins(predictions: list[dict[str, Any]], *, probability_key: str, bins: int) -> list[dict[str, Any]]:
    usable = _usable_predictions(predictions, probability_key)
    output = []
    for bin_index in range(bins):
        bucket = [
            row
            for row in usable
            if _probability_bin(float(row[probability_key]), bins) == bin_index
        ]
        if bucket:
            output.append(
                {
                    "bin": bin_index,
                    "low": round(bin_index / bins, 4),
                    "high": round((bin_index + 1) / bins, 4),
                    "count": len(bucket),
                    "average_probability": _round_float(sum(float(row[probability_key]) for row in bucket) / len(bucket)),
                    "observed_rate": _round_float(sum(int(row["training_label"]) for row in bucket) / len(bucket)),
                }
            )
        else:
            output.append(
                {
                    "bin": bin_index,
                    "low": round(bin_index / bins, 4),
                    "high": round((bin_index + 1) / bins, 4),
                    "count": 0,
                    "average_probability": None,
                    "observed_rate": None,
                }
            )
    return output


def _prediction_base(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "series_ticker": row.get("series_ticker"),
        "event_ticker": row.get("event_ticker"),
        "ticker": row.get("ticker"),
        "target_date": row.get("target_date"),
        "noaa_station_id": row.get("noaa_station_id"),
        "predicate": row.get("predicate"),
        "lower_f": row.get("lower_f"),
        "upper_f": row.get("upper_f"),
        "best_effective_semantics": row.get("best_effective_semantics"),
        "training_label": row.get("training_label"),
    }


def _skipped_prediction(row: dict[str, Any], reason: str) -> dict[str, Any]:
    return {
        **_prediction_base(row),
        "prediction_status": reason,
        "raw_probability": None,
        "fair_yes_probability": None,
    }


def _predicate_resolves_yes(row: dict[str, Any], value: float) -> bool:
    predicate = row.get("predicate")
    lower = _float_or_none(row.get("lower_f"))
    upper = _float_or_none(row.get("upper_f"))
    semantics = row.get("best_effective_semantics") or "raw_text_inclusive"
    if predicate == "less_than":
        return upper is not None and value < upper
    if predicate == "greater_than":
        return lower is not None and value > lower
    if predicate == "between_inclusive":
        if lower is None or upper is None:
            return False
        if semantics == "buckets_left_closed_right_open":
            return lower <= value < upper
        if semantics == "buckets_left_open_right_closed":
            return lower < value <= upper
        return lower <= value <= upper
    return False


def _normal_predicate_probability(row: dict[str, Any], mean_high: float, std_high: float) -> float:
    predicate = row.get("predicate")
    lower = _float_or_none(row.get("lower_f"))
    upper = _float_or_none(row.get("upper_f"))
    std_high = max(std_high, 1e-6)
    semantics = row.get("best_effective_semantics") or "raw_text_inclusive"
    if predicate == "less_than" and upper is not None:
        return _clamp_probability(_normal_cdf((upper - 0.5 - mean_high) / std_high))
    if predicate == "greater_than" and lower is not None:
        return _clamp_probability(1 - _normal_cdf((lower + 0.5 - mean_high) / std_high))
    if predicate == "between_inclusive" and lower is not None and upper is not None:
        if semantics == "buckets_left_closed_right_open":
            low = lower - 0.5
            high = upper - 0.5
        elif semantics == "buckets_left_open_right_closed":
            low = lower + 0.5
            high = upper + 0.5
        else:
            low = lower - 0.5
            high = upper + 0.5
        return _clamp_probability(
            _normal_cdf((high - mean_high) / std_high) - _normal_cdf((low - mean_high) / std_high)
        )
    return 0.5


def _normal_cdf(value: float) -> float:
    return 0.5 * (1 + math.erf(value / math.sqrt(2)))


def _usable_predictions(predictions: list[dict[str, Any]], probability_key: str) -> list[dict[str, Any]]:
    return [
        row
        for row in predictions
        if row.get("prediction_status") == "ok"
        and row.get(probability_key) is not None
        and row.get("training_label") in {0, 1}
    ]


def _unique_dates(predictions: list[dict[str, Any]]) -> list[date]:
    return sorted(
        {
            parsed
            for parsed in (_parse_date(row.get("target_date")) for row in predictions)
            if parsed is not None
        }
    )


def _chunks(items: list[date], size: int) -> list[list[date]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def _parse_date(value: Any) -> date | None:
    if isinstance(value, date):
        return value
    if not value:
        return None
    return date.fromisoformat(str(value))


def _float_or_none(value: Any) -> float | None:
    decimal_value = to_decimal(value)
    return None if decimal_value is None else float(decimal_value)


def _day_of_year_distance(left: int, right: int) -> int:
    distance = abs(left - right)
    return min(distance, 366 - distance)


def _probability_bin(probability: float, bins: int) -> int:
    probability = _clamp_probability(probability)
    return min(bins - 1, max(0, int(probability * bins)))


def _clamp_probability(value: float) -> float:
    return min(max(value, 1e-6), 1 - 1e-6)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _stddev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def _round_float(value: float | Decimal | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 6)


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator, 6)


def _metric_delta(baseline: dict[str, Any], enhanced: dict[str, Any], key: str) -> float | None:
    left = baseline.get(key)
    right = enhanced.get(key)
    if left is None or right is None:
        return None
    return round(float(left) - float(right), 6)
