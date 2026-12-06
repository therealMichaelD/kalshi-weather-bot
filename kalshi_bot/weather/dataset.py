from __future__ import annotations

from collections import Counter
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from ..storage.sqlite import SQLiteStore
from ..utils import ensure_dir, stable_json_dumps, to_decimal
from .validation import build_ladder_settlement_report

TRUSTED = "trusted"
REVIEW = "review"
QUARANTINED = "quarantined"
DATASET_ROW_TYPES = {"events", "contracts", "both"}

HARD_QUARANTINE_CAUSES = {
    "kalshi_demo_historical_result_implausible_or_stale",
    "noaa_cdo_missing_or_lagging",
    "possible_noaa_cdo_vs_nws_daily_report_one_degree_delta",
    "possible_noaa_cdo_vs_nws_daily_report_small_delta",
    "effective_semantics_inference_gap",
}
HARD_QUARANTINE_ISSUES = {
    "missing_climate",
    "missing_result",
    "unknown_predicate",
    "effective_contract_mismatch",
    "contract_mismatch",
}


def build_weather_training_dataset(
    store: SQLiteStore,
    *,
    series_ticker: str,
    include_rows: bool = False,
) -> dict[str, Any]:
    """Build auditable weather outcome rows for modeling and backtests.

    The dataset keeps every finalized ladder, but only marks settlement-clean
    ladders as trainable. Problem rows remain available for inspection so the
    model never silently learns from suspect labels.
    """

    ladder_report = build_ladder_settlement_report(
        store,
        series_ticker=series_ticker,
        include_ladders=True,
        only_problems=False,
        max_examples=0,
    )
    ladders = ladder_report.get("ladders", [])
    metadata_by_ticker = {
        row["ticker"]: row
        for row in store.list_market_settlement_metadata(series_ticker=series_ticker)
    }
    market_by_ticker = {
        market["ticker"]: market
        for market in store.list_markets(series_ticker)
        if market.get("ticker")
    }
    mapping_by_station = _mapping_index(store)
    climate_by_station_date = _climate_index(store, ladders)

    event_rows: list[dict[str, Any]] = []
    contract_rows: list[dict[str, Any]] = []
    for ladder in ladders:
        trust_bucket, trust_reasons = classify_ladder_for_training(ladder)
        use_for_training = trust_bucket == TRUSTED
        climate = climate_by_station_date.get((ladder.get("noaa_station_id"), ladder.get("target_date")), {})
        mapping = mapping_by_station.get(ladder.get("noaa_station_id"), {})
        event_row = _event_row(
            series_ticker=series_ticker,
            ladder=ladder,
            climate=climate,
            mapping=mapping,
            trust_bucket=trust_bucket,
            trust_reasons=trust_reasons,
            use_for_training=use_for_training,
        )
        event_rows.append(event_row)

        for contract in ladder.get("contracts", []):
            ticker = contract.get("ticker")
            metadata = metadata_by_ticker.get(ticker, {})
            market = market_by_ticker.get(ticker) or metadata.get("raw_market") or {}
            contract_rows.append(
                _contract_row(
                    event_row=event_row,
                    contract=contract,
                    metadata=metadata,
                    market=market,
                    use_for_training=use_for_training,
                )
            )

    summary = _summary(
        series_ticker=series_ticker,
        ladder_report=ladder_report,
        event_rows=event_rows,
        contract_rows=contract_rows,
    )
    dataset: dict[str, Any] = {"summary": summary}
    if include_rows:
        dataset["events"] = event_rows
        dataset["contracts"] = contract_rows
    return dataset


def classify_ladder_for_training(ladder: dict[str, Any]) -> tuple[str, list[str]]:
    issues = list(ladder.get("issues") or [])
    notes = list(ladder.get("notes") or [])
    causes = list(ladder.get("suspected_causes") or [])

    if _is_trusted_ladder(ladder):
        reasons = ["clean_effective_settlement"]
        if "boundary_semantics_resolved" in notes:
            reasons.append("boundary_semantics_resolved")
        if ladder.get("best_effective_semantics"):
            reasons.append(f"semantics={ladder['best_effective_semantics']}")
        return TRUSTED, reasons

    reasons = [*issues, *causes, *notes] or ["not_clean_settlement"]
    if _has_hard_quarantine_signal(issues, causes):
        return QUARANTINED, _dedupe(reasons)
    return REVIEW, _dedupe(reasons)


def write_weather_training_dataset(
    dataset: dict[str, Any],
    output: Path,
    *,
    row_type: str = "contracts",
) -> int:
    if row_type not in DATASET_ROW_TYPES:
        raise ValueError(f"row_type must be one of: {', '.join(sorted(DATASET_ROW_TYPES))}")

    rows = _rows_for_output(dataset, row_type)
    ensure_dir(output.parent)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(stable_json_dumps(row))
            handle.write("\n")
    return len(rows)


def _rows_for_output(dataset: dict[str, Any], row_type: str) -> list[dict[str, Any]]:
    if row_type == "events":
        return list(dataset.get("events") or [])
    if row_type == "contracts":
        return list(dataset.get("contracts") or [])
    return [
        {"dataset_row_type": "event", **row}
        for row in dataset.get("events") or []
    ] + [
        {"dataset_row_type": "contract", **row}
        for row in dataset.get("contracts") or []
    ]


def _is_trusted_ladder(ladder: dict[str, Any]) -> bool:
    return (
        not ladder.get("issues")
        and ladder.get("official_high_f") is not None
        and bool(ladder.get("kalshi_exactly_one_winner"))
        and bool(ladder.get("expected_exactly_one_winner"))
        and bool(ladder.get("all_contracts_match_expected"))
    )


def _has_hard_quarantine_signal(issues: list[str], causes: list[str]) -> bool:
    if any(issue in HARD_QUARANTINE_ISSUES for issue in issues):
        return True
    if any(issue.startswith(("effective_expected_winner_count=", "kalshi_winner_count=")) for issue in issues):
        return True
    return any(cause in HARD_QUARANTINE_CAUSES for cause in causes)


def _event_row(
    *,
    series_ticker: str,
    ladder: dict[str, Any],
    climate: dict[str, Any],
    mapping: dict[str, Any],
    trust_bucket: str,
    trust_reasons: list[str],
    use_for_training: bool,
) -> dict[str, Any]:
    target_date = ladder.get("target_date")
    target = date.fromisoformat(target_date) if target_date else None
    return {
        "series_ticker": series_ticker,
        "event_ticker": ladder.get("event_ticker"),
        "target_date": target_date,
        "target_month": target.month if target else None,
        "target_day_of_year": target.timetuple().tm_yday if target else None,
        "city": mapping.get("city"),
        "station_name": ladder.get("station_name") or mapping.get("settlement_station_name"),
        "nws_station_id": mapping.get("nws_station_id"),
        "noaa_station_id": ladder.get("noaa_station_id"),
        "timezone": mapping.get("timezone") or climate.get("timezone"),
        "official_high_f": ladder.get("official_high_f"),
        "tmax_f": climate.get("tmax_f") or ladder.get("official_high_f"),
        "tmin_f": climate.get("tmin_f"),
        "prcp_in": climate.get("prcp_in"),
        "snow_in": climate.get("snow_in"),
        "trust_bucket": trust_bucket,
        "trust_reasons": trust_reasons,
        "use_for_training": use_for_training,
        "use_for_backtest_scoring": use_for_training,
        "contract_count": ladder.get("contract_count"),
        "kalshi_winner_count": ladder.get("kalshi_winner_count"),
        "expected_winner_count": ladder.get("expected_winner_count"),
        "raw_expected_winner_count": ladder.get("raw_expected_winner_count"),
        "mismatch_count": ladder.get("mismatch_count"),
        "best_effective_semantics": ladder.get("best_effective_semantics"),
        "kalshi_exactly_one_winner": ladder.get("kalshi_exactly_one_winner"),
        "expected_exactly_one_winner": ladder.get("expected_exactly_one_winner"),
        "all_contracts_match_expected": ladder.get("all_contracts_match_expected"),
        "kalshi_winner_tickers": [contract.get("ticker") for contract in ladder.get("kalshi_winners", [])],
        "expected_winner_tickers": [contract.get("ticker") for contract in ladder.get("expected_winners", [])],
        "issues": ladder.get("issues") or [],
        "notes": ladder.get("notes") or [],
        "suspected_causes": ladder.get("suspected_causes") or [],
        "noaa_distance_from_kalshi_winner_degrees": ladder.get("noaa_distance_from_kalshi_winner_degrees"),
    }


def _contract_row(
    *,
    event_row: dict[str, Any],
    contract: dict[str, Any],
    metadata: dict[str, Any],
    market: dict[str, Any],
    use_for_training: bool,
) -> dict[str, Any]:
    expected_result = contract.get("effective_expected_result") or contract.get("expected_result")
    kalshi_result = contract.get("kalshi_result")
    training_label = _binary_label(expected_result) if use_for_training else None
    return {
        "series_ticker": event_row["series_ticker"],
        "event_ticker": event_row["event_ticker"],
        "ticker": contract.get("ticker"),
        "target_date": event_row["target_date"],
        "target_month": event_row["target_month"],
        "target_day_of_year": event_row["target_day_of_year"],
        "city": event_row["city"],
        "station_name": event_row["station_name"],
        "nws_station_id": metadata.get("nws_station_id") or event_row["nws_station_id"],
        "noaa_station_id": metadata.get("noaa_station_id") or event_row["noaa_station_id"],
        "timezone": metadata.get("timezone") or event_row["timezone"],
        "measurement_start_utc": metadata.get("measurement_start_utc"),
        "measurement_end_utc": metadata.get("measurement_end_utc"),
        "last_trading_time_local": metadata.get("last_trading_time_local"),
        "close_time_utc": metadata.get("close_time_utc"),
        "expected_expiration_time": metadata.get("expected_expiration_time"),
        "latest_expiration_time": metadata.get("latest_expiration_time"),
        "settlement_source": metadata.get("settlement_source"),
        "rule_text": metadata.get("rule_text"),
        "official_high_f": event_row["official_high_f"],
        "tmax_f": event_row["tmax_f"],
        "tmin_f": event_row["tmin_f"],
        "prcp_in": event_row["prcp_in"],
        "snow_in": event_row["snow_in"],
        "predicate": contract.get("predicate"),
        "lower_f": contract.get("lower_f"),
        "upper_f": contract.get("upper_f"),
        "best_effective_semantics": event_row["best_effective_semantics"],
        "kalshi_result": kalshi_result,
        "raw_expected_result": contract.get("raw_expected_result"),
        "effective_expected_result": expected_result,
        "training_label": training_label,
        "validation_status": contract.get("validation_status"),
        "trust_bucket": event_row["trust_bucket"],
        "trust_reasons": event_row["trust_reasons"],
        "use_for_training": use_for_training and training_label is not None,
        "use_for_backtest_scoring": use_for_training and training_label is not None,
        "market_title": market.get("title") or contract.get("title"),
        "market_status": market.get("status"),
        "market_result": market.get("result") or kalshi_result,
        "close_time": market.get("close_time"),
        "last_price_dollars": _str_decimal(market.get("last_price_dollars")),
        "yes_bid_dollars": _str_decimal(market.get("yes_bid_dollars")),
        "yes_ask_dollars": _str_decimal(market.get("yes_ask_dollars")),
        "no_bid_dollars": _str_decimal(market.get("no_bid_dollars")),
        "no_ask_dollars": _str_decimal(market.get("no_ask_dollars")),
        "volume_fp": _str_decimal(market.get("volume_fp")),
        "open_interest_fp": _str_decimal(market.get("open_interest_fp")),
        "liquidity_dollars": _str_decimal(market.get("liquidity_dollars")),
        "tick_size": _str_decimal(market.get("tick_size")),
    }


def _summary(
    *,
    series_ticker: str,
    ladder_report: dict[str, Any],
    event_rows: list[dict[str, Any]],
    contract_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    event_buckets = Counter(row["trust_bucket"] for row in event_rows)
    contract_buckets = Counter(row["trust_bucket"] for row in contract_rows)
    trainable_contracts = sum(1 for row in contract_rows if row["use_for_training"])
    target_dates = [row["target_date"] for row in event_rows if row.get("target_date")]
    validation_summary = {
        key: value
        for key, value in ladder_report.items()
        if key not in {"examples", "ladders"}
    }
    return {
        "series_ticker": series_ticker,
        "events_total": len(event_rows),
        "contracts_total": len(contract_rows),
        "trusted_events": event_buckets.get(TRUSTED, 0),
        "review_events": event_buckets.get(REVIEW, 0),
        "quarantined_events": event_buckets.get(QUARANTINED, 0),
        "trusted_contracts": contract_buckets.get(TRUSTED, 0),
        "review_contracts": contract_buckets.get(REVIEW, 0),
        "quarantined_contracts": contract_buckets.get(QUARANTINED, 0),
        "trainable_contracts": trainable_contracts,
        "trainable_event_rate": _ratio(event_buckets.get(TRUSTED, 0), len(event_rows)),
        "trainable_contract_rate": _ratio(trainable_contracts, len(contract_rows)),
        "start_date": min(target_dates) if target_dates else None,
        "end_date": max(target_dates) if target_dates else None,
        "trust_policy": {
            "trusted": "No ladder issues, one Kalshi winner, one effective NOAA winner, and all contracts match.",
            "review": "Kept for manual inspection; not used for training/backtest scoring.",
            "quarantined": "Known missing, stale, ambiguous, or source-mismatched settlement label.",
        },
        "validation": validation_summary,
    }


def _mapping_index(store: SQLiteStore) -> dict[str | None, dict[str, Any]]:
    mappings = store.list_weather_station_mappings()
    return {
        mapping.get("noaa_station_id"): mapping
        for mapping in mappings
        if mapping.get("noaa_station_id")
    }


def _climate_index(store: SQLiteStore, ladders: list[dict[str, Any]]) -> dict[tuple[str | None, str | None], dict[str, Any]]:
    station_ids = sorted({ladder.get("noaa_station_id") for ladder in ladders if ladder.get("noaa_station_id")})
    index: dict[tuple[str | None, str | None], dict[str, Any]] = {}
    for station_id in station_ids:
        for record in store.load_climate_daily(station_id):
            index[(station_id, record.get("observation_date"))] = record
    return index


def _binary_label(result: str | None) -> int | None:
    if result == "yes":
        return 1
    if result == "no":
        return 0
    return None


def _str_decimal(value: Any) -> str | None:
    decimal_value = to_decimal(value)
    if decimal_value is None:
        return None
    return str(decimal_value)


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator, 6)


def _dedupe(values: list[str]) -> list[str]:
    seen = set()
    output = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output
