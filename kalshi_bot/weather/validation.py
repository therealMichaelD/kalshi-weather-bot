from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal
from typing import Any

from ..storage.sqlite import SQLiteStore
from ..utils import to_decimal
from .models import SettlementPredicate, SettlementPredicateType

FINAL_MARKET_STATUSES = {"finalized", "settled"}
KALSHI_RESULTS = {"yes", "no"}
SEMANTICS_PRIORITY = {
    "raw_text_inclusive": 0,
    "buckets_left_closed_right_open": 1,
    "buckets_left_open_right_closed": 2,
}
SEMANTICS = tuple(SEMANTICS_PRIORITY)


def build_settlement_validation_report(
    store: SQLiteStore,
    *,
    series_ticker: str,
    include_rows: bool = False,
    max_examples: int = 20,
) -> dict[str, Any]:
    metadata_rows = store.list_market_settlement_metadata(series_ticker=series_ticker)
    climate_by_station_date = _load_climate_index(store, metadata_rows)

    rows = []
    counts = {
        "metadata_rows": len(metadata_rows),
        "finalized_markets": 0,
        "validated": 0,
        "matches": 0,
        "mismatches": 0,
        "missing_climate": 0,
        "missing_result": 0,
        "unknown_predicate": 0,
    }

    for metadata in metadata_rows:
        market = metadata.get("raw_market") or {}
        market_status = market.get("status")
        kalshi_result = _normalize_result(market.get("result"))
        if market_status not in FINAL_MARKET_STATUSES:
            continue
        counts["finalized_markets"] += 1
        if kalshi_result is None:
            counts["missing_result"] += 1
            rows.append(_row(metadata, market, status="missing_result", kalshi_result=None))
            continue

        predicate = _predicate_from_payload(metadata.get("predicate") or {})
        if predicate.type == SettlementPredicateType.UNKNOWN:
            counts["unknown_predicate"] += 1
            rows.append(_row(metadata, market, status="unknown_predicate", kalshi_result=kalshi_result))
            continue

        climate = climate_by_station_date.get((metadata.get("noaa_station_id"), metadata.get("target_date")))
        official_high = to_decimal((climate or {}).get("tmax_f"))
        if official_high is None:
            counts["missing_climate"] += 1
            rows.append(_row(metadata, market, status="missing_climate", kalshi_result=kalshi_result))
            continue

        expected_result = "yes" if predicate.resolves_yes(official_high) else "no"
        matches = expected_result == kalshi_result
        counts["validated"] += 1
        counts["matches" if matches else "mismatches"] += 1
        if not matches or include_rows:
            rows.append(
                _row(
                    metadata,
                    market,
                    status="match" if matches else "mismatch",
                    kalshi_result=kalshi_result,
                    expected_result=expected_result,
                    official_high_f=official_high,
                )
            )

    report = {
        "series_ticker": series_ticker,
        **counts,
        "match_rate": _ratio(counts["matches"], counts["validated"]),
        "mismatch_rate": _ratio(counts["mismatches"], counts["validated"]),
        "examples": rows[:max_examples],
    }
    if include_rows:
        report["rows"] = rows
    return report


def build_ladder_settlement_report(
    store: SQLiteStore,
    *,
    series_ticker: str,
    include_ladders: bool = False,
    only_problems: bool = True,
    max_examples: int = 20,
) -> dict[str, Any]:
    metadata_rows = [
        row
        for row in store.list_market_settlement_metadata(series_ticker=series_ticker)
        if (row.get("raw_market") or {}).get("status") in FINAL_MARKET_STATUSES
    ]
    climate_by_station_date = _load_climate_index(store, metadata_rows)
    grouped: dict[tuple[str | None, str | None, str | None], list[dict[str, Any]]] = defaultdict(list)
    for metadata in metadata_rows:
        grouped[(metadata.get("event_ticker"), metadata.get("target_date"), metadata.get("noaa_station_id"))].append(metadata)

    ladders = [
        _build_ladder_row(group_rows, climate_by_station_date)
        for group_rows in grouped.values()
    ]
    ladders.sort(key=lambda item: (item.get("target_date") or "", item.get("event_ticker") or ""))

    problem_ladders = [ladder for ladder in ladders if ladder["issues"]]
    example_source = problem_ladders if only_problems else ladders
    report = {
        "series_ticker": series_ticker,
        "finalized_ladders": len(ladders),
        "clean_ladders": len(ladders) - len(problem_ladders),
        "problem_ladders": len(problem_ladders),
        "missing_climate_ladders": sum("missing_climate" in ladder["issues"] for ladder in ladders),
        "unknown_predicate_ladders": sum("unknown_predicate" in ladder["issues"] for ladder in ladders),
        "missing_result_ladders": sum("missing_result" in ladder["issues"] for ladder in ladders),
        "raw_expected_not_exactly_one_winner_ladders": sum(
            ladder["raw_expected_winner_count"] != 1
            for ladder in ladders
            if ladder["official_high_f"] is not None and ladder["unknown_predicate_count"] == 0
        ),
        "effective_expected_not_exactly_one_winner_ladders": sum(
            any(issue.startswith("effective_expected_winner_count=") for issue in ladder["issues"])
            for ladder in ladders
        ),
        "expected_not_exactly_one_winner_ladders": sum(
            any(issue.startswith("effective_expected_winner_count=") for issue in ladder["issues"])
            for ladder in ladders
        ),
        "kalshi_not_exactly_one_winner_ladders": sum(
            any(issue.startswith("kalshi_winner_count=") for issue in ladder["issues"])
            for ladder in ladders
        ),
        "raw_mismatched_ladders": sum(ladder["raw_mismatch_count"] > 0 for ladder in ladders),
        "effective_mismatched_ladders": sum("effective_contract_mismatch" in ladder["issues"] for ladder in ladders),
        "mismatched_ladders": sum("effective_contract_mismatch" in ladder["issues"] for ladder in ladders),
        "raw_contract_mismatches": sum(ladder["raw_mismatch_count"] for ladder in ladders),
        "effective_contract_mismatches": sum(ladder["effective_mismatch_count"] for ladder in ladders),
        "contract_mismatches": sum(ladder["effective_mismatch_count"] for ladder in ladders),
        "boundary_semantics_shift_ladders": sum("boundary_semantics_shift" in ladder["notes"] for ladder in ladders),
        "boundary_semantics_resolved_ladders": sum("boundary_semantics_resolved" in ladder["notes"] for ladder in ladders),
        "suspected_cause_counts": dict(
            Counter(cause for ladder in problem_ladders for cause in ladder["suspected_causes"])
        ),
        "examples": [_compact_ladder(ladder) for ladder in example_source[:max_examples]],
    }
    if include_ladders:
        report["ladders"] = ladders
    return report


def _build_ladder_row(
    group_rows: list[dict[str, Any]],
    climate_by_station_date: dict[tuple[str | None, str | None], dict[str, Any]],
) -> dict[str, Any]:
    first = group_rows[0]
    event_ticker = first.get("event_ticker")
    target_date = first.get("target_date")
    station_id = first.get("noaa_station_id")
    climate = climate_by_station_date.get((station_id, target_date))
    official_high = to_decimal((climate or {}).get("tmax_f"))

    contracts = []
    unknown_predicate_count = 0
    missing_result_count = 0
    raw_mismatch_count = 0
    kalshi_winners = []
    raw_expected_winners = []

    for metadata in sorted(group_rows, key=_contract_sort_key):
        market = metadata.get("raw_market") or {}
        predicate = _predicate_from_payload(metadata.get("predicate") or {})
        kalshi_result = _normalize_result(market.get("result"))
        raw_expected_result = None
        validation_status = "not_validated"

        if kalshi_result is None:
            missing_result_count += 1
            validation_status = "missing_result"
        if predicate.type == SettlementPredicateType.UNKNOWN:
            unknown_predicate_count += 1
            validation_status = "unknown_predicate"
        if official_high is None:
            validation_status = "missing_climate"
        elif kalshi_result is not None and predicate.type != SettlementPredicateType.UNKNOWN:
            raw_expected_result = _expected_result_for_semantics(predicate, official_high, "raw_text_inclusive")
            validation_status = "match" if raw_expected_result == kalshi_result else "mismatch"
            if validation_status == "mismatch":
                raw_mismatch_count += 1

        contract = _contract_summary(
            metadata,
            market,
            predicate=predicate,
            kalshi_result=kalshi_result,
            raw_expected_result=raw_expected_result,
            effective_expected_result=None,
            validation_status=validation_status,
        )
        contracts.append(contract)
        if kalshi_result == "yes":
            kalshi_winners.append(contract)
        if raw_expected_result == "yes":
            raw_expected_winners.append(contract)

    semantics_candidates = _evaluate_semantics_candidates(contracts, official_high)
    best_candidate = _best_semantics_candidate(semantics_candidates, kalshi_winner_count=len(kalshi_winners))
    effective_expected_winners = []
    effective_mismatches = []
    if best_candidate is not None:
        expected_by_ticker = best_candidate["expected_by_ticker"]
        status_by_ticker = best_candidate["status_by_ticker"]
        for contract in contracts:
            ticker = contract["ticker"]
            contract["effective_expected_result"] = expected_by_ticker.get(ticker)
            contract["expected_result"] = expected_by_ticker.get(ticker)
            contract["effective_validation_status"] = status_by_ticker.get(ticker, contract["validation_status"])
            contract["validation_status"] = contract["effective_validation_status"]
        effective_expected_winners = [contract for contract in contracts if contract["effective_expected_result"] == "yes"]
        effective_mismatches = [contract for contract in contracts if contract["validation_status"] == "mismatch"]

    issues = []
    notes = []
    if official_high is None:
        issues.append("missing_climate")
    if unknown_predicate_count:
        issues.append("unknown_predicate")
    if missing_result_count:
        issues.append("missing_result")
    if best_candidate is not None and best_candidate["semantics"] != "raw_text_inclusive":
        notes.append("boundary_semantics_shift")
        if (
            best_candidate["expected_winner_count"] == 1
            and best_candidate["mismatch_count"] < raw_mismatch_count
        ):
            notes.append("boundary_semantics_resolved")
    if best_candidate is not None and best_candidate["expected_winner_count"] != 1:
        issues.append(f"effective_expected_winner_count={best_candidate['expected_winner_count']}")
    if missing_result_count == 0 and len(kalshi_winners) != 1:
        issues.append(f"kalshi_winner_count={len(kalshi_winners)}")
    if best_candidate is not None and best_candidate["mismatch_count"]:
        issues.append("effective_contract_mismatch")
        issues.append("contract_mismatch")
    implied_ranges = [_implied_integer_high_range(contract) for contract in kalshi_winners]
    noaa_distance = _distance_from_ranges(official_high, implied_ranges)
    suspected_causes = _suspected_causes(
        issues=issues,
        notes=notes,
        official_high=official_high,
        noaa_distance=noaa_distance,
        kalshi_winner_count=len(kalshi_winners),
        raw_expected_winner_count=len(raw_expected_winners) if official_high is not None else None,
        effective_expected_winner_count=best_candidate["expected_winner_count"] if best_candidate is not None else None,
    )

    return {
        "event_ticker": event_ticker,
        "target_date": target_date,
        "station_name": first.get("station_name"),
        "noaa_station_id": station_id,
        "official_high_f": str(official_high) if official_high is not None else None,
        "contract_count": len(contracts),
        "kalshi_winner_count": len(kalshi_winners),
        "raw_expected_winner_count": len(raw_expected_winners) if official_high is not None else None,
        "effective_expected_winner_count": best_candidate["expected_winner_count"] if best_candidate is not None else None,
        "expected_winner_count": best_candidate["expected_winner_count"] if best_candidate is not None else None,
        "raw_mismatch_count": raw_mismatch_count,
        "effective_mismatch_count": best_candidate["mismatch_count"] if best_candidate is not None else 0,
        "mismatch_count": best_candidate["mismatch_count"] if best_candidate is not None else 0,
        "missing_result_count": missing_result_count,
        "unknown_predicate_count": unknown_predicate_count,
        "best_effective_semantics": best_candidate["semantics"] if best_candidate is not None else None,
        "kalshi_exactly_one_winner": missing_result_count == 0 and len(kalshi_winners) == 1,
        "raw_expected_exactly_one_winner": official_high is not None and unknown_predicate_count == 0 and len(raw_expected_winners) == 1,
        "effective_expected_exactly_one_winner": best_candidate["expected_winner_count"] == 1 if best_candidate is not None else False,
        "expected_exactly_one_winner": best_candidate["expected_winner_count"] == 1 if best_candidate is not None else False,
        "all_contracts_match_expected": (
            official_high is not None
            and unknown_predicate_count == 0
            and missing_result_count == 0
            and best_candidate is not None
            and best_candidate["mismatch_count"] == 0
        ),
        "issues": issues,
        "notes": notes,
        "suspected_causes": suspected_causes,
        "kalshi_winner_implied_high_ranges": [
            _format_range(value) for value in implied_ranges
        ],
        "noaa_distance_from_kalshi_winner_degrees": str(noaa_distance) if noaa_distance is not None else None,
        "semantics_candidates": _compact_semantics_candidates(semantics_candidates),
        "kalshi_winners": kalshi_winners,
        "raw_expected_winners": raw_expected_winners,
        "effective_expected_winners": effective_expected_winners,
        "expected_winners": effective_expected_winners,
        "raw_mismatches": [contract for contract in contracts if contract.get("raw_validation_status") == "mismatch"],
        "effective_mismatches": effective_mismatches,
        "mismatches": effective_mismatches,
        "contracts": contracts,
    }


def _load_climate_index(store: SQLiteStore, metadata_rows: list[dict[str, Any]]) -> dict[tuple[str | None, str | None], dict[str, Any]]:
    station_ids = sorted({row.get("noaa_station_id") for row in metadata_rows if row.get("noaa_station_id")})
    index: dict[tuple[str | None, str | None], dict[str, Any]] = {}
    for station_id in station_ids:
        for climate in store.load_climate_daily(station_id):
            index[(station_id, climate.get("observation_date"))] = climate
    return index


def _predicate_from_payload(payload: dict[str, Any]) -> SettlementPredicate:
    try:
        predicate_type = SettlementPredicateType(payload.get("type"))
    except ValueError:
        predicate_type = SettlementPredicateType.UNKNOWN
    return SettlementPredicate(
        type=predicate_type,
        lower_f=to_decimal(payload.get("lower_f")),
        upper_f=to_decimal(payload.get("upper_f")),
    )


def _normalize_result(value: Any) -> str | None:
    normalized = str(value).lower() if value is not None else ""
    return normalized if normalized in KALSHI_RESULTS else None


def _row(
    metadata: dict[str, Any],
    market: dict[str, Any],
    *,
    status: str,
    kalshi_result: str | None,
    expected_result: str | None = None,
    official_high_f: Decimal | None = None,
) -> dict[str, Any]:
    predicate = metadata.get("predicate") or {}
    return {
        "ticker": metadata.get("ticker"),
        "event_ticker": metadata.get("event_ticker"),
        "target_date": metadata.get("target_date"),
        "station_name": metadata.get("station_name"),
        "noaa_station_id": metadata.get("noaa_station_id"),
        "market_status": market.get("status"),
        "validation_status": status,
        "official_high_f": str(official_high_f) if official_high_f is not None else None,
        "expected_result": expected_result,
        "kalshi_result": kalshi_result,
        "predicate": predicate.get("type"),
        "lower_f": predicate.get("lower_f"),
        "upper_f": predicate.get("upper_f"),
        "rule_text": metadata.get("rule_text"),
    }


def _contract_summary(
    metadata: dict[str, Any],
    market: dict[str, Any],
    *,
    predicate: SettlementPredicate,
    kalshi_result: str | None,
    raw_expected_result: str | None,
    effective_expected_result: str | None,
    validation_status: str,
) -> dict[str, Any]:
    return {
        "ticker": metadata.get("ticker"),
        "title": market.get("title"),
        "predicate": predicate.type.value,
        "lower_f": str(predicate.lower_f) if predicate.lower_f is not None else None,
        "upper_f": str(predicate.upper_f) if predicate.upper_f is not None else None,
        "kalshi_result": kalshi_result,
        "raw_expected_result": raw_expected_result,
        "effective_expected_result": effective_expected_result,
        "expected_result": effective_expected_result,
        "raw_validation_status": validation_status,
        "effective_validation_status": None,
        "validation_status": validation_status,
    }


def _evaluate_semantics_candidates(
    contracts: list[dict[str, Any]],
    official_high: Decimal | None,
) -> list[dict[str, Any]]:
    if official_high is None:
        return []
    candidates = []
    for semantics in SEMANTICS:
        expected_by_ticker = {}
        status_by_ticker = {}
        expected_winner_tickers = []
        mismatch_tickers = []
        for contract in contracts:
            predicate = SettlementPredicate(
                type=SettlementPredicateType(contract["predicate"]),
                lower_f=to_decimal(contract.get("lower_f")),
                upper_f=to_decimal(contract.get("upper_f")),
            )
            expected_result = _expected_result_for_semantics(predicate, official_high, semantics)
            expected_by_ticker[contract["ticker"]] = expected_result
            if expected_result == "yes":
                expected_winner_tickers.append(contract["ticker"])
            kalshi_result = contract.get("kalshi_result")
            if kalshi_result in KALSHI_RESULTS and expected_result is not None:
                status = "match" if expected_result == kalshi_result else "mismatch"
                status_by_ticker[contract["ticker"]] = status
                if status == "mismatch":
                    mismatch_tickers.append(contract["ticker"])
        candidates.append(
            {
                "semantics": semantics,
                "expected_winner_count": len(expected_winner_tickers),
                "expected_winner_tickers": expected_winner_tickers,
                "mismatch_count": len(mismatch_tickers),
                "mismatch_tickers": mismatch_tickers,
                "expected_by_ticker": expected_by_ticker,
                "status_by_ticker": status_by_ticker,
            }
        )
    return candidates


def _best_semantics_candidate(candidates: list[dict[str, Any]], *, kalshi_winner_count: int) -> dict[str, Any] | None:
    if not candidates:
        return None
    if kalshi_winner_count == 1:
        return min(
            candidates,
            key=lambda candidate: (
                candidate["mismatch_count"],
                candidate["expected_winner_count"] != 1,
                abs(candidate["expected_winner_count"] - 1),
                SEMANTICS_PRIORITY[candidate["semantics"]],
            ),
        )
    return min(
        candidates,
        key=lambda candidate: (
            candidate["expected_winner_count"] != 1,
            candidate["mismatch_count"],
            abs(candidate["expected_winner_count"] - 1),
            SEMANTICS_PRIORITY[candidate["semantics"]],
        ),
    )


def _expected_result_for_semantics(
    predicate: SettlementPredicate,
    official_high: Decimal,
    semantics: str,
) -> str | None:
    if predicate.type == SettlementPredicateType.UNKNOWN:
        return None
    if predicate.type == SettlementPredicateType.LESS_THAN:
        return "yes" if predicate.upper_f is not None and official_high < predicate.upper_f else "no"
    if predicate.type == SettlementPredicateType.GREATER_THAN:
        return "yes" if predicate.lower_f is not None and official_high > predicate.lower_f else "no"
    if predicate.type == SettlementPredicateType.BETWEEN_INCLUSIVE:
        if predicate.lower_f is None or predicate.upper_f is None:
            return None
        if semantics == "buckets_left_closed_right_open":
            return "yes" if predicate.lower_f <= official_high < predicate.upper_f else "no"
        if semantics == "buckets_left_open_right_closed":
            return "yes" if predicate.lower_f < official_high <= predicate.upper_f else "no"
        return "yes" if predicate.lower_f <= official_high <= predicate.upper_f else "no"
    return None


def _compact_semantics_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "semantics": candidate["semantics"],
            "expected_winner_count": candidate["expected_winner_count"],
            "mismatch_count": candidate["mismatch_count"],
            "expected_winner_tickers": candidate["expected_winner_tickers"],
            "mismatch_tickers": candidate["mismatch_tickers"],
        }
        for candidate in candidates
    ]


def _compact_ladder(ladder: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in ladder.items()
        if key != "contracts"
    }


def _contract_sort_key(metadata: dict[str, Any]) -> tuple[Decimal, str]:
    predicate = _predicate_from_payload(metadata.get("predicate") or {})
    if predicate.type == SettlementPredicateType.LESS_THAN:
        value = (predicate.upper_f or Decimal("-9999")) - Decimal("0.1")
    elif predicate.type == SettlementPredicateType.GREATER_THAN:
        value = (predicate.lower_f or Decimal("9999")) + Decimal("0.1")
    elif predicate.lower_f is not None:
        value = predicate.lower_f
    elif predicate.upper_f is not None:
        value = predicate.upper_f
    else:
        value = Decimal("99999")
    return value, str(metadata.get("ticker") or "")


def _implied_integer_high_range(contract: dict[str, Any]) -> tuple[Decimal | None, Decimal | None] | None:
    predicate_type = contract.get("predicate")
    lower = to_decimal(contract.get("lower_f"))
    upper = to_decimal(contract.get("upper_f"))
    if predicate_type == SettlementPredicateType.LESS_THAN.value and upper is not None:
        return None, upper - Decimal("1")
    if predicate_type == SettlementPredicateType.GREATER_THAN.value and lower is not None:
        return lower + Decimal("1"), None
    if predicate_type == SettlementPredicateType.BETWEEN_INCLUSIVE.value and lower is not None and upper is not None:
        return lower, upper
    return None


def _distance_from_ranges(
    official_high: Decimal | None,
    ranges: list[tuple[Decimal | None, Decimal | None] | None],
) -> Decimal | None:
    if official_high is None or not ranges:
        return None
    distances = []
    for value_range in ranges:
        if value_range is None:
            continue
        low, high = value_range
        if low is not None and official_high < low:
            distances.append(low - official_high)
        elif high is not None and official_high > high:
            distances.append(official_high - high)
        else:
            distances.append(Decimal("0"))
    return min(distances) if distances else None


def _format_range(value_range: tuple[Decimal | None, Decimal | None] | None) -> dict[str, str | None] | None:
    if value_range is None:
        return None
    low, high = value_range
    return {
        "low_f": str(low) if low is not None else None,
        "high_f": str(high) if high is not None else None,
    }


def _suspected_causes(
    *,
    issues: list[str],
    notes: list[str],
    official_high: Decimal | None,
    noaa_distance: Decimal | None,
    kalshi_winner_count: int,
    raw_expected_winner_count: int | None,
    effective_expected_winner_count: int | None,
) -> list[str]:
    causes = []
    if "missing_climate" in issues:
        causes.append("noaa_cdo_missing_or_lagging")
    if "boundary_semantics_resolved" in notes:
        causes.append("raw_rule_boundary_overlap_resolved_by_effective_semantics")
    if any(issue.startswith("effective_expected_winner_count=") for issue in issues):
        causes.append("no_exact_effective_noaa_winner")
    if official_high is not None and noaa_distance is not None and noaa_distance > 0:
        if noaa_distance <= Decimal("1"):
            causes.append("possible_noaa_cdo_vs_nws_daily_report_one_degree_delta")
        elif noaa_distance <= Decimal("2"):
            causes.append("possible_noaa_cdo_vs_nws_daily_report_small_delta")
        else:
            causes.append("kalshi_demo_historical_result_implausible_or_stale")
    if kalshi_winner_count == 1 and raw_expected_winner_count and raw_expected_winner_count > 1:
        causes.append("overlapping_threshold_or_boundary_contracts")
    if kalshi_winner_count == 1 and effective_expected_winner_count == 0 and noaa_distance == 0:
        causes.append("effective_semantics_inference_gap")
    return causes


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator, 6)
