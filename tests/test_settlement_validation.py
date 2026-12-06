from __future__ import annotations

from kalshi_bot.clients.weather import normalize_noaa_daily_records
from kalshi_bot.config import AppConfig
from kalshi_bot.storage.sqlite import SQLiteStore
from kalshi_bot.weather.settlement import SettlementMetadataResolver
from kalshi_bot.weather.validation import build_ladder_settlement_report, build_settlement_validation_report


def _config() -> AppConfig:
    return AppConfig.model_validate(
        {
            "kalshi": {"environment": "demo"},
            "universe": {"series_ticker": "KXHIGHNY"},
        }
    )


def _market(ticker: str, result: str, *, floor: int | None = None, cap: int | None = None) -> dict:
    payload = {
        "ticker": ticker,
        "event_ticker": "KXHIGHNY-26FEB20",
        "series_ticker": "KXHIGHNY",
        "status": "finalized",
        "result": result,
        "close_time": "2026-02-21T04:59:00Z",
        "rules_primary": (
            "If the highest temperature recorded in Central Park, New York for February 20, 2026 "
            "as reported by the National Weather Service's Climatological Report (Daily), "
            "then the market resolves to Yes."
        ),
    }
    if floor is not None:
        payload["floor_strike"] = floor
    if cap is not None:
        payload["cap_strike"] = cap
    return payload


def test_settlement_validation_compares_kalshi_result_to_noaa_tmax(tmp_path) -> None:
    config = _config()
    resolver = SettlementMetadataResolver(config.weather)
    markets = [
        _market("KXHIGHNY-26FEB20-T46", "yes", floor=46),
        _market("KXHIGHNY-26FEB20-T50", "yes", floor=50),
    ]
    metadata = [resolver.parse_market(market) for market in markets]
    climate = normalize_noaa_daily_records(
        [{"date": "2026-02-20T00:00:00", "datatype": "TMAX", "value": 47}],
        station_id="GHCND:USW00094728",
        dataset_id="GHCND",
        timezone="America/New_York",
    )

    store = SQLiteStore(tmp_path / "validation.db")
    try:
        store.save_market_settlement_metadata(metadata)
        store.save_climate_daily(climate)

        report = build_settlement_validation_report(store, series_ticker="KXHIGHNY")

        assert report["finalized_markets"] == 2
        assert report["validated"] == 2
        assert report["matches"] == 1
        assert report["mismatches"] == 1
        assert report["examples"][0]["ticker"] == "KXHIGHNY-26FEB20-T50"
        assert report["examples"][0]["official_high_f"] == "47.0"
        assert report["examples"][0]["expected_result"] == "no"
        assert report["examples"][0]["kalshi_result"] == "yes"
    finally:
        store.close()


def test_settlement_validation_separates_missing_climate_from_mismatches(tmp_path) -> None:
    config = _config()
    resolver = SettlementMetadataResolver(config.weather)
    metadata = [resolver.parse_market(_market("KXHIGHNY-26FEB20-T46", "yes", floor=46))]

    store = SQLiteStore(tmp_path / "validation.db")
    try:
        store.save_market_settlement_metadata(metadata)

        report = build_settlement_validation_report(store, series_ticker="KXHIGHNY")

        assert report["validated"] == 0
        assert report["mismatches"] == 0
        assert report["missing_climate"] == 1
        assert report["examples"][0]["validation_status"] == "missing_climate"
    finally:
        store.close()


def test_ladder_report_flags_missing_kalshi_winner_and_contract_mismatch(tmp_path) -> None:
    config = _config()
    resolver = SettlementMetadataResolver(config.weather)
    markets = [
        _market("KXHIGHNY-26FEB20-T39", "no", cap=39),
        _market("KXHIGHNY-26FEB20-B40.5", "no", floor=40, cap=41),
        _market("KXHIGHNY-26FEB20-T41", "no", floor=41),
    ]
    metadata = [resolver.parse_market(market) for market in markets]
    climate = normalize_noaa_daily_records(
        [{"date": "2026-02-20T00:00:00", "datatype": "TMAX", "value": 40}],
        station_id="GHCND:USW00094728",
        dataset_id="GHCND",
        timezone="America/New_York",
    )

    store = SQLiteStore(tmp_path / "validation.db")
    try:
        store.save_market_settlement_metadata(metadata)
        store.save_climate_daily(climate)

        report = build_ladder_settlement_report(store, series_ticker="KXHIGHNY")
        ladder = report["examples"][0]

        assert report["finalized_ladders"] == 1
        assert report["problem_ladders"] == 1
        assert report["contract_mismatches"] == 1
        assert ladder["official_high_f"] == "40.0"
        assert ladder["expected_winner_count"] == 1
        assert ladder["kalshi_winner_count"] == 0
        assert "kalshi_winner_count=0" in ladder["issues"]
        assert "contract_mismatch" in ladder["issues"]
        assert ladder["expected_winners"][0]["ticker"] == "KXHIGHNY-26FEB20-B40.5"
        assert ladder["kalshi_winner_implied_high_ranges"] == []
    finally:
        store.close()


def test_ladder_report_marks_clean_exactly_one_winner(tmp_path) -> None:
    config = _config()
    resolver = SettlementMetadataResolver(config.weather)
    markets = [
        _market("KXHIGHNY-26FEB20-T39", "no", cap=39),
        _market("KXHIGHNY-26FEB20-B40.5", "yes", floor=40, cap=41),
        _market("KXHIGHNY-26FEB20-T41", "no", floor=41),
    ]
    metadata = [resolver.parse_market(market) for market in markets]
    climate = normalize_noaa_daily_records(
        [{"date": "2026-02-20T00:00:00", "datatype": "TMAX", "value": 40}],
        station_id="GHCND:USW00094728",
        dataset_id="GHCND",
        timezone="America/New_York",
    )

    store = SQLiteStore(tmp_path / "validation.db")
    try:
        store.save_market_settlement_metadata(metadata)
        store.save_climate_daily(climate)

        report = build_ladder_settlement_report(
            store,
            series_ticker="KXHIGHNY",
            only_problems=False,
        )
        ladder = report["examples"][0]

        assert report["clean_ladders"] == 1
        assert report["problem_ladders"] == 0
        assert ladder["issues"] == []
        assert ladder["kalshi_exactly_one_winner"] is True
        assert ladder["expected_exactly_one_winner"] is True
        assert ladder["all_contracts_match_expected"] is True
        assert ladder["suspected_causes"] == []
    finally:
        store.close()


def test_ladder_report_infers_boundary_semantics_when_raw_rules_overlap(tmp_path) -> None:
    config = _config()
    resolver = SettlementMetadataResolver(config.weather)
    markets = [
        _market("KXHIGHNY-26FEB20-B32.5", "yes", floor=32, cap=33),
        _market("KXHIGHNY-26FEB20-B33.5", "no", floor=33, cap=34),
    ]
    metadata = [resolver.parse_market(market) for market in markets]
    climate = normalize_noaa_daily_records(
        [{"date": "2026-02-20T00:00:00", "datatype": "TMAX", "value": 33}],
        station_id="GHCND:USW00094728",
        dataset_id="GHCND",
        timezone="America/New_York",
    )

    store = SQLiteStore(tmp_path / "validation.db")
    try:
        store.save_market_settlement_metadata(metadata)
        store.save_climate_daily(climate)

        report = build_ladder_settlement_report(store, series_ticker="KXHIGHNY", only_problems=False)
        ladder = report["examples"][0]

        assert report["clean_ladders"] == 1
        assert report["problem_ladders"] == 0
        assert report["raw_expected_not_exactly_one_winner_ladders"] == 1
        assert report["effective_expected_not_exactly_one_winner_ladders"] == 0
        assert report["boundary_semantics_resolved_ladders"] == 1
        assert ladder["raw_expected_winner_count"] == 2
        assert ladder["effective_expected_winner_count"] == 1
        assert ladder["best_effective_semantics"] == "buckets_left_open_right_closed"
        assert ladder["effective_expected_winners"][0]["ticker"] == "KXHIGHNY-26FEB20-B32.5"
        assert "boundary_semantics_resolved" in ladder["notes"]
        assert "raw_rule_boundary_overlap_resolved_by_effective_semantics" not in report["suspected_cause_counts"]
    finally:
        store.close()


def test_ladder_report_labels_large_demo_result_gaps(tmp_path) -> None:
    config = _config()
    resolver = SettlementMetadataResolver(config.weather)
    metadata = [resolver.parse_market(_market("KXHIGHNY-26FEB20-T92", "yes", floor=92))]
    climate = normalize_noaa_daily_records(
        [{"date": "2026-02-20T00:00:00", "datatype": "TMAX", "value": 87}],
        station_id="GHCND:USW00094728",
        dataset_id="GHCND",
        timezone="America/New_York",
    )

    store = SQLiteStore(tmp_path / "validation.db")
    try:
        store.save_market_settlement_metadata(metadata)
        store.save_climate_daily(climate)

        report = build_ladder_settlement_report(store, series_ticker="KXHIGHNY")
        ladder = report["examples"][0]

        assert ladder["noaa_distance_from_kalshi_winner_degrees"] == "6.0"
        assert ladder["kalshi_winner_implied_high_ranges"] == [{"low_f": "93", "high_f": None}]
        assert "kalshi_demo_historical_result_implausible_or_stale" in ladder["suspected_causes"]
        assert report["suspected_cause_counts"]["kalshi_demo_historical_result_implausible_or_stale"] == 1
    finally:
        store.close()
