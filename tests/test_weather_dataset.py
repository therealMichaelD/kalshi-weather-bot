from __future__ import annotations

from kalshi_bot.clients.weather import normalize_noaa_daily_records
from kalshi_bot.config import AppConfig
from kalshi_bot.storage.sqlite import SQLiteStore
from kalshi_bot.weather.dataset import build_weather_training_dataset, write_weather_training_dataset
from kalshi_bot.weather.settlement import SettlementMetadataResolver


def _config() -> AppConfig:
    return AppConfig.model_validate(
        {
            "kalshi": {"environment": "demo"},
            "universe": {"series_ticker": "KXHIGHNY"},
        }
    )


def _market(
    ticker: str,
    result: str,
    *,
    event_ticker: str = "KXHIGHNY-26FEB20",
    floor: int | None = None,
    cap: int | None = None,
) -> dict:
    payload = {
        "ticker": ticker,
        "event_ticker": event_ticker,
        "series_ticker": "KXHIGHNY",
        "title": f"Weather ladder {ticker}",
        "status": "finalized",
        "result": result,
        "close_time": "2026-02-21T04:59:00Z",
        "expected_expiration_time": "2026-02-21T15:00:00Z",
        "latest_expiration_time": "2026-02-27T15:00:00Z",
        "last_price_dollars": "0.9900" if result == "yes" else "0.0100",
        "yes_bid_dollars": "0.9800" if result == "yes" else "0.0100",
        "yes_ask_dollars": "0.9900" if result == "yes" else "0.0200",
        "no_bid_dollars": "0.0100" if result == "yes" else "0.9800",
        "no_ask_dollars": "0.0200" if result == "yes" else "0.9900",
        "volume_fp": "100.00",
        "open_interest_fp": "50.00",
        "liquidity_dollars": "200.00",
        "tick_size": "0.01",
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


def _save_foundation(store: SQLiteStore, markets: list[dict], *, tmax: int | None) -> None:
    resolver = SettlementMetadataResolver(_config().weather)
    store.save_weather_station_mappings(resolver.station_mappings())
    store.save_markets(markets, series_ticker="KXHIGHNY")
    store.save_market_settlement_metadata([resolver.parse_market(market) for market in markets])
    if tmax is not None:
        store.save_climate_daily(
            normalize_noaa_daily_records(
                [
                    {"date": "2026-02-20T00:00:00", "datatype": "TMAX", "value": tmax},
                    {"date": "2026-02-20T00:00:00", "datatype": "TMIN", "value": 28},
                    {"date": "2026-02-20T00:00:00", "datatype": "PRCP", "value": 0.01},
                ],
                station_id="GHCND:USW00094728",
                dataset_id="GHCND",
                timezone="America/New_York",
            )
        )


def test_weather_training_dataset_marks_clean_ladder_trainable(tmp_path) -> None:
    markets = [
        _market("KXHIGHNY-26FEB20-T39", "no", cap=39),
        _market("KXHIGHNY-26FEB20-B40.5", "yes", floor=40, cap=41),
        _market("KXHIGHNY-26FEB20-T41", "no", floor=41),
    ]
    store = SQLiteStore(tmp_path / "dataset.db")
    try:
        _save_foundation(store, markets, tmax=40)

        dataset = build_weather_training_dataset(store, series_ticker="KXHIGHNY", include_rows=True)
        winner = next(row for row in dataset["contracts"] if row["ticker"] == "KXHIGHNY-26FEB20-B40.5")

        assert dataset["summary"]["events_total"] == 1
        assert dataset["summary"]["trusted_events"] == 1
        assert dataset["summary"]["trainable_contracts"] == 3
        assert winner["trust_bucket"] == "trusted"
        assert winner["training_label"] == 1
        assert winner["use_for_training"] is True
        assert winner["official_high_f"] == "40.0"
        assert winner["measurement_start_utc"] == "2026-02-20T05:00:00+00:00"
        assert winner["timezone"] == "America/New_York"
    finally:
        store.close()


def test_weather_training_dataset_trusts_boundary_resolved_ladder(tmp_path) -> None:
    markets = [
        _market("KXHIGHNY-26FEB20-B32.5", "yes", floor=32, cap=33),
        _market("KXHIGHNY-26FEB20-B33.5", "no", floor=33, cap=34),
    ]
    store = SQLiteStore(tmp_path / "dataset.db")
    try:
        _save_foundation(store, markets, tmax=33)

        dataset = build_weather_training_dataset(store, series_ticker="KXHIGHNY", include_rows=True)
        event = dataset["events"][0]

        assert dataset["summary"]["trusted_events"] == 1
        assert event["trust_bucket"] == "trusted"
        assert "boundary_semantics_resolved" in event["trust_reasons"]
        assert event["best_effective_semantics"] == "buckets_left_open_right_closed"
    finally:
        store.close()


def test_weather_training_dataset_quarantines_suspect_demo_result(tmp_path) -> None:
    markets = [_market("KXHIGHNY-26FEB20-T92", "yes", floor=92)]
    store = SQLiteStore(tmp_path / "dataset.db")
    try:
        _save_foundation(store, markets, tmax=87)

        dataset = build_weather_training_dataset(store, series_ticker="KXHIGHNY", include_rows=True)
        row = dataset["contracts"][0]

        assert dataset["summary"]["quarantined_events"] == 1
        assert dataset["summary"]["trainable_contracts"] == 0
        assert row["trust_bucket"] == "quarantined"
        assert row["effective_expected_result"] == "no"
        assert row["training_label"] is None
        assert row["use_for_training"] is False
        assert "kalshi_demo_historical_result_implausible_or_stale" in row["trust_reasons"]
    finally:
        store.close()


def test_weather_training_dataset_writes_jsonl(tmp_path) -> None:
    markets = [
        _market("KXHIGHNY-26FEB20-T39", "no", cap=39),
        _market("KXHIGHNY-26FEB20-B40.5", "yes", floor=40, cap=41),
    ]
    output = tmp_path / "dataset.jsonl"
    store = SQLiteStore(tmp_path / "dataset.db")
    try:
        _save_foundation(store, markets, tmax=40)
        dataset = build_weather_training_dataset(store, series_ticker="KXHIGHNY", include_rows=True)

        rows_written = write_weather_training_dataset(dataset, output, row_type="contracts")

        assert rows_written == 2
        assert len(output.read_text(encoding="utf-8").splitlines()) == 2
    finally:
        store.close()
