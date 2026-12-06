from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

from kalshi_bot.clients.weather import normalize_noaa_daily_records
from kalshi_bot.config import AppConfig
from kalshi_bot.storage.sqlite import SQLiteStore
from kalshi_bot.weather.live_preview import UNTRUSTED_NWS_REASON, build_live_fair_value_preview
from kalshi_bot.weather.settlement import SettlementMetadataResolver


def _config() -> AppConfig:
    return AppConfig.model_validate(
        {
            "kalshi": {"environment": "demo"},
            "universe": {
                "series_ticker": "KXHIGHNY",
                "min_volume_fp": "10",
                "min_open_interest_fp": "5",
                "max_spread_cents": 10,
                "min_seconds_to_close": 60,
                "max_seconds_to_close": 604800,
                "max_markets": 10,
            },
        }
    )


def _market(
    ticker: str,
    *,
    target: date,
    close_time: datetime,
    yes_bid: str = "0.01",
    yes_ask: str = "0.02",
    volume: str = "100",
    open_interest: str = "50",
    status: str = "open",
    floor: int | None = None,
    cap: int | None = None,
) -> dict:
    event_ticker = f"KXHIGHNY-{target.strftime('%y%b%d').upper()}"
    payload = {
        "ticker": ticker,
        "event_ticker": event_ticker,
        "series_ticker": "KXHIGHNY",
        "title": f"Weather {ticker}",
        "status": status,
        "close_time": close_time.isoformat(),
        "yes_bid_dollars": yes_bid,
        "yes_ask_dollars": yes_ask,
        "no_bid_dollars": str(1 - float(yes_ask)),
        "no_ask_dollars": str(1 - float(yes_bid)),
        "last_price_dollars": yes_bid,
        "volume_fp": volume,
        "open_interest_fp": open_interest,
        "liquidity_dollars": "100",
        "tick_size": "0.01",
        "rules_primary": (
            f"If the highest temperature recorded in Central Park, New York for {target:%B %d, %Y} "
            "as reported by the National Weather Service's Climatological Report (Daily), "
            "then the market resolves to Yes."
        ),
    }
    if floor is not None:
        payload["floor_strike"] = floor
    if cap is not None:
        payload["cap_strike"] = cap
    return payload


def _save_foundation(store: SQLiteStore, markets: list[dict], target: date) -> None:
    resolver = SettlementMetadataResolver(_config().weather)
    store.save_weather_station_mappings(resolver.station_mappings())
    store.save_markets(markets, series_ticker="KXHIGHNY")
    store.save_market_settlement_metadata([resolver.parse_market(market) for market in markets])
    climate_rows = []
    for days_back in range(90, 0, -1):
        observation_date = target - timedelta(days=days_back)
        climate_rows.append({"date": f"{observation_date.isoformat()}T00:00:00", "datatype": "TMAX", "value": 80})
    store.save_climate_daily(
        normalize_noaa_daily_records(
            climate_rows,
            station_id="GHCND:USW00094728",
            dataset_id="GHCND",
            timezone="America/New_York",
        )
    )


def test_live_fair_value_preview_never_allows_trade_even_with_positive_edge(tmp_path) -> None:
    now = datetime(2026, 4, 24, 12, tzinfo=UTC)
    target = date(2026, 4, 25)
    markets = [
        _market(
            "KXHIGHNY-26APR25-T60",
            target=target,
            close_time=now + timedelta(hours=12),
            yes_bid="0.01",
            yes_ask="0.02",
            floor=60,
        )
    ]
    store = SQLiteStore(tmp_path / "preview.db")
    try:
        _save_foundation(store, markets, target)

        report = build_live_fair_value_preview(_config(), store, markets, series_ticker="KXHIGHNY", as_of_utc=now)
        preview = report["previews"][0]

        assert report["trade_mode"] == "preview_only_no_orders"
        assert preview["should_trade"] is False
        assert preview["best_edge_cents_after_costs"] is not None
        assert float(preview["best_edge_cents_after_costs"]) > 0
        assert UNTRUSTED_NWS_REASON in preview["trade_blockers"]
        assert "live_preview_command_never_places_orders" in preview["trade_blockers"]
    finally:
        store.close()


def test_live_fair_value_preview_reports_liquidity_and_spread_blockers(tmp_path) -> None:
    now = datetime(2026, 4, 24, 12, tzinfo=UTC)
    target = date(2026, 4, 25)
    markets = [
        _market(
            "KXHIGHNY-26APR25-T60",
            target=target,
            close_time=now + timedelta(hours=12),
            yes_bid="0.20",
            yes_ask="0.50",
            volume="0",
            open_interest="0",
            floor=60,
        )
    ]
    store = SQLiteStore(tmp_path / "preview.db")
    try:
        _save_foundation(store, markets, target)

        report = build_live_fair_value_preview(_config(), store, markets, series_ticker="KXHIGHNY", as_of_utc=now)
        blockers = report["previews"][0]["trade_blockers"]

        assert "volume_below_minimum" in blockers
        assert "open_interest_below_minimum" in blockers
        assert "spread_too_wide" in blockers
        assert any(reason.startswith("nws_features_unavailable:") for reason in blockers)
    finally:
        store.close()
