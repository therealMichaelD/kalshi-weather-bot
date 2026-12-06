from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

from kalshi_bot.clients.weather import normalize_noaa_daily_records
from kalshi_bot.config import AppConfig
from kalshi_bot.storage.sqlite import SQLiteStore
from kalshi_bot.weather.ladder_ranking import LADDER_RANK_BLOCKER, build_live_weather_rank_report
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
            "execution": {
                "default_order_size": "5.00",
                "max_cross_cents": 1,
                "inside_spread_join_ticks": 1,
            },
        }
    )


def _market(
    ticker: str,
    *,
    target: date,
    close_time: datetime,
    floor: int | None = None,
    cap: int | None = None,
    yes_bid: str = "0.08",
    yes_ask: str = "0.10",
    depth: str = "20.00",
) -> dict:
    event_ticker = f"KXHIGHNY-{target.strftime('%y%b%d').upper()}"
    no_bid = f"{1 - float(yes_ask):.4f}"
    no_ask = f"{1 - float(yes_bid):.4f}"
    payload = {
        "ticker": ticker,
        "event_ticker": event_ticker,
        "series_ticker": "KXHIGHNY",
        "title": f"Weather {ticker}",
        "status": "open",
        "close_time": close_time.isoformat(),
        "yes_bid_dollars": yes_bid,
        "yes_ask_dollars": yes_ask,
        "no_bid_dollars": no_bid,
        "no_ask_dollars": no_ask,
        "last_price_dollars": yes_bid,
        "volume_fp": "100",
        "open_interest_fp": "50",
        "liquidity_dollars": "100",
        "tick_size": "0.01",
        "orderbook_top": {
            "best_yes_bid": yes_bid,
            "best_yes_ask": yes_ask,
            "best_no_bid": no_bid,
            "best_no_ask": no_ask,
            "best_yes_bid_size": depth,
            "best_yes_ask_size": depth,
            "best_no_bid_size": depth,
            "best_no_ask_size": depth,
            "updated_at": close_time.isoformat(),
        },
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
    samples = [55, 60, 62] * 30
    for index, value in enumerate(samples, start=1):
        observation_date = target - timedelta(days=index)
        climate_rows.append({"date": f"{observation_date.isoformat()}T00:00:00", "datatype": "TMAX", "value": value})
    store.save_climate_daily(
        normalize_noaa_daily_records(
            climate_rows,
            station_id="GHCND:USW00094728",
            dataset_id="GHCND",
            timezone="America/New_York",
        )
    )


def test_live_weather_rank_groups_complete_ladder_and_blocks_arbitrage(tmp_path) -> None:
    now = datetime(2026, 4, 24, 12, tzinfo=UTC)
    target = date(2026, 4, 25)
    close_time = now + timedelta(hours=12)
    markets = [
        _market("KXHIGHNY-26APR25-T60", target=target, close_time=close_time, cap=60),
        _market("KXHIGHNY-26APR25-B60.5", target=target, close_time=close_time, floor=60, cap=61),
        _market("KXHIGHNY-26APR25-T61", target=target, close_time=close_time, floor=61),
    ]
    store = SQLiteStore(tmp_path / "rank.db")
    try:
        _save_foundation(store, markets, target)

        report = build_live_weather_rank_report(_config(), store, markets, series_ticker="KXHIGHNY", as_of_utc=now)
        ladder = report["ladders"][0]
        contract = ladder["contracts"][0]

        assert report["trade_mode"] == "rank_only_no_orders"
        assert ladder["coverage_status"] == "complete"
        assert ladder["normalization_applied"] is True
        assert "yes_ask_sum_below_one" in ladder["no_arbitrage"]["issues"]
        assert contract["should_trade"] is False
        assert LADDER_RANK_BLOCKER in contract["blockers"]
        assert "ladder_market_arbitrage:yes_ask_sum_below_one" in contract["blockers"]
        assert report["opportunities"][0]["should_trade"] is False
    finally:
        store.close()


def test_live_weather_rank_marks_partial_ladder_incomplete(tmp_path) -> None:
    now = datetime(2026, 4, 24, 12, tzinfo=UTC)
    target = date(2026, 4, 25)
    markets = [
        _market(
            "KXHIGHNY-26APR25-B60.5",
            target=target,
            close_time=now + timedelta(hours=12),
            floor=60,
            cap=61,
        )
    ]
    store = SQLiteStore(tmp_path / "rank.db")
    try:
        _save_foundation(store, markets, target)

        report = build_live_weather_rank_report(_config(), store, markets, series_ticker="KXHIGHNY", as_of_utc=now)
        ladder = report["ladders"][0]
        blockers = ladder["contracts"][0]["blockers"]

        assert ladder["coverage_status"] == "incomplete_or_ambiguous"
        assert "single_contract_ladder" in ladder["coverage"]["issues"]
        assert any(blocker.startswith("ladder_not_complete:") for blocker in blockers)
    finally:
        store.close()
