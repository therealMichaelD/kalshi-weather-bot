from __future__ import annotations

from kalshi_bot.data.backfill import resolve_market_window, route_time_segments


def test_route_time_segments_crosses_cutoff() -> None:
    segments = route_time_segments(100, 300, 200)
    assert [segment.source for segment in segments] == ["historical", "live"]
    assert segments[0].start_ts == 100
    assert segments[0].end_ts == 199
    assert segments[1].start_ts == 200
    assert segments[1].end_ts == 300


def test_resolve_market_window_skips_markets_outside_requested_range() -> None:
    market = {
        "created_time": "2026-02-19T17:38:59.330981Z",
        "close_time": "2026-02-21T04:59:00Z",
        "settlement_ts": "2026-02-21T17:25:42.199503Z",
    }

    assert resolve_market_window(market, 1774310400, 1776988800) is None


def test_resolve_market_window_clips_to_market_lifetime() -> None:
    market = {
        "created_time": "2026-04-01T10:00:00Z",
        "close_time": "2026-04-03T04:59:00Z",
    }

    assert resolve_market_window(market, 1775000000, 1777000000) == (1775037600, 1775192341)
