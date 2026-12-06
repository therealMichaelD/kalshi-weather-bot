from __future__ import annotations

import json

from kalshi_bot.config import AppConfig
from kalshi_bot.weather.live_monitor import (
    append_weather_monitor_jsonl,
    build_weather_monitor_snapshot,
    render_weather_monitor_summary,
)


def _config() -> AppConfig:
    return AppConfig.model_validate(
        {
            "kalshi": {"environment": "demo"},
            "universe": {"series_ticker": "KXHIGHNY"},
            "execution": {"stale_data_seconds": 60},
        }
    )


def _rank_report(edge: str = "5.0000", spread: int = 4, depth: str = "10.00") -> dict:
    contract = {
        "ticker": "KXHIGHNY-26APR25-B60.5",
        "best_side": "no",
        "net_edge_cents_after_costs": edge,
        "spread_cents": spread,
        "best_side_ask_depth_fp": depth,
        "queue_ahead_fp": "3.00",
        "orderbook_updated_at": "2026-04-24T11:59:30+00:00",
        "nws_feature_status": "ok",
        "nws_prediction_status": "insufficient_nws_feature_train_events",
        "blockers": [
            "nws_enhancement_not_oos_validated",
            "ladder_rank_command_never_places_orders",
        ],
        "should_trade": False,
    }
    return {
        "series_ticker": "KXHIGHNY",
        "generated_at": "2026-04-24T12:00:00+00:00",
        "trade_mode": "rank_only_no_orders",
        "markets_scanned": 1,
        "ladders_scanned": 1,
        "ladders_returned": 1,
        "opportunities_returned": 1,
        "global_trade_blockers": ["nws_enhancement_not_oos_validated"],
        "ladders": [
            {
                "event_ticker": "KXHIGHNY-26APR25",
                "issues": [],
                "contracts": [contract],
            }
        ],
        "opportunities": [
            {
                "ticker": contract["ticker"],
                "event_ticker": "KXHIGHNY-26APR25",
                "target_date": "2026-04-25",
                "best_side": contract["best_side"],
                "net_edge_cents_after_costs": contract["net_edge_cents_after_costs"],
                "blockers": contract["blockers"],
                "should_trade": False,
            }
        ],
    }


def test_weather_monitor_snapshot_counts_blockers_and_tracks_deltas() -> None:
    first, previous = build_weather_monitor_snapshot(_rank_report(edge="3.0000", spread=5, depth="6.00"), config=_config(), iteration=1)
    second, _ = build_weather_monitor_snapshot(_rank_report(), config=_config(), iteration=2, previous_metrics=previous)
    top = second["top_blocked_opportunities"][0]

    assert first["positive_edge_contracts"] == 1
    assert first["blocked_positive_edge_contracts"] == 1
    assert first["why_no_trade_counts"]["nws_enhancement_not_oos_validated"] == 1
    assert top["edge_delta_cents"] == "2.0000"
    assert top["spread_delta_cents"] == -1
    assert top["depth_delta_fp"] == "4.0000"
    assert top["orderbook_stale"] is False
    assert "top=KXHIGHNY-26APR25-B60.5 no edge=5.0000c" in render_weather_monitor_summary(second)


def test_weather_monitor_jsonl_append_writes_one_row(tmp_path) -> None:
    output = tmp_path / "monitor.jsonl"
    snapshot, _ = build_weather_monitor_snapshot(_rank_report(), config=_config(), iteration=1)

    append_weather_monitor_jsonl(output, {"type": "weather_live_monitor_snapshot", "snapshot": snapshot})

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["type"] == "weather_live_monitor_snapshot"
    assert rows[0]["snapshot"]["contracts_ranked"] == 1
