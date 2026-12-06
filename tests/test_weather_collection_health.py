from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal

from kalshi_bot.config import AppConfig
from kalshi_bot.storage.sqlite import SQLiteStore
from kalshi_bot.weather.collection_health import (
    WeatherCollectionHealthConfig,
    build_weather_collection_health_report,
)
from kalshi_bot.weather.models import ForecastPeriod, WeatherObservation


def _config() -> AppConfig:
    return AppConfig.model_validate(
        {
            "kalshi": {"environment": "demo"},
            "universe": {"series_ticker": "KXHIGHNY"},
        }
    )


def _dt(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 4, 24, hour, minute, tzinfo=UTC)


def _snapshot_jsonl_row(row_type: str, created_at: str, *, series_ticker: str = "KXHIGHNY") -> dict:
    if row_type == "weather_live_monitor_snapshot":
        return {
            "type": row_type,
            "created_at": created_at,
            "snapshot": {
                "series_ticker": series_ticker,
                "generated_at": created_at,
                "iteration": 1,
                "markets_scanned": 6,
                "ladders_returned": 1,
                "positive_edge_contracts": 1,
                "blocked_positive_edge_contracts": 1,
                "stale_orderbook_contracts": 0,
                "missing_depth_contracts": 0,
                "should_trade_count": 0,
                "why_no_trade_counts": {"nws_enhancement_not_oos_validated": 1},
            },
        }
    return {
        "type": row_type,
        "created_at": created_at,
        "snapshot": {
            "series_ticker": series_ticker,
            "generated_at": created_at,
            "iteration": 1,
            "decision_counts": {"blocked": 1},
            "summary": {
                "active_position_count": 0,
                "orders_created": 0,
                "fills_created": 0,
                "positions_flattened": 0,
                "real_orders_placed": 0,
                "total_pnl_dollars": "0.0000",
            },
        },
    }


def _write_jsonl(path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_collection_health_reports_nws_gaps_without_network_calls(tmp_path) -> None:
    config = _config()
    monitor_jsonl = tmp_path / "monitor.jsonl"
    paper_jsonl = tmp_path / "paper.jsonl"
    store = SQLiteStore(tmp_path / "health.db")
    try:
        store.save_markets(
            [
                {
                    "ticker": "KXHIGHNY-26APR24-B62.5",
                    "event_ticker": "KXHIGHNY-26APR24",
                    "series_ticker": "KXHIGHNY",
                    "status": "open",
                    "close_time": "2026-04-25T03:59:00Z",
                }
            ],
            series_ticker="KXHIGHNY",
        )
        store.connection.execute("UPDATE markets SET updated_at = ?", (_dt(11, 50).isoformat(),))
        store.connection.commit()
        store.save_weather_observations(
            [
                WeatherObservation(station_id="KNYC", source="nws", observed_at=_dt(6), temperature_f=Decimal("62.0")),
                WeatherObservation(station_id="KNYC", source="nws", observed_at=_dt(7), temperature_f=Decimal("63.0")),
                WeatherObservation(station_id="KNYC", source="nws", observed_at=_dt(11), temperature_f=Decimal("66.0")),
            ]
        )
        store.save_weather_forecasts(
            [
                ForecastPeriod(
                    series_ticker="KXHIGHNY",
                    station_id="KNYC",
                    source="nws",
                    forecast_start=_dt(6),
                    forecast_end=_dt(12),
                    generated_at=_dt(6),
                    temperature_f=Decimal("66.0"),
                ),
                ForecastPeriod(
                    series_ticker="KXHIGHNY",
                    station_id="KNYC",
                    source="nws",
                    forecast_start=_dt(11),
                    forecast_end=_dt(18),
                    generated_at=_dt(11),
                    temperature_f=Decimal("67.0"),
                ),
            ]
        )
        _write_jsonl(
            monitor_jsonl,
            [
                _snapshot_jsonl_row("weather_live_monitor_snapshot", _dt(10).isoformat()),
                _snapshot_jsonl_row("weather_live_monitor_snapshot", _dt(11).isoformat()),
            ],
        )
        _write_jsonl(
            paper_jsonl,
            [
                _snapshot_jsonl_row("weather_paper_trade_snapshot", _dt(11).isoformat()),
            ],
        )

        report = build_weather_collection_health_report(
            config,
            store,
            series_ticker="KXHIGHNY",
            monitor_jsonl=monitor_jsonl,
            paper_jsonl=paper_jsonl,
            health_config=WeatherCollectionHealthConfig(
                lookback_hours=6,
                max_observation_gap_minutes=120,
                max_forecast_gap_minutes=360,
                max_monitor_gap_minutes=300,
                max_paper_gap_minutes=400,
                max_market_cache_age_minutes=60,
            ),
            as_of_utc=_dt(12),
        )
    finally:
        store.close()

    assert report["health"]["status"] == "warning"
    assert "nws_observation_gaps" in report["health"]["issues"]
    assert report["nws"]["observations"]["rows"] == 3
    assert report["nws"]["observations"]["gap_count"] == 1
    assert report["nws"]["observations"]["gaps"][0]["kind"] == "between_samples"
    assert report["nws"]["forecast_snapshots"]["snapshot_count"] == 2
    assert report["kalshi"]["market_cache"]["status"] == "ok"
    assert report["kalshi"]["monitor_jsonl"]["snapshot_rows"] == 2
    assert report["kalshi"]["paper_jsonl"]["latest"]["real_orders_placed"] == 0


def test_collection_health_marks_missing_core_inventory(tmp_path) -> None:
    store = SQLiteStore(tmp_path / "empty.db")
    try:
        report = build_weather_collection_health_report(
            _config(),
            store,
            series_ticker="KXHIGHNY",
            monitor_jsonl=tmp_path / "missing-monitor.jsonl",
            paper_jsonl=tmp_path / "missing-paper.jsonl",
            health_config=WeatherCollectionHealthConfig(lookback_hours=6),
            as_of_utc=_dt(12),
        )
    finally:
        store.close()

    assert report["health"]["status"] == "missing"
    assert "missing_nws_observations" in report["health"]["issues"]
    assert "missing_nws_forecast_snapshots" in report["health"]["issues"]
    assert "missing_kalshi_market_cache" in report["health"]["issues"]
    assert report["nws"]["observations"]["status"] == "missing"
    assert report["kalshi"]["monitor_jsonl"]["exists"] is False
    assert report["next_actions"]
