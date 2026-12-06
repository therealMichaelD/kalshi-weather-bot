from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from kalshi_bot.config import AppConfig
from kalshi_bot.weather.decision_audit import build_weather_decision_audit_report
from kalshi_bot.weather.paper_report import build_weather_paper_report
from kalshi_bot.weather.paper_trading import append_weather_paper_jsonl, apply_weather_paper_decisions


class FakeSettlementStore:
    def __init__(self, *, market_status: str | None = None, market_result: str | None = None) -> None:
        self.market_status = market_status
        self.market_result = market_result

    def list_market_settlement_metadata(self, *, series_ticker: str | None = None, event_ticker: str | None = None) -> list[dict]:
        if self.market_status is None:
            return []
        return [
            {
                "ticker": "KXHIGHNY-26APR25-B60.5",
                "event_ticker": "KXHIGHNY-26APR25",
                "series_ticker": "KXHIGHNY",
                "target_date": "2026-04-25",
                "station_name": "Central Park, New York",
                "noaa_station_id": "GHCND:USW00094728",
                "predicate": {"type": "between_inclusive", "lower_f": "60", "upper_f": "61"},
                "raw_market": {
                    "ticker": "KXHIGHNY-26APR25-B60.5",
                    "event_ticker": "KXHIGHNY-26APR25",
                    "title": "Weather",
                    "status": self.market_status,
                    "result": self.market_result,
                },
            }
        ]

    def list_markets(self, series_ticker: str | None = None, status: str | None = None) -> list[dict]:
        return [
            row["raw_market"]
            for row in self.list_market_settlement_metadata(series_ticker=series_ticker)
        ]

    def list_weather_station_mappings(self) -> list[dict]:
        return [
            {
                "series_ticker": "KXHIGHNY",
                "city": "New York, NY",
                "settlement_station_name": "Central Park, New York",
                "nws_station_id": "KNYC",
                "noaa_station_id": "GHCND:USW00094728",
                "timezone": "America/New_York",
            }
        ]

    def load_climate_daily(
        self,
        station_id: str,
        *,
        start: str | None = None,
        end: str | None = None,
        source: str = "noaa_cdo",
    ) -> list[dict]:
        return [
            {
                "station_id": station_id,
                "observation_date": "2026-04-25",
                "timezone": "America/New_York",
                "tmax_f": "60",
            }
        ]


def _config() -> AppConfig:
    return AppConfig.model_validate(
        {
            "kalshi": {"environment": "demo"},
            "universe": {"series_ticker": "KXHIGHNY", "max_markets": 5},
            "execution": {
                "default_order_size": "2.00",
                "max_order_size": "5.00",
                "stale_data_seconds": 60,
                "time_in_force": "good_till_canceled",
            },
            "risk": {"max_order_contracts": "3.00"},
            "ops": {"kill_switch": {"enabled": False}},
        }
    )


def _rank_report(
    *,
    blockers: list[str] | None = None,
    yes_bid: str = "0.3000",
    yes_ask: str = "0.3500",
) -> dict:
    blockers = blockers or [
        "live_preview_command_never_places_orders",
        "ladder_rank_command_never_places_orders",
    ]
    contract = {
        "ticker": "KXHIGHNY-26APR25-B60.5",
        "title": "Weather",
        "predicate": "between_inclusive",
        "lower_f": "60",
        "upper_f": "61",
        "raw_fair_yes_probability": "0.60",
        "rank_fair_yes_probability": "0.60",
        "market_yes_bid_dollars": yes_bid,
        "market_yes_ask_dollars": yes_ask,
        "market_no_bid_dollars": "0.6500",
        "market_no_ask_dollars": "0.7000",
        "spread_cents": 5,
        "volume_fp": "500.00",
        "open_interest_fp": "300.00",
        "orderbook_updated_at": "2026-04-24T11:59:45+00:00",
        "nws_feature_status": "ok",
        "nws_prediction_status": "ok",
        "best_side": "yes",
        "net_edge_cents_after_costs": "8.2500",
        "yes_edge_cents_after_costs": "8.2500",
        "no_edge_cents_after_costs": "-20.0000",
        "estimated_fee_cents": "1.0000",
        "assumed_slippage_cents": "2",
        "passive_limit_price_dollars": "0.3100",
        "passive_price_action": "improve_inside_spread",
        "queue_ahead_fp": "0",
        "best_side_ask_depth_fp": "10.00",
        "blockers": blockers,
        "should_trade": False,
    }
    return {
        "series_ticker": "KXHIGHNY",
        "generated_at": "2026-04-24T12:00:00+00:00",
        "trade_mode": "rank_only_no_orders",
        "markets_scanned": 1,
        "ladders_scanned": 1,
        "opportunities_returned": 1,
        "global_trade_blockers": blockers,
        "ladders": [
            {
                "event_ticker": "KXHIGHNY-26APR25",
                "target_date": "2026-04-25",
                "coverage_status": "complete",
                "normalization_applied": True,
                "raw_fair_probability_sum": "1.00",
                "no_arbitrage": {"evaluated": True, "issues": []},
                "issues": [],
                "contracts": [contract],
            }
        ],
        "opportunities": [
            {
                "event_ticker": "KXHIGHNY-26APR25",
                "target_date": "2026-04-25",
                "coverage_status": "complete",
                "ticker": contract["ticker"],
                "best_side": contract["best_side"],
                "net_edge_cents_after_costs": contract["net_edge_cents_after_costs"],
                "passive_limit_price_dollars": contract["passive_limit_price_dollars"],
                "queue_ahead_fp": contract["queue_ahead_fp"],
                "blockers": contract["blockers"],
                "should_trade": False,
            }
        ],
    }


def _audit(config: AppConfig, rank_report: dict | None = None) -> dict:
    return build_weather_decision_audit_report(
        config,
        rank_report or _rank_report(),
        as_of_utc=datetime(2026, 4, 24, 12, 0, tzinfo=UTC),
    )


def _write_snapshot(path: Path, snapshot: dict, state: dict) -> None:
    append_weather_paper_jsonl(
        path,
        {
            "type": "weather_paper_trade_snapshot",
            "run_id": snapshot["run_id"],
            "iteration": snapshot["iteration"],
            "snapshot": snapshot,
            "paper_state": state,
            "audit_report": _audit(_config()),
        },
    )


def test_paper_report_warns_when_ledger_missing(tmp_path) -> None:
    report = build_weather_paper_report(
        FakeSettlementStore(),
        series_ticker="KXHIGHNY",
        input_jsonl=tmp_path / "missing.jsonl",
    )

    assert report["summary"]["journal_exists"] is False
    assert report["summary"]["entry_count"] == 0
    assert "paper_ledger_missing" in report["summary"]["warnings"]
    assert "no_paper_entries" in report["summary"]["warnings"]


def test_paper_report_marks_open_entry_pending_settlement(tmp_path) -> None:
    cfg = _config()
    output = tmp_path / "paper.jsonl"
    snapshot, state = apply_weather_paper_decisions(cfg, _audit(cfg), run_id="run-1", iteration=1)
    _write_snapshot(output, snapshot, state)

    report = build_weather_paper_report(
        FakeSettlementStore(market_status="open"),
        series_ticker="KXHIGHNY",
        input_jsonl=output,
    )

    assert report["summary"]["entry_count"] == 1
    assert report["summary"]["pending_entry_count"] == 1
    assert report["summary"]["total_model_net_expected_value_dollars"] == "0.1650"
    assert report["summary"]["estimated_fees_dollars"] == "0.0200"
    assert report["summary"]["estimated_slippage_dollars"] == "0.0400"
    assert "no_trusted_settled_paper_entries" in report["summary"]["warnings"]


def test_paper_report_scores_trusted_settled_entry_and_drawdown(tmp_path) -> None:
    cfg = _config()
    output = tmp_path / "paper-settled.jsonl"
    first_snapshot, state = apply_weather_paper_decisions(cfg, _audit(cfg), run_id="run-1", iteration=1)
    _write_snapshot(output, first_snapshot, state)
    blocked_rank = _rank_report(
        blockers=[
            "nws_enhancement_not_oos_validated",
            "live_preview_command_never_places_orders",
            "ladder_rank_command_never_places_orders",
        ],
        yes_bid="0.2900",
        yes_ask="0.3300",
    )
    second_snapshot, state = apply_weather_paper_decisions(
        cfg,
        _audit(cfg, blocked_rank),
        state,
        run_id="run-1",
        iteration=2,
    )
    _write_snapshot(output, second_snapshot, state)

    report = build_weather_paper_report(
        FakeSettlementStore(market_status="finalized", market_result="yes"),
        series_ticker="KXHIGHNY",
        input_jsonl=output,
        include_rows=True,
    )

    assert report["summary"]["entry_count"] == 1
    assert report["summary"]["closed_trade_count"] == 1
    assert report["summary"]["trusted_settled_entry_count"] == 1
    assert report["summary"]["hit_count"] == 1
    assert report["summary"]["hit_rate"] == 1.0
    assert report["summary"]["realized_pnl_dollars"] == "-0.0400"
    assert report["summary"]["max_drawdown_dollars"] == "0.0700"
    assert report["rows"]["entries"][0]["hold_to_settlement_pnl_dollars"] == "1.3800"
    assert report["rows"]["closed_trades"][0]["realized_pnl_dollars"] == "-0.0400"
