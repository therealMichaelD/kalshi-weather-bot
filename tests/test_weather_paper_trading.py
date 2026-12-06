from __future__ import annotations

import json
from datetime import UTC, datetime

from kalshi_bot.config import AppConfig
from kalshi_bot.weather.decision_audit import build_weather_decision_audit_report
from kalshi_bot.weather.paper_trading import (
    append_weather_paper_jsonl,
    apply_weather_paper_decisions,
    build_weather_paper_status,
    load_weather_paper_state,
    render_weather_paper_status,
    render_weather_paper_summary,
)


def _config(*, kill_switch: bool = False, max_daily_loss_cents: int = 2000) -> AppConfig:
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
            "risk": {
                "kill_switch": kill_switch,
                "max_order_contracts": "3.00",
                "max_daily_loss_cents": max_daily_loss_cents,
            },
            "ops": {"kill_switch": {"enabled": False}},
        }
    )


def _rank_report(
    *,
    blockers: list[str] | None = None,
    edge: str = "8.2500",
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
        "net_edge_cents_after_costs": edge,
        "yes_edge_cents_after_costs": edge,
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


def test_paper_trading_opens_paper_position_and_writes_jsonl(tmp_path) -> None:
    cfg = _config()
    snapshot, state = apply_weather_paper_decisions(
        cfg,
        _audit(cfg),
        run_id="run-1",
        iteration=1,
        as_of_utc=datetime(2026, 4, 24, 12, 0, tzinfo=UTC),
    )

    assert snapshot["trade_mode"] == "paper_trading_no_real_orders"
    assert snapshot["summary"]["entries_opened"] == 1
    assert snapshot["summary"]["real_orders_placed"] == 0
    assert snapshot["paper_orders"][0]["real_order"] is False
    assert snapshot["paper_fills"][0]["real_fill"] is False
    assert snapshot["paper_orders"][0]["action"] == "buy"
    assert snapshot["paper_orders"][0]["price_dollars"] == "0.3100"
    assert state["positions"]["KXHIGHNY-26APR25-B60.5"]["average_price_dollars"] == "0.3100"
    assert "paper_orders=1" in render_weather_paper_summary(snapshot)

    output = tmp_path / "paper.jsonl"
    append_weather_paper_jsonl(output, {"type": "weather_paper_trade_snapshot", "snapshot": snapshot})
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["snapshot"]["summary"]["active_position_count"] == 1


def test_paper_trading_skips_blocked_decision() -> None:
    cfg = _config()
    blocked_rank = _rank_report(
        blockers=[
            "nws_enhancement_not_oos_validated",
            "live_preview_command_never_places_orders",
            "ladder_rank_command_never_places_orders",
        ]
    )
    snapshot, state = apply_weather_paper_decisions(
        cfg,
        _audit(cfg, blocked_rank),
        run_id="run-1",
        iteration=1,
    )

    assert snapshot["summary"]["orders_created"] == 0
    assert snapshot["summary"]["decisions_skipped"] == 1
    assert snapshot["skipped_decisions"][0]["reason"] == "decision_blocked"
    assert state["positions"] == {}


def test_paper_trading_flattens_when_decision_becomes_blocked() -> None:
    cfg = _config()
    _, state = apply_weather_paper_decisions(cfg, _audit(cfg), run_id="run-1", iteration=1)
    blocked_rank = _rank_report(
        blockers=[
            "nws_enhancement_not_oos_validated",
            "live_preview_command_never_places_orders",
            "ladder_rank_command_never_places_orders",
        ],
        yes_bid="0.2900",
        yes_ask="0.3300",
    )

    snapshot, state = apply_weather_paper_decisions(
        cfg,
        _audit(cfg, blocked_rank),
        state,
        run_id="run-1",
        iteration=2,
    )

    assert snapshot["summary"]["positions_flattened"] == 1
    assert snapshot["paper_orders"][0]["action"] == "sell"
    assert snapshot["paper_orders"][0]["price_dollars"] == "0.2900"
    assert snapshot["flattened_positions"][0]["flatten_reason"] == "decision_blocked"
    assert snapshot["summary"]["realized_pnl_dollars"] == "-0.0400"
    assert state["positions"] == {}


def test_paper_trading_kill_switch_flattens_existing_position() -> None:
    cfg = _config()
    _, state = apply_weather_paper_decisions(cfg, _audit(cfg), run_id="run-1", iteration=1)
    kill_cfg = _config(kill_switch=True)

    snapshot, state = apply_weather_paper_decisions(
        kill_cfg,
        _audit(kill_cfg),
        state,
        run_id="run-1",
        iteration=2,
    )

    assert snapshot["summary"]["positions_flattened"] == 1
    assert snapshot["summary"]["kill_switch_reasons"] == ["risk_kill_switch_enabled"]
    assert snapshot["flattened_positions"][0]["flatten_reason"] == "kill_switch"
    assert state["positions"] == {}


def test_paper_state_resumes_without_duplicate_entry_fill(tmp_path) -> None:
    cfg = _config()
    output = tmp_path / "paper.jsonl"
    first_snapshot, first_state = apply_weather_paper_decisions(cfg, _audit(cfg), run_id="run-1", iteration=1)
    append_weather_paper_jsonl(
        output,
        {
            "type": "weather_paper_trade_snapshot",
            "run_id": "run-1",
            "iteration": 1,
            "snapshot": first_snapshot,
            "paper_state": first_state,
        },
    )

    resumed_state = load_weather_paper_state(output)
    second_snapshot, second_state = apply_weather_paper_decisions(
        cfg,
        _audit(cfg),
        resumed_state,
        run_id="run-2",
        iteration=1,
    )

    assert resumed_state["positions"]["KXHIGHNY-26APR25-B60.5"]["average_price_dollars"] == "0.3100"
    assert len(resumed_state["fills"]) == 1
    assert second_snapshot["summary"]["orders_created"] == 0
    assert second_snapshot["summary"]["fills_created"] == 0
    assert second_snapshot["summary"]["positions_held"] == 1
    assert len(second_state["fills"]) == 1


def test_paper_state_loader_reconstructs_legacy_snapshot_rows(tmp_path) -> None:
    cfg = _config()
    output = tmp_path / "legacy-paper.jsonl"
    snapshot, _ = apply_weather_paper_decisions(cfg, _audit(cfg), run_id="run-1", iteration=1)

    append_weather_paper_jsonl(output, {"type": "weather_paper_trade_snapshot", "snapshot": snapshot})
    resumed_state = load_weather_paper_state(output)

    assert "KXHIGHNY-26APR25-B60.5" in resumed_state["positions"]
    assert len(resumed_state["orders"]) == 1
    assert len(resumed_state["fills"]) == 1
    assert resumed_state["last_updated_at"] == snapshot["generated_at"]


def test_paper_state_reset_marker_clears_prior_positions(tmp_path) -> None:
    cfg = _config()
    output = tmp_path / "paper-reset.jsonl"
    snapshot, state = apply_weather_paper_decisions(cfg, _audit(cfg), run_id="run-1", iteration=1)
    append_weather_paper_jsonl(
        output,
        {
            "type": "weather_paper_trade_snapshot",
            "run_id": "run-1",
            "iteration": 1,
            "snapshot": snapshot,
            "paper_state": state,
        },
    )
    append_weather_paper_jsonl(
        output,
        {
            "type": "weather_paper_state_reset",
            "run_id": "run-2",
            "series_ticker": "KXHIGHNY",
            "created_at": "2026-04-24T13:00:00+00:00",
            "reason": "test_reset",
        },
    )

    resumed_state = load_weather_paper_state(output)
    status = build_weather_paper_status(output, series_ticker="KXHIGHNY")

    assert resumed_state["positions"] == {}
    assert resumed_state["orders"] == []
    assert resumed_state["fills"] == []
    assert status["summary"]["active_position_count"] == 0
    assert status["last_reset_at"] == "2026-04-24T13:00:00+00:00"


def test_paper_status_reports_latest_blockers(tmp_path) -> None:
    cfg = _config()
    output = tmp_path / "paper-status.jsonl"
    blocked_rank = _rank_report(
        blockers=[
            "nws_enhancement_not_oos_validated",
            "live_preview_command_never_places_orders",
            "ladder_rank_command_never_places_orders",
        ]
    )
    snapshot, state = apply_weather_paper_decisions(cfg, _audit(cfg, blocked_rank), run_id="run-1", iteration=1)
    append_weather_paper_jsonl(
        output,
        {
            "type": "weather_paper_trade_snapshot",
            "run_id": "run-1",
            "iteration": 1,
            "snapshot": snapshot,
            "paper_state": state,
        },
    )

    status = build_weather_paper_status(output, series_ticker="KXHIGHNY")

    assert status["why_no_trade_counts"]["decision_blocked"] == 1
    assert status["why_no_trade_blocker_counts"]["nws_enhancement_not_oos_validated"] == 1
    assert "active=0" in render_weather_paper_status(status)
