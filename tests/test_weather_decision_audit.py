from __future__ import annotations

from kalshi_bot.config import AppConfig
from kalshi_bot.weather.decision_audit import build_weather_decision_audit_report


def _config(*, kill_switch: bool = False) -> AppConfig:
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
            "risk": {"kill_switch": kill_switch, "max_order_contracts": "3.00"},
        }
    )


def _rank_report(blockers: list[str] | None = None) -> dict:
    blockers = blockers or [
        "nws_enhancement_not_oos_validated",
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
        "market_yes_bid_dollars": "0.3000",
        "market_yes_ask_dollars": "0.3500",
        "market_no_bid_dollars": "0.6500",
        "market_no_ask_dollars": "0.7000",
        "spread_cents": 5,
        "volume_fp": "500.00",
        "open_interest_fp": "300.00",
        "orderbook_updated_at": "2026-04-24T11:59:45+00:00",
        "nws_feature_status": "ok",
        "nws_prediction_status": "ok",
        "nws_forecast_high_f": 64.0,
        "nws_modeled_forecast_high_f": 65.0,
        "nws_current_temp_f": 60.0,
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


def test_decision_audit_blocks_untrusted_model() -> None:
    report = build_weather_decision_audit_report(_config(), _rank_report())
    decision = report["decisions"][0]

    assert report["trade_mode"] == "decision_audit_no_orders"
    assert decision["final_decision"] == "blocked"
    assert decision["should_place_order"] is False
    assert "nws_enhancement_not_oos_validated" in decision["model"]["blockers"]
    assert decision["hypothetical_order_intent"]["count_fp"] == "0"


def test_decision_audit_can_emit_paper_trade_when_only_report_safety_blockers_remain() -> None:
    report = build_weather_decision_audit_report(
        _config(),
        _rank_report(blockers=["live_preview_command_never_places_orders", "ladder_rank_command_never_places_orders"]),
    )
    decision = report["decisions"][0]

    assert decision["final_decision"] == "paper_trade"
    assert decision["should_place_order"] is False
    assert decision["hypothetical_order_intent"]["side"] == "yes"
    assert decision["hypothetical_order_intent"]["price_dollars"] == "0.3100"
    assert decision["hypothetical_order_intent"]["count_fp"] == "2.00"
    assert decision["risk"]["fractional_kelly"]["enabled"] is False


def test_decision_audit_respects_kill_switch() -> None:
    report = build_weather_decision_audit_report(
        _config(kill_switch=True),
        _rank_report(blockers=["live_preview_command_never_places_orders", "ladder_rank_command_never_places_orders"]),
    )
    decision = report["decisions"][0]

    assert decision["final_decision"] == "kill_switch"
    assert "risk_kill_switch_enabled" in decision["risk"]["blockers"]
    assert "risk_kill_switch_enabled" in report["global_trade_blockers"]
