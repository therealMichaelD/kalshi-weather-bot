from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from ..config import AppConfig
from ..domain import Action
from ..utils import parse_datetime, to_decimal

MODEL_BLOCKER_PREFIXES = (
    "nws_enhancement_not_oos_validated",
    "fair_value_unavailable:",
    "nws_features_unavailable:",
    "ladder_fair_value_issue:",
)
MARKET_BLOCKERS = {
    "volume_below_minimum",
    "open_interest_below_minimum",
    "spread_too_wide",
    "missing_spread",
    "market_not_open",
    "too_close_to_settlement",
    "too_far_from_settlement",
    "no_positive_edge_after_fee_spread",
    "no_positive_ladder_edge_after_fee_spread_slippage",
    "passive_limit_price_unavailable",
    "missing_orderbook_depth",
    "best_side_ask_depth_below_default_order_size",
    "passive_queue_ahead_above_threshold",
}
LADDER_BLOCKER_PREFIXES = (
    "ladder_not_complete:",
    "ladder_market_arbitrage:",
)
REPORT_ONLY_BLOCKERS = {
    "live_preview_command_never_places_orders",
    "ladder_rank_command_never_places_orders",
}
UNPROVEN_EDGE_REASON = "fractional_kelly_disabled_until_oos_edge_is_proven"


def build_weather_decision_audit_report(
    config: AppConfig,
    rank_report: dict[str, Any],
    *,
    max_decisions: int | None = None,
    as_of_utc: datetime | None = None,
) -> dict[str, Any]:
    generated_at = as_of_utc or parse_datetime(rank_report.get("generated_at")) or datetime.now(UTC)
    if generated_at.tzinfo is None:
        generated_at = generated_at.replace(tzinfo=UTC)
    contracts_by_ticker, ladders_by_ticker = _index_rank_report(rank_report)
    opportunities = rank_report.get("opportunities") or []
    if max_decisions is None:
        max_decisions = config.universe.max_markets
    selected = opportunities[:max_decisions]
    decisions = [
        _decision_for_opportunity(
            config,
            opportunity,
            contracts_by_ticker.get(opportunity["ticker"], {}),
            ladders_by_ticker.get(opportunity["ticker"], {}),
            generated_at,
        )
        for opportunity in selected
    ]
    decision_counts: dict[str, int] = {}
    for decision in decisions:
        decision_counts[decision["final_decision"]] = decision_counts.get(decision["final_decision"], 0) + 1
    return {
        "series_ticker": rank_report.get("series_ticker"),
        "generated_at": generated_at.isoformat(),
        "trade_mode": "decision_audit_no_orders",
        "source_trade_mode": rank_report.get("trade_mode"),
        "markets_scanned": rank_report.get("markets_scanned"),
        "ladders_scanned": rank_report.get("ladders_scanned"),
        "opportunities_considered": len(selected),
        "decision_counts": decision_counts,
        "global_trade_blockers": _global_blockers(config, rank_report),
        "sizing_policy": _sizing_policy(config),
        "decisions": decisions,
    }


def _decision_for_opportunity(
    config: AppConfig,
    opportunity: dict[str, Any],
    contract: dict[str, Any],
    ladder: dict[str, Any],
    generated_at: datetime,
) -> dict[str, Any]:
    blockers = list(dict.fromkeys(contract.get("blockers") or opportunity.get("blockers") or []))
    model_blockers = _matching_blockers(blockers, MODEL_BLOCKER_PREFIXES)
    market_blockers = [blocker for blocker in blockers if blocker in MARKET_BLOCKERS]
    ladder_blockers = _matching_blockers(blockers, LADDER_BLOCKER_PREFIXES)
    data_freshness = _data_freshness(config, contract, generated_at)
    risk = _risk_context(config, contract)
    risk_blockers = list(risk["blockers"])
    if data_freshness["stale_orderbook"]:
        risk_blockers.append("stale_orderbook")
    if data_freshness["missing_orderbook_timestamp"]:
        risk_blockers.append("missing_orderbook_timestamp")
    kill_switch_blockers = _kill_switch_blockers(config)
    if kill_switch_blockers:
        final_decision = "kill_switch"
    elif model_blockers or market_blockers or ladder_blockers or risk_blockers:
        final_decision = "blocked"
    else:
        final_decision = "paper_trade"

    side = contract.get("best_side") or opportunity.get("best_side")
    passive_price = contract.get("passive_limit_price_dollars") or opportunity.get("passive_limit_price_dollars")
    count_fp = risk["approved_count_fp"] if final_decision == "paper_trade" else "0"
    order_intent = None
    if side and passive_price:
        order_intent = {
            "ticker": opportunity["ticker"],
            "side": side,
            "action": Action.BUY.value,
            "count_fp": count_fp,
            "price_dollars": passive_price,
            "post_only": True,
            "reduce_only": False,
            "time_in_force": config.execution.time_in_force,
            "client_order_id": None,
            "reason": "decision_audit_paper_only",
        }

    return {
        "ticker": opportunity["ticker"],
        "event_ticker": opportunity.get("event_ticker"),
        "target_date": opportunity.get("target_date"),
        "final_decision": final_decision,
        "should_place_order": False,
        "order_mode": "paper_only_no_orders",
        "model": {
            "rank_fair_yes_probability": contract.get("rank_fair_yes_probability"),
            "raw_fair_yes_probability": contract.get("raw_fair_yes_probability"),
            "nws_feature_status": contract.get("nws_feature_status"),
            "nws_prediction_status": contract.get("nws_prediction_status"),
            "nws_forecast_high_f": contract.get("nws_forecast_high_f"),
            "nws_modeled_forecast_high_f": contract.get("nws_modeled_forecast_high_f"),
            "nws_current_temp_f": contract.get("nws_current_temp_f"),
            "blockers": model_blockers,
        },
        "market": {
            "best_side": side,
            "yes_bid_dollars": contract.get("market_yes_bid_dollars"),
            "yes_ask_dollars": contract.get("market_yes_ask_dollars"),
            "no_bid_dollars": contract.get("market_no_bid_dollars"),
            "no_ask_dollars": contract.get("market_no_ask_dollars"),
            "spread_cents": contract.get("spread_cents"),
            "volume_fp": contract.get("volume_fp"),
            "open_interest_fp": contract.get("open_interest_fp"),
            "blockers": market_blockers,
        },
        "edge": {
            "net_edge_cents_after_fee_spread_slippage": contract.get("net_edge_cents_after_costs") or opportunity.get("net_edge_cents_after_costs"),
            "yes_edge_cents_after_costs": contract.get("yes_edge_cents_after_costs"),
            "no_edge_cents_after_costs": contract.get("no_edge_cents_after_costs"),
            "estimated_fee_cents": contract.get("estimated_fee_cents"),
            "assumed_slippage_cents": contract.get("assumed_slippage_cents"),
        },
        "execution": {
            "passive_limit_price_dollars": passive_price,
            "passive_price_action": contract.get("passive_price_action"),
            "queue_ahead_fp": contract.get("queue_ahead_fp") or opportunity.get("queue_ahead_fp"),
            "best_side_ask_depth_fp": contract.get("best_side_ask_depth_fp"),
            "orderbook_updated_at": contract.get("orderbook_updated_at"),
            "data_freshness": data_freshness,
        },
        "ladder": {
            "coverage_status": ladder.get("coverage_status") or opportunity.get("coverage_status"),
            "normalization_applied": ladder.get("normalization_applied"),
            "raw_fair_probability_sum": ladder.get("raw_fair_probability_sum"),
            "no_arbitrage": ladder.get("no_arbitrage"),
            "issues": ladder.get("issues") or [],
            "blockers": ladder_blockers,
        },
        "risk": {
            **risk,
            "blockers": list(dict.fromkeys(risk_blockers + kill_switch_blockers)),
        },
        "hypothetical_order_intent": order_intent,
        "all_blockers": list(dict.fromkeys(model_blockers + market_blockers + ladder_blockers + risk_blockers + kill_switch_blockers)),
        "report_only_blockers": [blocker for blocker in blockers if blocker in REPORT_ONLY_BLOCKERS],
    }


def _index_rank_report(rank_report: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    contracts_by_ticker: dict[str, dict[str, Any]] = {}
    ladders_by_ticker: dict[str, dict[str, Any]] = {}
    for ladder in rank_report.get("ladders") or []:
        for contract in ladder.get("contracts") or []:
            ticker = contract["ticker"]
            contracts_by_ticker[ticker] = contract
            ladders_by_ticker[ticker] = ladder
    return contracts_by_ticker, ladders_by_ticker


def _data_freshness(config: AppConfig, contract: dict[str, Any], generated_at: datetime) -> dict[str, Any]:
    updated_at = parse_datetime(contract.get("orderbook_updated_at"))
    age_seconds = max(0, int((generated_at - updated_at).total_seconds())) if updated_at else None
    stale = age_seconds is not None and age_seconds > config.execution.stale_data_seconds
    return {
        "orderbook_age_seconds": age_seconds,
        "stale_after_seconds": config.execution.stale_data_seconds,
        "stale_orderbook": stale,
        "missing_orderbook_timestamp": updated_at is None,
    }


def _risk_context(config: AppConfig, contract: dict[str, Any]) -> dict[str, Any]:
    approved_count = min(config.execution.default_order_size, config.execution.max_order_size, config.risk.max_order_contracts)
    passive_price = to_decimal(contract.get("passive_limit_price_dollars"), Decimal("0")) or Decimal("0")
    fixed_risk_notional_cents = (passive_price * approved_count * Decimal("100")).quantize(Decimal("0.0001"))
    blockers = []
    if approved_count <= 0:
        blockers.append("zero_approved_size")
    if fixed_risk_notional_cents > Decimal(config.risk.max_total_notional_cents):
        blockers.append("notional_limit")
    return {
        "sizing_method": "small_fixed_size",
        "approved_count_fp": str(approved_count),
        "fixed_risk_notional_cents": str(fixed_risk_notional_cents),
        "max_order_contracts": str(config.risk.max_order_contracts),
        "max_position_per_market": str(config.risk.max_position_per_market),
        "max_total_notional_cents": config.risk.max_total_notional_cents,
        "fractional_kelly": {
            "enabled": False,
            "reason": UNPROVEN_EDGE_REASON,
        },
        "blockers": blockers,
    }


def _sizing_policy(config: AppConfig) -> dict[str, Any]:
    approved_count = min(config.execution.default_order_size, config.execution.max_order_size, config.risk.max_order_contracts)
    return {
        "initial_method": "small_fixed_size",
        "default_order_size_fp": str(config.execution.default_order_size),
        "approved_order_size_fp": str(approved_count),
        "max_order_contracts": str(config.risk.max_order_contracts),
        "fractional_kelly_enabled": False,
        "fractional_kelly_disabled_reason": UNPROVEN_EDGE_REASON,
    }


def _kill_switch_blockers(config: AppConfig) -> list[str]:
    blockers = []
    if config.risk.kill_switch:
        blockers.append("risk_kill_switch_enabled")
    if config.ops.kill_switch.enabled and config.ops.kill_switch.file_path.exists():
        blockers.append("file_kill_switch_triggered")
    return blockers


def _global_blockers(config: AppConfig, rank_report: dict[str, Any]) -> list[str]:
    return list(dict.fromkeys((rank_report.get("global_trade_blockers") or []) + _kill_switch_blockers(config) + ["decision_audit_command_never_places_orders"]))


def _matching_blockers(blockers: list[str], prefixes: tuple[str, ...]) -> list[str]:
    return [blocker for blocker in blockers if any(blocker.startswith(prefix) for prefix in prefixes)]
