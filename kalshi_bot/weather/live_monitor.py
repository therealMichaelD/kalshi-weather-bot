from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from ..config import AppConfig
from ..utils import ensure_dir, parse_datetime, stable_json_dumps, to_decimal


def build_weather_monitor_snapshot(
    report: dict[str, Any],
    *,
    config: AppConfig,
    iteration: int,
    previous_metrics: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    generated_at = parse_datetime(report.get("generated_at")) or datetime.now(UTC)
    contracts = _contracts(report)
    opportunities = report.get("opportunities") or []
    current_metrics = _contract_metrics(contracts, generated_at=generated_at)
    blocker_counts = Counter()
    for contract in contracts:
        blocker_counts.update(contract.get("blockers") or [])
    ladder_issue_counts = Counter()
    for ladder in report.get("ladders") or []:
        ladder_issue_counts.update(ladder.get("issues") or [])

    top_opportunities = [
        _opportunity_summary(opportunity, current_metrics, previous_metrics or {}, generated_at, config=config)
        for opportunity in opportunities[:5]
    ]
    edge_changes = _largest_edge_changes(current_metrics, previous_metrics or {})
    stale_count = sum(
        1
        for metric in current_metrics.values()
        if metric.get("orderbook_age_seconds") is not None
        and metric["orderbook_age_seconds"] > config.execution.stale_data_seconds
    )
    missing_depth_count = sum(1 for metric in current_metrics.values() if metric.get("best_side_ask_depth_fp") is None)
    positive_edge_count = sum(
        1
        for metric in current_metrics.values()
        if metric.get("edge_cents") is not None and metric["edge_cents"] > Decimal("0")
    )
    blocked_positive_edge_count = sum(
        1
        for contract in contracts
        if (to_decimal(contract.get("net_edge_cents_after_costs")) or Decimal("-9999")) > Decimal("0")
        and contract.get("blockers")
    )
    snapshot = {
        "iteration": iteration,
        "generated_at": generated_at.isoformat(),
        "series_ticker": report.get("series_ticker"),
        "trade_mode": report.get("trade_mode"),
        "markets_scanned": report.get("markets_scanned"),
        "ladders_scanned": report.get("ladders_scanned"),
        "ladders_returned": report.get("ladders_returned"),
        "opportunities_returned": report.get("opportunities_returned"),
        "contracts_ranked": len(contracts),
        "positive_edge_contracts": positive_edge_count,
        "blocked_positive_edge_contracts": blocked_positive_edge_count,
        "stale_orderbook_contracts": stale_count,
        "missing_depth_contracts": missing_depth_count,
        "why_no_trade_counts": dict(blocker_counts.most_common()),
        "ladder_issue_counts": dict(ladder_issue_counts.most_common()),
        "top_blocked_opportunities": top_opportunities,
        "largest_edge_changes": edge_changes,
        "global_trade_blockers": report.get("global_trade_blockers") or [],
        "should_trade_count": sum(1 for contract in contracts if contract.get("should_trade") is True),
    }
    return snapshot, current_metrics


def append_weather_monitor_jsonl(path: Path, row: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(stable_json_dumps(row))
        handle.write("\n")


def render_weather_monitor_summary(snapshot: dict[str, Any]) -> str:
    top = snapshot.get("top_blocked_opportunities") or []
    best = top[0] if top else {}
    blockers = snapshot.get("why_no_trade_counts") or {}
    leading_blockers = ", ".join(f"{key}={value}" for key, value in list(blockers.items())[:4]) or "none"
    best_text = "none"
    if best:
        best_text = (
            f"{best.get('ticker')} {best.get('best_side')} "
            f"edge={best.get('net_edge_cents_after_costs')}c "
            f"spread={best.get('spread_cents')}c "
            f"depth={best.get('best_side_ask_depth_fp')} "
            f"queue={best.get('queue_ahead_fp')}"
        )
    return (
        f"{snapshot.get('generated_at')} iter={snapshot.get('iteration')} "
        f"markets={snapshot.get('markets_scanned')} ladders={snapshot.get('ladders_returned')} "
        f"positive_edge={snapshot.get('positive_edge_contracts')} "
        f"blocked_positive_edge={snapshot.get('blocked_positive_edge_contracts')} "
        f"stale_books={snapshot.get('stale_orderbook_contracts')} "
        f"missing_depth={snapshot.get('missing_depth_contracts')} "
        f"top={best_text} blockers=[{leading_blockers}]"
    )


def _contracts(report: dict[str, Any]) -> list[dict[str, Any]]:
    contracts = []
    for ladder in report.get("ladders") or []:
        contracts.extend(ladder.get("contracts") or [])
    return contracts


def _contract_metrics(contracts: list[dict[str, Any]], *, generated_at: datetime) -> dict[str, dict[str, Any]]:
    metrics = {}
    for contract in contracts:
        orderbook_updated_at = parse_datetime(contract.get("orderbook_updated_at"))
        edge = to_decimal(contract.get("net_edge_cents_after_costs"))
        spread = contract.get("spread_cents")
        depth = to_decimal(contract.get("best_side_ask_depth_fp"))
        queue = to_decimal(contract.get("queue_ahead_fp"))
        metrics[contract["ticker"]] = {
            "ticker": contract["ticker"],
            "edge_cents": edge,
            "spread_cents": spread,
            "best_side_ask_depth_fp": depth,
            "queue_ahead_fp": queue,
            "orderbook_updated_at": orderbook_updated_at.isoformat() if orderbook_updated_at else None,
            "orderbook_age_seconds": max(0, int((generated_at - orderbook_updated_at).total_seconds())) if orderbook_updated_at else None,
            "nws_feature_status": contract.get("nws_feature_status"),
            "nws_prediction_status": contract.get("nws_prediction_status"),
            "blockers": contract.get("blockers") or [],
        }
    return metrics


def _opportunity_summary(
    opportunity: dict[str, Any],
    current_metrics: dict[str, dict[str, Any]],
    previous_metrics: dict[str, dict[str, Any]],
    generated_at: datetime,
    *,
    config: AppConfig,
) -> dict[str, Any]:
    ticker = opportunity["ticker"]
    current = current_metrics.get(ticker, {})
    previous = previous_metrics.get(ticker, {})
    edge = current.get("edge_cents")
    previous_edge = previous.get("edge_cents")
    spread = current.get("spread_cents")
    previous_spread = previous.get("spread_cents")
    depth = current.get("best_side_ask_depth_fp")
    previous_depth = previous.get("best_side_ask_depth_fp")
    orderbook_updated_at = parse_datetime(current.get("orderbook_updated_at"))
    orderbook_age = max(0, int((generated_at - orderbook_updated_at).total_seconds())) if orderbook_updated_at else None
    blockers = opportunity.get("blockers") or []
    return {
        "ticker": ticker,
        "event_ticker": opportunity.get("event_ticker"),
        "target_date": opportunity.get("target_date"),
        "best_side": opportunity.get("best_side"),
        "net_edge_cents_after_costs": opportunity.get("net_edge_cents_after_costs"),
        "edge_delta_cents": _decimal_delta(edge, previous_edge),
        "spread_cents": spread,
        "spread_delta_cents": _numeric_delta(spread, previous_spread),
        "best_side_ask_depth_fp": str(depth) if depth is not None else None,
        "depth_delta_fp": _decimal_delta(depth, previous_depth),
        "queue_ahead_fp": str(current.get("queue_ahead_fp")) if current.get("queue_ahead_fp") is not None else None,
        "orderbook_age_seconds": orderbook_age,
        "orderbook_stale": orderbook_age is not None and orderbook_age > config.execution.stale_data_seconds,
        "nws_feature_status": current.get("nws_feature_status"),
        "nws_prediction_status": current.get("nws_prediction_status"),
        "blocker_count": len(blockers),
        "top_blockers": blockers[:6],
        "should_trade": False,
    }


def _largest_edge_changes(
    current_metrics: dict[str, dict[str, Any]],
    previous_metrics: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    changes = []
    for ticker, current in current_metrics.items():
        previous = previous_metrics.get(ticker)
        if not previous:
            continue
        edge = current.get("edge_cents")
        previous_edge = previous.get("edge_cents")
        if edge is None or previous_edge is None:
            continue
        delta = edge - previous_edge
        changes.append(
            {
                "ticker": ticker,
                "edge_cents": str(edge),
                "previous_edge_cents": str(previous_edge),
                "edge_delta_cents": str(delta.quantize(Decimal("0.0001"))),
                "spread_cents": current.get("spread_cents"),
                "previous_spread_cents": previous.get("spread_cents"),
                "nws_feature_status": current.get("nws_feature_status"),
                "blockers": current.get("blockers")[:6],
            }
        )
    changes.sort(key=lambda item: abs(to_decimal(item["edge_delta_cents"]) or Decimal("0")), reverse=True)
    return changes[:5]


def _decimal_delta(current: Decimal | None, previous: Decimal | None) -> str | None:
    if current is None or previous is None:
        return None
    return str((current - previous).quantize(Decimal("0.0001")))


def _numeric_delta(current: Any, previous: Any) -> Any:
    if current is None or previous is None:
        return None
    return current - previous
