from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..config import AppConfig
from ..domain import Action
from ..utils import ensure_dir, parse_datetime, stable_json_dumps, to_decimal

ZERO = Decimal("0")
ONE_HUNDRED = Decimal("100")


def apply_weather_paper_decisions(
    config: AppConfig,
    audit_report: dict[str, Any],
    state: dict[str, Any] | None = None,
    *,
    run_id: str,
    iteration: int,
    as_of_utc: datetime | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    now = as_of_utc or parse_datetime(audit_report.get("generated_at")) or datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    state = _normalize_state(state)
    positions = state["positions"]
    orders: list[dict[str, Any]] = []
    fills: list[dict[str, Any]] = []
    decisions_by_ticker = {decision["ticker"]: decision for decision in audit_report.get("decisions") or []}
    flattened: list[dict[str, Any]] = []
    opened: list[dict[str, Any]] = []
    held: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    kill_switch_reasons = _kill_switch_reasons(config, audit_report)
    daily_loss_blocked = _realized_pnl_cents(state) <= -Decimal(config.risk.max_daily_loss_cents)

    for ticker, position in list(positions.items()):
        decision = decisions_by_ticker.get(ticker)
        flatten_reason = _flatten_reason(decision, position, kill_switch_reasons, daily_loss_blocked)
        if flatten_reason is None:
            mark_price = _mark_price(decision, position["side"]) if decision else to_decimal(position.get("last_mark_price_dollars"))
            _mark_position(position, mark_price, now)
            held.append(_position_public(position))
            continue
        exit_price = _exit_price(decision, position["side"]) if decision else to_decimal(position.get("last_mark_price_dollars"))
        if exit_price is None:
            skipped.append({"ticker": ticker, "reason": f"flatten_blocked:{flatten_reason}:missing_exit_price"})
            continue
        order, fill = _paper_order_and_fill(
            run_id=run_id,
            iteration=iteration,
            now=now,
            decision=decision or {"ticker": ticker, "event_ticker": position.get("event_ticker")},
            side=position["side"],
            action=Action.SELL.value,
            count_fp=position["count_fp"],
            price=exit_price,
            reason=flatten_reason,
        )
        orders.append(order)
        fills.append(fill)
        realized = (exit_price - position["average_price_dollars"]) * position["count_fp"]
        state["realized_pnl_dollars"] += realized
        closed = _position_public(position)
        closed.update(
            {
                "exit_price_dollars": str(exit_price),
                "realized_pnl_dollars": str(realized.quantize(Decimal("0.0001"))),
                "flatten_reason": flatten_reason,
            }
        )
        flattened.append(closed)
        positions.pop(ticker)

    daily_loss_blocked = _realized_pnl_cents(state) <= -Decimal(config.risk.max_daily_loss_cents)

    for decision in audit_report.get("decisions") or []:
        ticker = decision["ticker"]
        if ticker in positions:
            continue
        if decision.get("final_decision") != "paper_trade":
            skipped.append({"ticker": ticker, "reason": "decision_blocked", "blockers": decision.get("all_blockers") or []})
            continue
        entry_blockers = _entry_blockers(config, state, positions, decision, daily_loss_blocked, kill_switch_reasons)
        if entry_blockers:
            skipped.append({"ticker": ticker, "reason": "entry_blocked", "blockers": entry_blockers})
            continue
        intent = decision.get("hypothetical_order_intent") or {}
        side = intent.get("side") or decision.get("market", {}).get("best_side")
        price = to_decimal(intent.get("price_dollars"))
        count = to_decimal(intent.get("count_fp"))
        if not side or price is None or count is None or count <= ZERO:
            skipped.append({"ticker": ticker, "reason": "missing_valid_paper_order_intent"})
            continue
        order, fill = _paper_order_and_fill(
            run_id=run_id,
            iteration=iteration,
            now=now,
            decision=decision,
            side=side,
            action=Action.BUY.value,
            count_fp=count,
            price=price,
            reason="paper_trade_entry",
        )
        orders.append(order)
        fills.append(fill)
        mark_price = _mark_price(decision, side) or price
        position = {
            "ticker": ticker,
            "event_ticker": decision.get("event_ticker"),
            "target_date": decision.get("target_date"),
            "side": side,
            "count_fp": count,
            "average_price_dollars": price,
            "position_cost_dollars": price * count,
            "opened_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "last_mark_price_dollars": mark_price,
            "unrealized_pnl_dollars": (mark_price - price) * count,
            "source_decision": decision,
        }
        positions[ticker] = position
        opened.append(_position_public(position))

    for position in positions.values():
        decision = decisions_by_ticker.get(position["ticker"])
        mark_price = _mark_price(decision, position["side"]) if decision else to_decimal(position.get("last_mark_price_dollars"))
        _mark_position(position, mark_price, now)

    state["orders"].extend(orders)
    state["fills"].extend(fills)
    state["last_updated_at"] = now.isoformat()
    active_positions = [_position_public(position) for position in positions.values()]
    unrealized = sum((position["unrealized_pnl_dollars"] for position in positions.values()), ZERO)
    total = state["realized_pnl_dollars"] + unrealized
    snapshot = {
        "type": "weather_paper_trade_snapshot",
        "run_id": run_id,
        "iteration": iteration,
        "generated_at": now.isoformat(),
        "series_ticker": audit_report.get("series_ticker"),
        "trade_mode": "paper_trading_no_real_orders",
        "source_trade_mode": audit_report.get("trade_mode"),
        "decision_counts": audit_report.get("decision_counts") or {},
        "paper_orders": orders,
        "paper_fills": fills,
        "opened_positions": opened,
        "flattened_positions": flattened,
        "held_positions": held,
        "skipped_decisions": skipped,
        "active_positions": active_positions,
        "summary": {
            "orders_created": len(orders),
            "fills_created": len(fills),
            "entries_opened": len(opened),
            "positions_flattened": len(flattened),
            "positions_held": len(held),
            "decisions_skipped": len(skipped),
            "active_position_count": len(active_positions),
            "realized_pnl_dollars": str(state["realized_pnl_dollars"].quantize(Decimal("0.0001"))),
            "unrealized_pnl_dollars": str(unrealized.quantize(Decimal("0.0001"))),
            "total_pnl_dollars": str(total.quantize(Decimal("0.0001"))),
            "notional_cents": str(_total_notional_cents(positions).quantize(Decimal("0.0001"))),
            "daily_loss_blocked": daily_loss_blocked,
            "kill_switch_reasons": kill_switch_reasons,
            "real_orders_placed": 0,
        },
    }
    return snapshot, _serialize_state(state)


def append_weather_paper_jsonl(path: Path, row: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(stable_json_dumps(row))
        handle.write("\n")


def load_weather_paper_state(path: Path) -> dict[str, Any]:
    return _load_weather_paper_journal(path)["state"]


def build_weather_paper_status(path: Path, *, series_ticker: str | None = None) -> dict[str, Any]:
    journal = _load_weather_paper_journal(path)
    state = _normalize_state(journal["state"])
    positions = [_position_public(position, include_source=True) for position in state["positions"].values()]
    unrealized = sum((position["unrealized_pnl_dollars"] for position in state["positions"].values()), ZERO)
    total = state["realized_pnl_dollars"] + unrealized
    last_snapshot = journal.get("last_snapshot") or {}
    skipped = last_snapshot.get("skipped_decisions") or []
    skip_counts = Counter()
    blocker_counts = Counter()
    for item in skipped:
        skip_counts.update([item.get("reason") or "unknown"])
        blocker_counts.update(item.get("blockers") or [])
    return {
        "type": "weather_paper_status",
        "series_ticker": series_ticker or last_snapshot.get("series_ticker"),
        "output_jsonl": str(path),
        "journal_exists": path.exists(),
        "journal_rows_loaded": journal["rows_loaded"],
        "journal_rows_ignored": journal["rows_ignored"],
        "last_reset_at": journal.get("last_reset_at"),
        "last_snapshot_at": last_snapshot.get("generated_at"),
        "last_error": journal.get("last_error"),
        "active_positions": positions,
        "last_skipped_decisions": skipped[:10],
        "why_no_trade_counts": dict(skip_counts.most_common()),
        "why_no_trade_blocker_counts": dict(blocker_counts.most_common()),
        "last_decision_counts": last_snapshot.get("decision_counts") or {},
        "summary": {
            "active_position_count": len(positions),
            "orders_count": len(state["orders"]),
            "fills_count": len(state["fills"]),
            "realized_pnl_dollars": str(state["realized_pnl_dollars"].quantize(Decimal("0.0001"))),
            "unrealized_pnl_dollars": str(unrealized.quantize(Decimal("0.0001"))),
            "total_pnl_dollars": str(total.quantize(Decimal("0.0001"))),
            "notional_cents": str(_total_notional_cents(state["positions"]).quantize(Decimal("0.0001"))),
            "last_updated_at": state.get("last_updated_at"),
        },
    }


def render_weather_paper_summary(snapshot: dict[str, Any]) -> str:
    summary = snapshot["summary"]
    skipped = snapshot.get("skipped_decisions") or []
    top_skip = skipped[0]["reason"] if skipped else "none"
    return (
        f"{snapshot.get('generated_at')} iter={snapshot.get('iteration')} "
        f"paper_orders={summary.get('orders_created')} fills={summary.get('fills_created')} "
        f"opened={summary.get('entries_opened')} flattened={summary.get('positions_flattened')} "
        f"active={summary.get('active_position_count')} skipped={summary.get('decisions_skipped')} "
        f"pnl={summary.get('total_pnl_dollars')} top_skip={top_skip}"
    )


def render_weather_paper_status(status: dict[str, Any]) -> str:
    summary = status["summary"]
    blockers = status.get("why_no_trade_blocker_counts") or {}
    leading_blockers = ", ".join(f"{key}={value}" for key, value in list(blockers.items())[:4]) or "none"
    return (
        f"paper_status series={status.get('series_ticker')} "
        f"active={summary.get('active_position_count')} orders={summary.get('orders_count')} "
        f"fills={summary.get('fills_count')} pnl={summary.get('total_pnl_dollars')} "
        f"last={summary.get('last_updated_at') or status.get('last_snapshot_at')} "
        f"blockers=[{leading_blockers}]"
    )


def _load_weather_paper_journal(path: Path) -> dict[str, Any]:
    state = _normalize_state(None)
    last_snapshot = None
    last_error = None
    last_reset_at = None
    rows_loaded = 0
    rows_ignored = 0
    if not path.exists():
        return {
            "state": _serialize_state(state),
            "last_snapshot": None,
            "last_error": None,
            "last_reset_at": None,
            "rows_loaded": 0,
            "rows_ignored": 0,
        }

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                rows_ignored += 1
                continue
            row_type = row.get("type")
            if row_type == "weather_paper_state_reset":
                state = _normalize_state(None)
                last_snapshot = None
                last_error = None
                last_reset_at = row.get("created_at") or row.get("reset_at")
                rows_loaded += 1
                continue
            if row_type == "weather_paper_trade_error":
                last_error = row
                rows_loaded += 1
                continue
            if row_type != "weather_paper_trade_snapshot":
                rows_ignored += 1
                continue
            snapshot = row.get("snapshot") or row
            row_state = row.get("paper_state") or snapshot.get("paper_state")
            if row_state:
                state = _normalize_state(row_state)
            else:
                state = _state_from_legacy_snapshot(state, snapshot)
            last_snapshot = snapshot
            last_error = None
            rows_loaded += 1

    return {
        "state": _serialize_state(state),
        "last_snapshot": last_snapshot,
        "last_error": last_error,
        "last_reset_at": last_reset_at,
        "rows_loaded": rows_loaded,
        "rows_ignored": rows_ignored,
    }


def _state_from_legacy_snapshot(state: dict[str, Any], snapshot: dict[str, Any]) -> dict[str, Any]:
    state = _normalize_state(state)
    positions = {
        position["ticker"]: dict(position)
        for position in snapshot.get("active_positions") or []
        if position.get("ticker")
    }
    state["positions"] = _normalize_state({"positions": positions})["positions"]
    state["orders"].extend(snapshot.get("paper_orders") or [])
    state["fills"].extend(snapshot.get("paper_fills") or [])
    summary = snapshot.get("summary") or {}
    state["realized_pnl_dollars"] = to_decimal(summary.get("realized_pnl_dollars"), state["realized_pnl_dollars"]) or ZERO
    state["last_updated_at"] = snapshot.get("generated_at") or state.get("last_updated_at")
    return state


def _normalize_state(state: dict[str, Any] | None) -> dict[str, Any]:
    state = dict(state or {})
    positions = {}
    for ticker, raw in (state.get("positions") or {}).items():
        position = dict(raw)
        position["count_fp"] = to_decimal(position.get("count_fp"), ZERO) or ZERO
        position["average_price_dollars"] = to_decimal(position.get("average_price_dollars"), ZERO) or ZERO
        position["position_cost_dollars"] = to_decimal(position.get("position_cost_dollars"), ZERO) or ZERO
        position["last_mark_price_dollars"] = to_decimal(position.get("last_mark_price_dollars"), position["average_price_dollars"]) or position["average_price_dollars"]
        position["unrealized_pnl_dollars"] = to_decimal(position.get("unrealized_pnl_dollars"), ZERO) or ZERO
        positions[ticker] = position
    return {
        "positions": positions,
        "orders": list(state.get("orders") or []),
        "fills": list(state.get("fills") or []),
        "realized_pnl_dollars": to_decimal(state.get("realized_pnl_dollars"), ZERO) or ZERO,
        "last_updated_at": state.get("last_updated_at"),
    }


def _serialize_state(state: dict[str, Any]) -> dict[str, Any]:
    positions = {
        ticker: _position_public(position, include_source=True)
        for ticker, position in state["positions"].items()
    }
    return {
        "positions": positions,
        "orders": state["orders"],
        "fills": state["fills"],
        "realized_pnl_dollars": str(state["realized_pnl_dollars"].quantize(Decimal("0.0001"))),
        "last_updated_at": state.get("last_updated_at"),
    }


def _flatten_reason(
    decision: dict[str, Any] | None,
    position: dict[str, Any],
    kill_switch_reasons: list[str],
    daily_loss_blocked: bool,
) -> str | None:
    if kill_switch_reasons:
        return "kill_switch"
    if daily_loss_blocked:
        return "daily_loss_limit"
    if decision is None:
        return "missing_decision_for_open_position"
    freshness = decision.get("execution", {}).get("data_freshness") or {}
    if freshness.get("stale_orderbook") or freshness.get("missing_orderbook_timestamp"):
        return "stale_data"
    edge = to_decimal(decision.get("edge", {}).get("net_edge_cents_after_fee_spread_slippage"))
    if edge is None or edge <= ZERO:
        return "edge_disappeared"
    best_side = decision.get("market", {}).get("best_side")
    if best_side and best_side != position.get("side"):
        return "side_changed"
    if decision.get("final_decision") != "paper_trade":
        return "decision_blocked"
    return None


def _entry_blockers(
    config: AppConfig,
    state: dict[str, Any],
    positions: dict[str, dict[str, Any]],
    decision: dict[str, Any],
    daily_loss_blocked: bool,
    kill_switch_reasons: list[str],
) -> list[str]:
    blockers = list(kill_switch_reasons)
    if daily_loss_blocked:
        blockers.append("daily_loss_limit")
    intent = decision.get("hypothetical_order_intent") or {}
    side = intent.get("side") or decision.get("market", {}).get("best_side")
    count = to_decimal(intent.get("count_fp"), ZERO) or ZERO
    price = to_decimal(intent.get("price_dollars"), ZERO) or ZERO
    if not side:
        blockers.append("missing_side")
    if count <= ZERO:
        blockers.append("zero_order_size")
    if count > config.risk.max_order_contracts:
        blockers.append("max_order_contracts")
    if count > config.risk.max_position_per_market:
        blockers.append("max_position_per_market")
    if len(positions) >= config.risk.max_concurrent_markets:
        blockers.append("max_concurrent_markets")
    projected_notional = _total_notional_cents(positions) + (price * count * ONE_HUNDRED)
    if projected_notional > Decimal(config.risk.max_total_notional_cents):
        blockers.append("max_total_notional")
    event_ticker = decision.get("event_ticker")
    event_notional = sum(
        position["position_cost_dollars"] * ONE_HUNDRED
        for position in positions.values()
        if position.get("event_ticker") == event_ticker
    )
    if event_notional + (price * count * ONE_HUNDRED) > Decimal(config.risk.max_total_notional_cents):
        blockers.append("max_event_notional")
    return list(dict.fromkeys(blockers))


def _paper_order_and_fill(
    *,
    run_id: str,
    iteration: int,
    now: datetime,
    decision: dict[str, Any],
    side: str,
    action: str,
    count_fp: Decimal,
    price: Decimal,
    reason: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    order_id = f"paper-order-{uuid4().hex[:12]}"
    fill_id = f"paper-fill-{uuid4().hex[:12]}"
    ticker = decision["ticker"]
    order = {
        "order_id": order_id,
        "run_id": run_id,
        "iteration": iteration,
        "ticker": ticker,
        "event_ticker": decision.get("event_ticker"),
        "side": side,
        "action": action,
        "status": "filled",
        "count_fp": str(count_fp),
        "price_dollars": str(price),
        "post_only": True,
        "created_at": now.isoformat(),
        "reason": reason,
        "real_order": False,
    }
    fill = {
        "fill_id": fill_id,
        "order_id": order_id,
        "run_id": run_id,
        "iteration": iteration,
        "ticker": ticker,
        "event_ticker": decision.get("event_ticker"),
        "side": side,
        "action": action,
        "count_fp": str(count_fp),
        "price_dollars": str(price),
        "fee_dollars": "0",
        "filled_at": now.isoformat(),
        "fill_model": "paper_fill_at_passive_limit",
        "real_fill": False,
    }
    return order, fill


def _mark_position(position: dict[str, Any], mark_price: Decimal | None, now: datetime) -> None:
    mark_price = mark_price if mark_price is not None else position["last_mark_price_dollars"]
    position["last_mark_price_dollars"] = mark_price
    position["unrealized_pnl_dollars"] = (mark_price - position["average_price_dollars"]) * position["count_fp"]
    position["updated_at"] = now.isoformat()


def _mark_price(decision: dict[str, Any] | None, side: str) -> Decimal | None:
    if decision is None:
        return None
    market = decision.get("market") or {}
    bid = to_decimal(market.get(f"{side}_bid_dollars"))
    ask = to_decimal(market.get(f"{side}_ask_dollars"))
    if bid is not None and ask is not None:
        return ((bid + ask) / Decimal("2")).quantize(Decimal("0.0001"))
    return bid or ask


def _exit_price(decision: dict[str, Any] | None, side: str) -> Decimal | None:
    if decision is None:
        return None
    return to_decimal((decision.get("market") or {}).get(f"{side}_bid_dollars"))


def _position_public(position: dict[str, Any], *, include_source: bool = False) -> dict[str, Any]:
    output = {
        "ticker": position["ticker"],
        "event_ticker": position.get("event_ticker"),
        "target_date": position.get("target_date"),
        "side": position["side"],
        "count_fp": str(position["count_fp"]),
        "average_price_dollars": str(position["average_price_dollars"]),
        "position_cost_dollars": str(position["position_cost_dollars"].quantize(Decimal("0.0001"))),
        "last_mark_price_dollars": str(position["last_mark_price_dollars"]),
        "unrealized_pnl_dollars": str(position["unrealized_pnl_dollars"].quantize(Decimal("0.0001"))),
        "opened_at": position.get("opened_at"),
        "updated_at": position.get("updated_at"),
    }
    if include_source:
        output["source_decision"] = position.get("source_decision")
    return output


def _realized_pnl_cents(state: dict[str, Any]) -> Decimal:
    return state["realized_pnl_dollars"] * ONE_HUNDRED


def _total_notional_cents(positions: dict[str, dict[str, Any]]) -> Decimal:
    return sum((position["position_cost_dollars"] * ONE_HUNDRED for position in positions.values()), ZERO)


def _kill_switch_reasons(config: AppConfig, audit_report: dict[str, Any]) -> list[str]:
    reasons = []
    if config.risk.kill_switch:
        reasons.append("risk_kill_switch_enabled")
    if config.ops.kill_switch.enabled and config.ops.kill_switch.file_path.exists():
        reasons.append("file_kill_switch_triggered")
    for blocker in audit_report.get("global_trade_blockers") or []:
        if "kill_switch" in blocker and blocker not in reasons:
            reasons.append(blocker)
    return reasons
