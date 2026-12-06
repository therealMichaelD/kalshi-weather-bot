from __future__ import annotations

import json
from collections import Counter, defaultdict, deque
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from ..storage.sqlite import SQLiteStore
from ..utils import ensure_dir, to_decimal
from .dataset import build_weather_training_dataset
from .validation import FINAL_MARKET_STATUSES

ZERO = Decimal("0")
ONE_HUNDRED = Decimal("100")
SETTLEMENT_RESULTS = {"yes", "no"}


def build_weather_paper_report(
    store: SQLiteStore,
    *,
    series_ticker: str,
    input_jsonl: Path,
    include_rows: bool = False,
    max_examples: int = 20,
    as_of_utc: datetime | None = None,
) -> dict[str, Any]:
    generated_at = as_of_utc or datetime.now(UTC)
    settlement_by_ticker = _settlement_index(store, series_ticker=series_ticker)
    ledger = _read_paper_ledger(
        input_jsonl,
        settlement_by_ticker=settlement_by_ticker,
    )
    entries = ledger["entries"]
    closed_trades = ledger["closed_trades"]
    final_state = ledger["final_state"] or {}
    active_positions = list((final_state.get("positions") or {}).values())
    equity_curve = ledger["equity_curve"]
    drawdown = _drawdown(equity_curve)
    trusted_settled_entries = [entry for entry in entries if entry.get("settlement_status") == "settled_trusted"]
    settled_untrusted_entries = [entry for entry in entries if entry.get("settlement_status") == "settled_untrusted"]
    pending_entries = [entry for entry in entries if entry.get("settlement_status") in {"pending", "missing_settlement_metadata"}]
    hit_count = sum(1 for entry in trusted_settled_entries if entry.get("hit") is True)
    total_count = _sum_decimal(entry.get("count_fp") for entry in entries)
    warnings = _warnings(
        input_jsonl=input_jsonl,
        entries=entries,
        trusted_settled_entries=trusted_settled_entries,
        settled_untrusted_entries=settled_untrusted_entries,
        pending_entries=pending_entries,
        rows_ignored=ledger["rows_ignored"],
    )

    report: dict[str, Any] = {
        "type": "weather_paper_report",
        "series_ticker": series_ticker,
        "generated_at": generated_at.isoformat(),
        "input_jsonl": str(input_jsonl),
        "trade_mode": "paper_report_no_orders",
        "summary": {
            "journal_exists": input_jsonl.exists(),
            "journal_rows_loaded": ledger["rows_loaded"],
            "journal_rows_ignored": ledger["rows_ignored"],
            "reset_count": ledger["reset_count"],
            "last_reset_at": ledger.get("last_reset_at"),
            "snapshot_count": len(ledger["snapshots"]),
            "paper_order_count": len(ledger["orders"]),
            "paper_fill_count": len(ledger["fills"]),
            "entry_count": len(entries),
            "closed_trade_count": len(closed_trades),
            "active_position_count": len(active_positions),
            "total_contracts_fp": _str4(total_count),
            "trusted_settled_entry_count": len(trusted_settled_entries),
            "settled_untrusted_entry_count": len(settled_untrusted_entries),
            "pending_entry_count": len(pending_entries),
            "hit_count": hit_count,
            "hit_rate": _ratio(hit_count, len(trusted_settled_entries)),
            "realized_pnl_dollars": _str4(to_decimal((final_state or {}).get("realized_pnl_dollars"), ZERO) or ZERO),
            "unrealized_pnl_dollars": _str4(_sum_decimal(position.get("unrealized_pnl_dollars") for position in active_positions)),
            "total_pnl_dollars": _str4(_total_pnl(final_state, active_positions)),
            "max_drawdown_dollars": drawdown["max_drawdown_dollars"],
            "total_model_gross_edge_dollars": _str4(_sum_decimal(entry.get("model_gross_edge_dollars") for entry in entries)),
            "total_model_net_expected_value_dollars": _str4(_sum_decimal(entry.get("model_net_expected_value_dollars") for entry in entries)),
            "estimated_fees_dollars": _str4(_sum_decimal(entry.get("estimated_fee_dollars") for entry in entries)),
            "estimated_slippage_dollars": _str4(_sum_decimal(entry.get("assumed_slippage_dollars") for entry in entries)),
            "warnings": warnings,
            "real_orders_placed": 0,
        },
        "costs": {
            "estimated_fees_dollars": _str4(_sum_decimal(entry.get("estimated_fee_dollars") for entry in entries)),
            "estimated_slippage_dollars": _str4(_sum_decimal(entry.get("assumed_slippage_dollars") for entry in entries)),
            "paper_fill_fees_dollars": _str4(_sum_decimal(fill.get("fee_dollars") for fill in ledger["fills"])),
        },
        "drawdown": drawdown,
        "why_no_trade_counts": dict(ledger["why_no_trade_counts"].most_common()),
        "why_no_trade_blocker_counts": dict(ledger["why_no_trade_blocker_counts"].most_common()),
        "decision_counts": dict(ledger["decision_counts"].most_common()),
        "settlement_status_counts": dict(Counter(entry.get("settlement_status") for entry in entries).most_common()),
        "performance_by_entry_reason": _group_performance(entries, closed_trades, key="entry_reason"),
        "performance_by_market": _group_performance(entries, closed_trades, key="ticker"),
        "performance_by_event": _group_performance(entries, closed_trades, key="event_ticker"),
        "active_positions": active_positions,
        "examples": {
            "entries": entries[:max_examples],
            "closed_trades": closed_trades[:max_examples],
            "pending_entries": pending_entries[:max_examples],
        },
    }
    if include_rows:
        report["rows"] = {
            "entries": entries,
            "closed_trades": closed_trades,
            "orders": ledger["orders"],
            "fills": ledger["fills"],
            "equity_curve": equity_curve,
        }
    return report


def write_weather_paper_report(report: dict[str, Any], output: Path) -> None:
    ensure_dir(output.parent)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _read_paper_ledger(input_jsonl: Path, *, settlement_by_ticker: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows_loaded = 0
    rows_ignored = 0
    reset_count = 0
    last_reset_at = None
    snapshots: list[dict[str, Any]] = []
    orders: list[dict[str, Any]] = []
    fills: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    closed_trades: list[dict[str, Any]] = []
    open_lots: dict[tuple[str, str], deque[dict[str, Any]]] = defaultdict(deque)
    final_state: dict[str, Any] | None = None
    equity_curve: list[dict[str, Any]] = []
    why_no_trade_counts: Counter[str] = Counter()
    why_no_trade_blocker_counts: Counter[str] = Counter()
    decision_counts: Counter[str] = Counter()
    global_orders_by_id: dict[str, dict[str, Any]] = {}

    if not input_jsonl.exists():
        return {
            "rows_loaded": 0,
            "rows_ignored": 0,
            "reset_count": 0,
            "last_reset_at": None,
            "snapshots": [],
            "orders": [],
            "fills": [],
            "entries": [],
            "closed_trades": [],
            "final_state": None,
            "equity_curve": [],
            "why_no_trade_counts": Counter(),
            "why_no_trade_blocker_counts": Counter(),
            "decision_counts": Counter(),
        }

    with input_jsonl.open("r", encoding="utf-8") as handle:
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
                reset_count += 1
                last_reset_at = row.get("created_at") or row.get("reset_at")
                snapshots.clear()
                orders.clear()
                fills.clear()
                entries.clear()
                closed_trades.clear()
                open_lots.clear()
                final_state = None
                equity_curve.clear()
                why_no_trade_counts.clear()
                why_no_trade_blocker_counts.clear()
                decision_counts.clear()
                global_orders_by_id.clear()
                rows_loaded += 1
                continue
            if row_type != "weather_paper_trade_snapshot":
                rows_ignored += 1
                continue

            snapshot = row.get("snapshot") or row
            audit_report = row.get("audit_report") or {}
            decisions = {
                decision["ticker"]: decision
                for decision in audit_report.get("decisions") or []
                if decision.get("ticker")
            }
            snapshots.append(snapshot)
            final_state = row.get("paper_state") or snapshot.get("paper_state") or final_state
            _update_diagnostics(snapshot, decision_counts, why_no_trade_counts, why_no_trade_blocker_counts)
            _append_equity_point(equity_curve, snapshot)

            snapshot_orders = list(snapshot.get("paper_orders") or [])
            snapshot_fills = list(snapshot.get("paper_fills") or [])
            for order in snapshot_orders:
                global_orders_by_id[order.get("order_id")] = order
                orders.append(order)
            for fill in snapshot_fills:
                fills.append(fill)
                order = global_orders_by_id.get(fill.get("order_id")) or {}
                decision = decisions.get(fill.get("ticker")) or {}
                if fill.get("action") == "buy":
                    entry = _entry_from_fill(fill, order, decision, settlement_by_ticker)
                    entries.append(entry)
                    open_lots[(entry["ticker"], entry["side"])].append(entry)
                elif fill.get("action") == "sell":
                    trade = _close_trade_from_fill(fill, order, open_lots)
                    if trade is not None:
                        closed_trades.append(trade)
            rows_loaded += 1

    if final_state is None and snapshots:
        final_state = {
            "positions": {
                position["ticker"]: position
                for position in snapshots[-1].get("active_positions") or []
                if position.get("ticker")
            },
            "realized_pnl_dollars": (snapshots[-1].get("summary") or {}).get("realized_pnl_dollars", "0"),
        }

    return {
        "rows_loaded": rows_loaded,
        "rows_ignored": rows_ignored,
        "reset_count": reset_count,
        "last_reset_at": last_reset_at,
        "snapshots": snapshots,
        "orders": orders,
        "fills": fills,
        "entries": entries,
        "closed_trades": closed_trades,
        "final_state": final_state,
        "equity_curve": equity_curve,
        "why_no_trade_counts": why_no_trade_counts,
        "why_no_trade_blocker_counts": why_no_trade_blocker_counts,
        "decision_counts": decision_counts,
    }


def _entry_from_fill(
    fill: dict[str, Any],
    order: dict[str, Any],
    decision: dict[str, Any],
    settlement_by_ticker: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    ticker = fill.get("ticker")
    side = fill.get("side")
    count = to_decimal(fill.get("count_fp"), ZERO) or ZERO
    price = to_decimal(fill.get("price_dollars"), ZERO) or ZERO
    edge = decision.get("edge") or {}
    net_edge_cents = to_decimal(edge.get("net_edge_cents_after_fee_spread_slippage"), ZERO) or ZERO
    estimated_fee_cents = to_decimal(edge.get("estimated_fee_cents"), ZERO) or ZERO
    slippage_cents = to_decimal(edge.get("assumed_slippage_cents"), ZERO) or ZERO
    gross_edge_cents = net_edge_cents + estimated_fee_cents + slippage_cents
    settlement = settlement_by_ticker.get(ticker) or {"settlement_status": "missing_settlement_metadata"}
    result = settlement.get("settlement_result")
    hit = side == result if settlement.get("settlement_status") == "settled_trusted" and result in SETTLEMENT_RESULTS else None
    return {
        "order_id": fill.get("order_id"),
        "fill_id": fill.get("fill_id"),
        "ticker": ticker,
        "event_ticker": fill.get("event_ticker") or decision.get("event_ticker"),
        "target_date": decision.get("target_date") or settlement.get("target_date"),
        "side": side,
        "entry_reason": order.get("reason") or fill.get("fill_model"),
        "entry_time": fill.get("filled_at"),
        "entry_price_dollars": str(price),
        "count_fp": str(count),
        "position_cost_dollars": _str4(price * count),
        "model_net_edge_cents": _str4(net_edge_cents),
        "model_gross_edge_cents": _str4(gross_edge_cents),
        "model_gross_edge_dollars": _str4(gross_edge_cents * count / ONE_HUNDRED),
        "model_net_expected_value_dollars": _str4(net_edge_cents * count / ONE_HUNDRED),
        "estimated_fee_cents": _str4(estimated_fee_cents),
        "estimated_fee_dollars": _str4(estimated_fee_cents * count / ONE_HUNDRED),
        "assumed_slippage_cents": _str4(slippage_cents),
        "assumed_slippage_dollars": _str4(slippage_cents * count / ONE_HUNDRED),
        "settlement_status": settlement.get("settlement_status"),
        "settlement_result": result,
        "settlement_trust_bucket": settlement.get("trust_bucket"),
        "settlement_trust_reasons": settlement.get("trust_reasons") or [],
        "official_high_f": settlement.get("official_high_f"),
        "hit": hit,
        "hold_to_settlement_pnl_dollars": _hold_to_settlement_pnl(side, result, price, count, settlement.get("settlement_status")),
    }


def _close_trade_from_fill(
    fill: dict[str, Any],
    order: dict[str, Any],
    open_lots: dict[tuple[str, str], deque[dict[str, Any]]],
) -> dict[str, Any] | None:
    ticker = fill.get("ticker")
    side = fill.get("side")
    count = to_decimal(fill.get("count_fp"), ZERO) or ZERO
    exit_price = to_decimal(fill.get("price_dollars"), ZERO) or ZERO
    lots = open_lots.get((ticker, side))
    if not lots:
        return None
    entry = lots.popleft()
    entry_count = to_decimal(entry.get("count_fp"), ZERO) or ZERO
    realized = (exit_price - (to_decimal(entry.get("entry_price_dollars"), ZERO) or ZERO)) * count
    if entry_count > count:
        remainder = dict(entry)
        remainder["count_fp"] = str(entry_count - count)
        lots.appendleft(remainder)
    return {
        "ticker": ticker,
        "event_ticker": fill.get("event_ticker") or entry.get("event_ticker"),
        "side": side,
        "entry_time": entry.get("entry_time"),
        "exit_time": fill.get("filled_at"),
        "entry_price_dollars": entry.get("entry_price_dollars"),
        "exit_price_dollars": str(exit_price),
        "count_fp": str(count),
        "realized_pnl_dollars": _str4(realized),
        "exit_reason": order.get("reason"),
        "entry": entry,
    }


def _settlement_index(store: SQLiteStore, *, series_ticker: str) -> dict[str, dict[str, Any]]:
    dataset = build_weather_training_dataset(store, series_ticker=series_ticker, include_rows=True)
    index: dict[str, dict[str, Any]] = {}
    for row in dataset.get("contracts") or []:
        ticker = row.get("ticker")
        if not ticker:
            continue
        result = row.get("effective_expected_result") or row.get("market_result") or row.get("kalshi_result")
        status = "settled_trusted" if row.get("use_for_backtest_scoring") and result in SETTLEMENT_RESULTS else "settled_untrusted"
        index[ticker] = {
            "ticker": ticker,
            "event_ticker": row.get("event_ticker"),
            "target_date": row.get("target_date"),
            "settlement_status": status,
            "settlement_result": result if result in SETTLEMENT_RESULTS else None,
            "trust_bucket": row.get("trust_bucket"),
            "trust_reasons": row.get("trust_reasons") or [],
            "official_high_f": row.get("official_high_f"),
            "validation_status": row.get("validation_status"),
        }

    for metadata in store.list_market_settlement_metadata(series_ticker=series_ticker):
        ticker = metadata.get("ticker")
        if not ticker or ticker in index:
            continue
        market = metadata.get("raw_market") or {}
        market_status = market.get("status")
        result = str(market.get("result")).lower() if market.get("result") is not None else None
        index[ticker] = {
            "ticker": ticker,
            "event_ticker": metadata.get("event_ticker"),
            "target_date": metadata.get("target_date"),
            "settlement_status": "settled_untrusted" if market_status in FINAL_MARKET_STATUSES else "pending",
            "settlement_result": result if result in SETTLEMENT_RESULTS else None,
            "trust_bucket": None,
            "trust_reasons": [],
            "official_high_f": None,
            "validation_status": None,
        }
    return index


def _update_diagnostics(
    snapshot: dict[str, Any],
    decision_counts: Counter[str],
    why_no_trade_counts: Counter[str],
    why_no_trade_blocker_counts: Counter[str],
) -> None:
    decision_counts.update(snapshot.get("decision_counts") or {})
    for skipped in snapshot.get("skipped_decisions") or []:
        why_no_trade_counts.update([skipped.get("reason") or "unknown"])
        why_no_trade_blocker_counts.update(skipped.get("blockers") or [])


def _append_equity_point(equity_curve: list[dict[str, Any]], snapshot: dict[str, Any]) -> None:
    summary = snapshot.get("summary") or {}
    generated_at = snapshot.get("generated_at")
    equity_curve.append(
        {
            "generated_at": generated_at,
            "realized_pnl_dollars": summary.get("realized_pnl_dollars"),
            "unrealized_pnl_dollars": summary.get("unrealized_pnl_dollars"),
            "total_pnl_dollars": summary.get("total_pnl_dollars"),
        }
    )


def _group_performance(entries: list[dict[str, Any]], closed_trades: list[dict[str, Any]], *, key: str) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    closed_by_key: Counter[str] = Counter()
    realized_by_key: defaultdict[str, Decimal] = defaultdict(lambda: ZERO)
    for trade in closed_trades:
        value = str((trade.get("entry") or {}).get(key) or trade.get(key) or "unknown")
        closed_by_key[value] += 1
        realized_by_key[value] += to_decimal(trade.get("realized_pnl_dollars"), ZERO) or ZERO
    for entry in entries:
        value = str(entry.get(key) or "unknown")
        group = groups.setdefault(
            value,
            {
                key: value,
                "entry_count": 0,
                "total_contracts_fp": ZERO,
                "model_net_expected_value_dollars": ZERO,
                "model_gross_edge_dollars": ZERO,
                "estimated_fees_dollars": ZERO,
                "estimated_slippage_dollars": ZERO,
                "trusted_settled_entry_count": 0,
                "hit_count": 0,
                "pending_entry_count": 0,
            },
        )
        group["entry_count"] += 1
        group["total_contracts_fp"] += to_decimal(entry.get("count_fp"), ZERO) or ZERO
        group["model_net_expected_value_dollars"] += to_decimal(entry.get("model_net_expected_value_dollars"), ZERO) or ZERO
        group["model_gross_edge_dollars"] += to_decimal(entry.get("model_gross_edge_dollars"), ZERO) or ZERO
        group["estimated_fees_dollars"] += to_decimal(entry.get("estimated_fee_dollars"), ZERO) or ZERO
        group["estimated_slippage_dollars"] += to_decimal(entry.get("assumed_slippage_dollars"), ZERO) or ZERO
        if entry.get("settlement_status") == "settled_trusted":
            group["trusted_settled_entry_count"] += 1
            if entry.get("hit") is True:
                group["hit_count"] += 1
        if entry.get("settlement_status") in {"pending", "missing_settlement_metadata"}:
            group["pending_entry_count"] += 1

    output = []
    for value, group in groups.items():
        output.append(
            {
                key: value,
                "entry_count": group["entry_count"],
                "closed_trade_count": closed_by_key[value],
                "total_contracts_fp": _str4(group["total_contracts_fp"]),
                "model_net_expected_value_dollars": _str4(group["model_net_expected_value_dollars"]),
                "model_gross_edge_dollars": _str4(group["model_gross_edge_dollars"]),
                "estimated_fees_dollars": _str4(group["estimated_fees_dollars"]),
                "estimated_slippage_dollars": _str4(group["estimated_slippage_dollars"]),
                "realized_pnl_dollars": _str4(realized_by_key[value]),
                "trusted_settled_entry_count": group["trusted_settled_entry_count"],
                "hit_count": group["hit_count"],
                "hit_rate": _ratio(group["hit_count"], group["trusted_settled_entry_count"]),
                "pending_entry_count": group["pending_entry_count"],
            }
        )
    output.sort(key=lambda item: (-item["entry_count"], str(item[key])))
    return output


def _drawdown(equity_curve: list[dict[str, Any]]) -> dict[str, Any]:
    peak = None
    peak_at = None
    max_drawdown = ZERO
    max_drawdown_start = None
    max_drawdown_end = None
    for point in equity_curve:
        value = to_decimal(point.get("total_pnl_dollars"), ZERO) or ZERO
        if peak is None or value > peak:
            peak = value
            peak_at = point.get("generated_at")
        drawdown = (peak or ZERO) - value
        if drawdown > max_drawdown:
            max_drawdown = drawdown
            max_drawdown_start = peak_at
            max_drawdown_end = point.get("generated_at")
    return {
        "max_drawdown_dollars": _str4(max_drawdown),
        "max_drawdown_start": max_drawdown_start,
        "max_drawdown_end": max_drawdown_end,
        "equity_points": len(equity_curve),
    }


def _hold_to_settlement_pnl(
    side: str | None,
    result: str | None,
    price: Decimal,
    count: Decimal,
    settlement_status: str | None,
) -> str | None:
    if settlement_status != "settled_trusted" or side not in SETTLEMENT_RESULTS or result not in SETTLEMENT_RESULTS:
        return None
    payout = Decimal("1") if side == result else ZERO
    return _str4((payout - price) * count)


def _warnings(
    *,
    input_jsonl: Path,
    entries: list[dict[str, Any]],
    trusted_settled_entries: list[dict[str, Any]],
    settled_untrusted_entries: list[dict[str, Any]],
    pending_entries: list[dict[str, Any]],
    rows_ignored: int,
) -> list[str]:
    warnings = []
    if not input_jsonl.exists():
        warnings.append("paper_ledger_missing")
    if not entries:
        warnings.append("no_paper_entries")
    if entries and not trusted_settled_entries:
        warnings.append("no_trusted_settled_paper_entries")
    if settled_untrusted_entries:
        warnings.append("settled_entries_untrusted_not_scored")
    if pending_entries:
        warnings.append("paper_entries_pending_settlement")
    if rows_ignored:
        warnings.append("paper_ledger_rows_ignored")
    return warnings


def _total_pnl(final_state: dict[str, Any] | None, active_positions: list[dict[str, Any]]) -> Decimal:
    realized = to_decimal((final_state or {}).get("realized_pnl_dollars"), ZERO) or ZERO
    unrealized = _sum_decimal(position.get("unrealized_pnl_dollars") for position in active_positions)
    return realized + unrealized


def _sum_decimal(values: Any) -> Decimal:
    total = ZERO
    for value in values:
        total += to_decimal(value, ZERO) or ZERO
    return total


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator, 6)


def _str4(value: Decimal | str | int | float | None) -> str:
    return str((to_decimal(value, ZERO) or ZERO).quantize(Decimal("0.0001")))
