from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from .monitoring.metrics import RunMetrics
from .storage.sqlite import SQLiteStore
from .utils import parse_datetime


def build_runtime_snapshot(
    store: SQLiteStore,
    *,
    run_id: str,
    mode: str,
    started_at: datetime,
    metrics: RunMetrics,
    last_reconciliation_at: datetime | None = None,
    last_balance: dict[str, Any] | None = None,
    shutdown_reason: str | None = None,
) -> dict[str, Any]:
    positions = store.list_positions(active_only=True)
    open_orders = store.list_open_orders()
    metrics_payload = metrics.as_summary()
    snapshot: dict[str, Any] = {
        "run_id": run_id,
        "mode": mode,
        "started_at": started_at.isoformat(),
        "uptime_seconds": int((datetime.now(UTC) - started_at).total_seconds()),
        "open_orders": len(open_orders),
        "open_positions": len(positions),
        "positions": [
            {
                "ticker": position.ticker,
                "side": position.side.value if position.side else None,
                "position_fp": str(position.position_fp),
                "realized_pnl_dollars": str(position.realized_pnl_dollars),
                "fees_paid_dollars": str(position.fees_paid_dollars),
            }
            for position in positions
        ],
        "metrics": metrics_payload,
        "last_reconciliation_at": last_reconciliation_at.isoformat() if last_reconciliation_at else None,
        "shutdown_reason": shutdown_reason,
    }
    snapshot.update(metrics_payload)
    if last_balance is not None:
        snapshot["last_balance"] = last_balance
    return snapshot


def build_report(store: SQLiteStore, limit: int = 20, alert_limit: int = 20, stale_after_seconds: int = 900) -> dict[str, Any]:
    runs = store.latest_run_summaries(limit=limit)
    active_runs = store.active_runs(limit=limit)
    alerts = store.latest_run_events(limit=alert_limit, levels=["WARNING", "ERROR", "CRITICAL"])
    totals = {
        "runs": len(runs),
        "active_runs": len(active_runs),
        "orders_created": 0,
        "orders_amended": 0,
        "orders_cancelled": 0,
        "fills": 0,
        "reconciliations": 0,
        "alerts_emitted": 0,
    }
    for run in runs:
        summary = run.get("summary") or {}
        totals["orders_created"] += int(summary.get("orders_created", 0))
        totals["orders_amended"] += int(summary.get("orders_amended", 0))
        totals["orders_cancelled"] += int(summary.get("orders_cancelled", 0))
        totals["fills"] += int(summary.get("fills", 0))
        totals["reconciliations"] += int(summary.get("reconciliations", 0))
        totals["alerts_emitted"] += int(summary.get("alerts_emitted", 0))

    now = datetime.now(UTC)
    active_payload = []
    stale_runs = 0
    for run in active_runs:
        last_heartbeat = store.latest_run_events(run_id=run["run_id"], event_type="heartbeat", limit=1)
        last_reconciliation = store.latest_run_events(run_id=run["run_id"], event_type="reconciliation", limit=1)
        last_heartbeat_at = parse_datetime(last_heartbeat[0]["created_at"]) if last_heartbeat else None
        last_reconciliation_at = parse_datetime(last_reconciliation[0]["created_at"]) if last_reconciliation else None
        stale = False
        if last_heartbeat_at is None:
            stale = (now - (parse_datetime(run["started_at"]) or now)).total_seconds() > stale_after_seconds
        else:
            stale = (now - last_heartbeat_at).total_seconds() > stale_after_seconds
        stale_runs += int(stale)
        active_payload.append(
            {
                **run,
                "last_heartbeat_at": last_heartbeat_at.isoformat() if last_heartbeat_at else None,
                "last_reconciliation_at": last_reconciliation_at.isoformat() if last_reconciliation_at else None,
                "stale": stale,
            }
        )

    totals["stale_runs"] = stale_runs
    return {
        "totals": totals,
        "active_runs": active_payload,
        "alerts": alerts,
        "runs": runs,
    }
