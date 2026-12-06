from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

from ..config import AppConfig
from ..storage.sqlite import SQLiteStore
from ..utils import ensure_dir, parse_datetime


@dataclass(frozen=True, slots=True)
class WeatherCollectionHealthConfig:
    lookback_hours: int = 48
    max_observation_gap_minutes: int = 180
    max_forecast_gap_minutes: int = 720
    max_monitor_gap_minutes: int = 30
    max_paper_gap_minutes: int = 30
    max_market_cache_age_minutes: int = 60
    max_examples: int = 10


def build_weather_collection_health_report(
    config: AppConfig,
    store: SQLiteStore,
    *,
    series_ticker: str,
    monitor_jsonl: Path | None = None,
    paper_jsonl: Path | None = None,
    health_config: WeatherCollectionHealthConfig | None = None,
    as_of_utc: datetime | None = None,
) -> dict[str, Any]:
    health_config = health_config or WeatherCollectionHealthConfig()
    as_of = _normalize_dt(as_of_utc or datetime.now(UTC))
    window_start = as_of - timedelta(hours=health_config.lookback_hours)
    mapping = _series_mapping(config, store, series_ticker)

    nws = _nws_health(store, mapping=mapping, series_ticker=series_ticker, window_start=window_start, as_of=as_of, config=health_config)
    kalshi = _kalshi_health(
        store,
        series_ticker=series_ticker,
        window_start=window_start,
        as_of=as_of,
        monitor_jsonl=monitor_jsonl,
        paper_jsonl=paper_jsonl,
        config=health_config,
    )
    issues = _health_issues(nws, kalshi)
    status = _overall_status(issues, nws, kalshi)
    return {
        "type": "weather_collection_health_report",
        "series_ticker": series_ticker,
        "generated_at": as_of.isoformat(),
        "window": {
            "lookback_hours": health_config.lookback_hours,
            "start": window_start.isoformat(),
            "end": as_of.isoformat(),
        },
        "mapping": mapping,
        "health": {
            "status": status,
            "issue_count": len(issues),
            "issues": issues,
            "usable_nws_snapshot_inventory": _usable_nws_inventory(nws),
            "kalshi_market_cache_available": (kalshi.get("market_cache") or {}).get("status") != "missing",
            "monitor_jsonl_available": (kalshi.get("monitor_jsonl") or {}).get("exists") is True,
            "paper_jsonl_available": (kalshi.get("paper_jsonl") or {}).get("exists") is True,
        },
        "nws": nws,
        "kalshi": kalshi,
        "next_actions": _next_actions(issues),
    }


def write_weather_collection_health_report(report: dict[str, Any], output: Path) -> None:
    ensure_dir(output.parent)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _series_mapping(config: AppConfig, store: SQLiteStore, series_ticker: str) -> dict[str, Any]:
    configured = config.weather.mapping_for_series(series_ticker)
    if configured is not None:
        return {
            "series_ticker": configured.series_ticker,
            "city": configured.city,
            "settlement_station_name": configured.settlement_station_name,
            "nws_station_id": configured.nws_station_id,
            "noaa_station_id": configured.noaa_station_id,
            "timezone": configured.timezone,
            "source": "config",
        }
    stored = next((row for row in store.list_weather_station_mappings() if row.get("series_ticker") == series_ticker), None)
    if stored is None:
        return {
            "series_ticker": series_ticker,
            "source": "missing",
            "nws_station_id": None,
            "noaa_station_id": None,
        }
    return {
        "series_ticker": stored.get("series_ticker"),
        "city": stored.get("city"),
        "settlement_station_name": stored.get("settlement_station_name"),
        "nws_station_id": stored.get("nws_station_id"),
        "noaa_station_id": stored.get("noaa_station_id"),
        "timezone": stored.get("timezone"),
        "source": "sqlite",
    }


def _nws_health(
    store: SQLiteStore,
    *,
    mapping: dict[str, Any],
    series_ticker: str,
    window_start: datetime,
    as_of: datetime,
    config: WeatherCollectionHealthConfig,
) -> dict[str, Any]:
    station_id = mapping.get("nws_station_id")
    if not station_id:
        return {
            "status": "missing",
            "reason": "missing_nws_station_mapping",
            "observations": _empty_time_series("missing_nws_station_mapping"),
            "forecast_snapshots": _empty_time_series("missing_nws_station_mapping"),
        }

    observations = store.load_weather_observations(
        station_id,
        start=window_start.isoformat(),
        end=as_of.isoformat(),
    )
    observation_times = [dt for dt in (_normalize_dt(parse_datetime(row.get("observed_at"))) for row in observations) if dt is not None]
    observation_health = _time_series_health(
        observation_times,
        window_start=window_start,
        as_of=as_of,
        max_gap_minutes=config.max_observation_gap_minutes,
        max_examples=config.max_examples,
    )
    observation_health.update(
        {
            "rows": len(observations),
            "station_id": station_id,
            "source": "nws",
            "max_allowed_gap_minutes": config.max_observation_gap_minutes,
        }
    )

    forecast_rows = store.load_weather_forecasts(series_ticker=series_ticker, station_id=station_id)
    forecast_rows_in_window = [
        row
        for row in forecast_rows
        if _within_window(parse_datetime(row.get("generated_at")), window_start=window_start, as_of=as_of)
    ]
    generated_times = sorted(
        {
            dt
            for dt in (_normalize_dt(parse_datetime(row.get("generated_at"))) for row in forecast_rows_in_window)
            if dt is not None
        }
    )
    forecast_health = _time_series_health(
        generated_times,
        window_start=window_start,
        as_of=as_of,
        max_gap_minutes=config.max_forecast_gap_minutes,
        max_examples=config.max_examples,
    )
    forecast_health.update(
        {
            "snapshot_count": len(generated_times),
            "forecast_periods": len(forecast_rows_in_window),
            "station_id": station_id,
            "source": "nws",
            "max_allowed_gap_minutes": config.max_forecast_gap_minutes,
            "latest_snapshot": _latest_forecast_snapshot(forecast_rows_in_window),
        }
    )
    return {
        "status": _combined_time_series_status(observation_health, forecast_health),
        "observations": observation_health,
        "forecast_snapshots": forecast_health,
    }


def _kalshi_health(
    store: SQLiteStore,
    *,
    series_ticker: str,
    window_start: datetime,
    as_of: datetime,
    monitor_jsonl: Path | None,
    paper_jsonl: Path | None,
    config: WeatherCollectionHealthConfig,
) -> dict[str, Any]:
    markets = store.list_markets(series_ticker)
    latest_update = store.latest_market_update(series_ticker)
    latest_update = _normalize_dt(latest_update)
    latest_age = _minutes_between(latest_update, as_of)
    active_statuses = {"active", "open"}
    market_status_counts = Counter(str(market.get("status") or "unknown") for market in markets)
    metadata = store.list_market_settlement_metadata(series_ticker=series_ticker)
    event_tickers = sorted({market.get("event_ticker") for market in markets if market.get("event_ticker")})
    target_dates = sorted({row.get("target_date") for row in metadata if row.get("target_date")})
    market_cache_status = "ok"
    if not markets:
        market_cache_status = "missing"
    elif latest_age is None:
        market_cache_status = "unknown"
    elif latest_age > config.max_market_cache_age_minutes:
        market_cache_status = "stale"

    return {
        "market_cache": {
            "status": market_cache_status,
            "market_count": len(markets),
            "active_or_open_market_count": sum(1 for market in markets if market.get("status") in active_statuses),
            "status_counts": dict(market_status_counts.most_common()),
            "event_count": len(event_tickers),
            "event_tickers": event_tickers[: config.max_examples],
            "target_dates": target_dates[: config.max_examples],
            "latest_update_at": latest_update.isoformat() if latest_update else None,
            "latest_age_minutes": _round_float(latest_age),
            "max_allowed_age_minutes": config.max_market_cache_age_minutes,
        },
        "monitor_jsonl": _jsonl_health(
            monitor_jsonl,
            series_ticker=series_ticker,
            window_start=window_start,
            as_of=as_of,
            snapshot_types={"weather_live_monitor_snapshot"},
            error_types={"weather_live_monitor_error"},
            max_gap_minutes=config.max_monitor_gap_minutes,
            max_examples=config.max_examples,
            latest_summary=_monitor_latest_summary,
        ),
        "paper_jsonl": _jsonl_health(
            paper_jsonl,
            series_ticker=series_ticker,
            window_start=window_start,
            as_of=as_of,
            snapshot_types={"weather_paper_trade_snapshot"},
            error_types={"weather_paper_trade_error"},
            max_gap_minutes=config.max_paper_gap_minutes,
            max_examples=config.max_examples,
            latest_summary=_paper_latest_summary,
        ),
    }


def _jsonl_health(
    path: Path | None,
    *,
    series_ticker: str,
    window_start: datetime,
    as_of: datetime,
    snapshot_types: set[str],
    error_types: set[str],
    max_gap_minutes: int,
    max_examples: int,
    latest_summary: Any,
) -> dict[str, Any]:
    if path is None:
        return {"status": "not_configured", "exists": False, "path": None}
    if not path.exists():
        return {"status": "missing", "exists": False, "path": str(path)}

    snapshots: list[tuple[datetime, dict[str, Any]]] = []
    error_rows: list[dict[str, Any]] = []
    invalid_rows = 0
    rows_seen = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows_seen += 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            invalid_rows += 1
            continue
        row_type = row.get("type")
        if row_type not in snapshot_types and row_type not in error_types:
            continue
        if _row_series_ticker(row) != series_ticker:
            continue
        timestamp = _row_timestamp(row)
        if not _within_window(timestamp, window_start=window_start, as_of=as_of):
            continue
        normalized_ts = _normalize_dt(timestamp)
        if normalized_ts is None:
            invalid_rows += 1
            continue
        if row_type in snapshot_types:
            snapshots.append((normalized_ts, row))
        else:
            error_rows.append(row)

    snapshots.sort(key=lambda item: item[0])
    stats = _time_series_health(
        [timestamp for timestamp, _ in snapshots],
        window_start=window_start,
        as_of=as_of,
        max_gap_minutes=max_gap_minutes,
        max_examples=max_examples,
    )
    latest_row = snapshots[-1][1] if snapshots else None
    stats.update(
        {
            "exists": True,
            "path": str(path),
            "rows_seen": rows_seen,
            "snapshot_rows": len(snapshots),
            "error_rows": len(error_rows),
            "invalid_rows": invalid_rows,
            "max_allowed_gap_minutes": max_gap_minutes,
            "latest": latest_summary(latest_row) if latest_row is not None else None,
            "recent_errors": _recent_errors(error_rows, max_examples=max_examples),
        }
    )
    return stats


def _time_series_health(
    times: Iterable[datetime],
    *,
    window_start: datetime,
    as_of: datetime,
    max_gap_minutes: int,
    max_examples: int,
) -> dict[str, Any]:
    ordered = sorted({_normalize_dt(timestamp) for timestamp in times if timestamp is not None})
    ordered = [timestamp for timestamp in ordered if timestamp is not None]
    if not ordered:
        total_gap = _minutes_between(window_start, as_of)
        return {
            "status": "missing",
            "count": 0,
            "first_at": None,
            "last_at": None,
            "latest_age_minutes": None,
            "max_gap_minutes": _round_float(total_gap),
            "gap_count": 1,
            "gaps": [
                {
                    "start": window_start.isoformat(),
                    "end": as_of.isoformat(),
                    "minutes": _round_float(total_gap),
                    "kind": "entire_window_missing",
                }
            ][:max_examples],
        }

    gaps = _gaps(ordered, window_start=window_start, as_of=as_of, max_gap_minutes=max_gap_minutes)
    latest_age = _minutes_between(ordered[-1], as_of)
    return {
        "status": "ok" if not gaps else "gapped",
        "count": len(ordered),
        "first_at": ordered[0].isoformat(),
        "last_at": ordered[-1].isoformat(),
        "latest_age_minutes": _round_float(latest_age),
        "max_gap_minutes": _round_float(_max_gap_minutes(ordered, window_start=window_start, as_of=as_of)),
        "gap_count": len(gaps),
        "gaps": gaps[:max_examples],
    }


def _gaps(
    ordered: list[datetime],
    *,
    window_start: datetime,
    as_of: datetime,
    max_gap_minutes: int,
) -> list[dict[str, Any]]:
    gaps = []
    boundaries = [window_start, *ordered, as_of]
    labels = ["window_start_to_first", *(["between_samples"] * max(0, len(ordered) - 1)), "last_to_window_end"]
    for index, (left, right) in enumerate(zip(boundaries, boundaries[1:])):
        minutes = _minutes_between(left, right)
        if minutes is not None and minutes > max_gap_minutes:
            gaps.append(
                {
                    "start": left.isoformat(),
                    "end": right.isoformat(),
                    "minutes": _round_float(minutes),
                    "kind": labels[index] if index < len(labels) else "between_samples",
                }
            )
    return gaps


def _max_gap_minutes(ordered: list[datetime], *, window_start: datetime, as_of: datetime) -> float | None:
    boundaries = [window_start, *ordered, as_of]
    values = [_minutes_between(left, right) for left, right in zip(boundaries, boundaries[1:])]
    values = [value for value in values if value is not None]
    return max(values) if values else None


def _latest_forecast_snapshot(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    by_generated: dict[datetime, list[dict[str, Any]]] = {}
    for row in rows:
        generated_at = _normalize_dt(parse_datetime(row.get("generated_at")))
        if generated_at is not None:
            by_generated.setdefault(generated_at, []).append(row)
    if not by_generated:
        return None
    latest_generated = max(by_generated)
    snapshot_rows = by_generated[latest_generated]
    starts = [parse_datetime(row.get("forecast_start")) for row in snapshot_rows]
    ends = [parse_datetime(row.get("forecast_end")) for row in snapshot_rows]
    starts = [dt for dt in (_normalize_dt(value) for value in starts) if dt is not None]
    ends = [dt for dt in (_normalize_dt(value) for value in ends) if dt is not None]
    return {
        "generated_at": latest_generated.isoformat(),
        "forecast_period_count": len(snapshot_rows),
        "forecast_start": min(starts).isoformat() if starts else None,
        "forecast_end": max(ends).isoformat() if ends else None,
    }


def _monitor_latest_summary(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    snapshot = row.get("snapshot") or {}
    return {
        "created_at": row.get("created_at"),
        "generated_at": snapshot.get("generated_at"),
        "iteration": snapshot.get("iteration") or row.get("iteration"),
        "markets_scanned": snapshot.get("markets_scanned"),
        "ladders_returned": snapshot.get("ladders_returned"),
        "positive_edge_contracts": snapshot.get("positive_edge_contracts"),
        "blocked_positive_edge_contracts": snapshot.get("blocked_positive_edge_contracts"),
        "stale_orderbook_contracts": snapshot.get("stale_orderbook_contracts"),
        "missing_depth_contracts": snapshot.get("missing_depth_contracts"),
        "should_trade_count": snapshot.get("should_trade_count"),
        "top_blockers": list((snapshot.get("why_no_trade_counts") or {}).items())[:5],
    }


def _paper_latest_summary(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    snapshot = row.get("snapshot") or {}
    summary = snapshot.get("summary") or {}
    return {
        "created_at": row.get("created_at"),
        "generated_at": snapshot.get("generated_at"),
        "iteration": snapshot.get("iteration") or row.get("iteration"),
        "decision_counts": snapshot.get("decision_counts") or {},
        "active_position_count": summary.get("active_position_count"),
        "orders_created": summary.get("orders_created"),
        "fills_created": summary.get("fills_created"),
        "positions_flattened": summary.get("positions_flattened"),
        "real_orders_placed": summary.get("real_orders_placed"),
        "total_pnl_dollars": summary.get("total_pnl_dollars"),
    }


def _recent_errors(rows: list[dict[str, Any]], *, max_examples: int) -> list[dict[str, Any]]:
    recent = sorted(rows, key=lambda row: row.get("created_at") or "", reverse=True)
    return [
        {
            "created_at": row.get("created_at"),
            "iteration": row.get("iteration"),
            "error": row.get("error"),
        }
        for row in recent[:max_examples]
    ]


def _row_series_ticker(row: dict[str, Any]) -> str | None:
    return (
        row.get("series_ticker")
        or (row.get("snapshot") or {}).get("series_ticker")
        or (row.get("report") or {}).get("series_ticker")
        or (row.get("audit_report") or {}).get("series_ticker")
    )


def _row_timestamp(row: dict[str, Any]) -> datetime | None:
    return parse_datetime(
        row.get("created_at")
        or (row.get("snapshot") or {}).get("generated_at")
        or (row.get("report") or {}).get("generated_at")
        or (row.get("audit_report") or {}).get("generated_at")
    )


def _health_issues(nws: dict[str, Any], kalshi: dict[str, Any]) -> list[str]:
    issues = []
    observations = nws.get("observations") or {}
    forecasts = nws.get("forecast_snapshots") or {}
    market_cache = kalshi.get("market_cache") or {}
    monitor = kalshi.get("monitor_jsonl") or {}
    paper = kalshi.get("paper_jsonl") or {}

    if observations.get("status") == "missing":
        issues.append("missing_nws_observations")
    elif observations.get("gap_count", 0) > 0:
        issues.append("nws_observation_gaps")
    if forecasts.get("status") == "missing":
        issues.append("missing_nws_forecast_snapshots")
    elif forecasts.get("gap_count", 0) > 0:
        issues.append("nws_forecast_snapshot_gaps")
    if market_cache.get("status") == "missing":
        issues.append("missing_kalshi_market_cache")
    elif market_cache.get("status") == "stale":
        issues.append("stale_kalshi_market_cache")
    if monitor.get("status") == "missing":
        issues.append("missing_monitor_jsonl")
    elif monitor.get("error_rows", 0) > 0:
        issues.append("monitor_errors")
    elif monitor.get("gap_count", 0) > 0 and monitor.get("snapshot_rows", 0) > 0:
        issues.append("monitor_snapshot_gaps")
    if paper.get("status") == "missing":
        issues.append("missing_paper_jsonl")
    elif paper.get("error_rows", 0) > 0:
        issues.append("paper_errors")
    elif paper.get("gap_count", 0) > 0 and paper.get("snapshot_rows", 0) > 0:
        issues.append("paper_snapshot_gaps")
    return issues


def _overall_status(issues: list[str], nws: dict[str, Any], kalshi: dict[str, Any]) -> str:
    missing_core = {
        "missing_nws_observations",
        "missing_nws_forecast_snapshots",
        "missing_kalshi_market_cache",
    }
    if missing_core.intersection(issues):
        return "missing"
    if issues:
        return "warning"
    return "ok"


def _usable_nws_inventory(nws: dict[str, Any]) -> bool:
    observations = nws.get("observations") or {}
    forecasts = nws.get("forecast_snapshots") or {}
    return observations.get("status") != "missing" and forecasts.get("status") != "missing"


def _next_actions(issues: list[str]) -> list[str]:
    actions = []
    if "missing_nws_observations" in issues or "missing_nws_forecast_snapshots" in issues:
        actions.append("Run `kalshi-bot weather collect-live --config config.toml --series-ticker <series>` during the next live window.")
    if "nws_observation_gaps" in issues or "nws_forecast_snapshot_gaps" in issues:
        actions.append("Inspect NWS gap timestamps and rerun collection for future target dates; missing historical live snapshots cannot be reconstructed exactly.")
    if "missing_kalshi_market_cache" in issues or "stale_kalshi_market_cache" in issues:
        actions.append("Refresh Kalshi markets with `rank-live-weather`, `decision-audit`, `monitor-live-weather`, or `paper-trade-weather`.")
    if "missing_monitor_jsonl" in issues:
        actions.append("Run `monitor-live-weather` when you want durable orderbook/depth diagnostics.")
    if "missing_paper_jsonl" in issues:
        actions.append("Run `paper-trade-weather` when you want paper ledger diagnostics.")
    if "monitor_errors" in issues or "paper_errors" in issues:
        actions.append("Open the JSONL recent_errors entries and fix the first repeated polling error.")
    return actions


def _combined_time_series_status(left: dict[str, Any], right: dict[str, Any]) -> str:
    if left.get("status") == "missing" or right.get("status") == "missing":
        return "missing"
    if left.get("status") == "gapped" or right.get("status") == "gapped":
        return "gapped"
    return "ok"


def _empty_time_series(reason: str) -> dict[str, Any]:
    return {
        "status": "missing",
        "reason": reason,
        "count": 0,
        "first_at": None,
        "last_at": None,
        "latest_age_minutes": None,
        "max_gap_minutes": None,
        "gap_count": 0,
        "gaps": [],
    }


def _within_window(value: datetime | None, *, window_start: datetime, as_of: datetime) -> bool:
    normalized = _normalize_dt(value)
    return normalized is not None and window_start <= normalized <= as_of


def _normalize_dt(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)


def _minutes_between(left: datetime | None, right: datetime | None) -> float | None:
    if left is None or right is None:
        return None
    return (right - left).total_seconds() / 60


def _round_float(value: float | None) -> float | None:
    if value is None:
        return None
    return round(value, 6)
