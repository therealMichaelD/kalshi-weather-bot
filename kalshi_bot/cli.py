from __future__ import annotations

import asyncio
import json
import sys
import uuid
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import typer

from .backtest import Backtester
from .clients.rest import KalshiRestClient
from .clients.weather import NOAAClimateClient, NWSClient, WeatherAPIError
from .config import AppConfig
from .data.backfill import BackfillService
from .domain import Side
from .monitoring.logging import configure_logging
from .reporting import build_report
from .runner import BotRunner
from .storage.sqlite import SQLiteStore
from .supervision import build_supervision_metadata, render_supervisor
from .execution.order_probe import OrderProbeError, run_demo_order_probe
from .weather.dataset import DATASET_ROW_TYPES, build_weather_training_dataset, write_weather_training_dataset
from .weather.decision_audit import build_weather_decision_audit_report
from .weather.collection_health import (
    WeatherCollectionHealthConfig,
    build_weather_collection_health_report,
    write_weather_collection_health_report,
)
from .weather.fair_value import (
    FairValueModelConfig,
    build_nws_enhanced_fair_value_report,
    build_offline_fair_value_report,
    write_fair_value_predictions,
    write_fair_value_report,
)
from .weather.features import NWSFeatureConfig, build_nws_feature_coverage_report
from .weather.ladder_ranking import attach_rest_orderbook_top, build_live_weather_rank_report
from .weather.live_monitor import append_weather_monitor_jsonl, build_weather_monitor_snapshot, render_weather_monitor_summary
from .weather.live_preview import build_live_fair_value_preview
from .weather.paper_trading import (
    append_weather_paper_jsonl,
    apply_weather_paper_decisions,
    build_weather_paper_status,
    load_weather_paper_state,
    render_weather_paper_status,
    render_weather_paper_summary,
)
from .weather.paper_report import build_weather_paper_report, write_weather_paper_report
from .weather.readiness import (
    WeatherReadinessThresholds,
    build_weather_readiness_report,
    write_weather_readiness_report,
)
from .weather.settlement import SettlementMetadataResolver, station_mapping_from_config
from .weather.validation import build_ladder_settlement_report, build_settlement_validation_report

app = typer.Typer(help="Kalshi weather trading bot")
weather_app = typer.Typer(help="Weather source ingestion and settlement metadata tools")
app.add_typer(weather_app, name="weather")


def _parse_date(value: str | None) -> date | None:
    if value is None:
        return None
    return date.fromisoformat(value)


def _normalize_mode(mode: str) -> str:
    try:
        return {"dry-run": "dry-run", "demo": "demo", "prod": "prod"}[mode]
    except KeyError as exc:
        raise typer.BadParameter("Mode must be one of: dry-run, demo, prod") from exc


def _load_runtime(config_path: Path) -> tuple[AppConfig, SQLiteStore]:
    config = AppConfig.load(config_path)
    configure_logging(config.logging.level, config.logging.json_output)
    return config, SQLiteStore(config.storage.database_path)


def _weather_mappings(cfg: AppConfig, series_ticker: str | None) -> list:
    if series_ticker:
        mapping = cfg.weather.mapping_for_series(series_ticker)
        if mapping is None:
            raise typer.BadParameter(f"No weather mapping configured for {series_ticker}")
        return [mapping]
    return cfg.weather.series


async def _doctor_auth_payload(cfg: AppConfig) -> dict[str, object]:
    rest = KalshiRestClient(cfg)
    try:
        limits = await rest.get_account_limits()
    finally:
        await rest.aclose()
    return {"auth": "ok", "limits": limits}


async def _order_probe_async(
    cfg: AppConfig,
    store: SQLiteStore,
    *,
    ticker: str,
    side: Side,
    price: Decimal,
    count_fp: Decimal,
    min_away_cents: int,
) -> dict[str, object]:
    rest = KalshiRestClient(cfg)
    try:
        return await run_demo_order_probe(
            cfg,
            rest,
            store,
            ticker=ticker,
            side=side,
            price=price,
            count_fp=count_fp,
            min_away_cents=min_away_cents,
        )
    finally:
        await rest.aclose()


async def _run_backfill_async(
    cfg: AppConfig,
    store: SQLiteStore,
    *,
    start: date | None,
    end: date | None,
    days: int,
) -> dict[str, object]:
    rest = KalshiRestClient(cfg)
    try:
        return await BackfillService(cfg, rest, store).run(start=start, end=end, days=days)
    finally:
        await rest.aclose()


async def _sync_live_weather_async(
    cfg: AppConfig,
    store: SQLiteStore,
    *,
    series_ticker: str | None,
) -> dict[str, object]:
    mappings = _weather_mappings(cfg, series_ticker)
    store.save_weather_station_mappings(station_mapping_from_config(mapping) for mapping in mappings)
    client = NWSClient(cfg.weather)
    observations = []
    forecasts = []
    try:
        for mapping in mappings:
            observations.append(await client.latest_observation(mapping.nws_station_id))
            forecasts.extend(await client.hourly_forecast(mapping))
    finally:
        await client.aclose()
    store.save_weather_observations(observations)
    store.save_weather_forecasts(forecasts)
    return {
        "series": [mapping.series_ticker for mapping in mappings],
        "observations_saved": len(observations),
        "forecasts_saved": len(forecasts),
        "stations": [mapping.nws_station_id for mapping in mappings],
    }


async def _collect_live_weather_async(
    cfg: AppConfig,
    store: SQLiteStore,
    *,
    series_ticker: str | None,
    interval_seconds: int,
    iterations: int | None,
    duration_seconds: int | None,
    stop_on_error: bool,
) -> dict[str, object]:
    started_at = datetime.now(UTC)
    deadline = started_at + timedelta(seconds=duration_seconds) if duration_seconds is not None else None
    max_iterations = iterations if iterations is not None else (1 if duration_seconds is None else None)
    summaries: list[dict[str, object]] = []
    iteration = 0

    while True:
        iteration += 1
        collected_at = datetime.now(UTC)
        try:
            result = await _sync_live_weather_async(cfg, store, series_ticker=series_ticker)
            summaries.append({"iteration": iteration, "collected_at": collected_at.isoformat(), "status": "ok", **result})
        except WeatherAPIError as exc:
            if stop_on_error:
                raise
            summaries.append({"iteration": iteration, "collected_at": collected_at.isoformat(), "status": "error", "error": str(exc)})

        if max_iterations is not None and iteration >= max_iterations:
            break
        now = datetime.now(UTC)
        if deadline is not None and now >= deadline:
            break
        sleep_seconds = interval_seconds
        if deadline is not None:
            sleep_seconds = min(sleep_seconds, max(0, int((deadline - now).total_seconds())))
        if sleep_seconds <= 0:
            break
        await asyncio.sleep(sleep_seconds)

    finished_at = datetime.now(UTC)
    return {
        "series_ticker": series_ticker or cfg.universe.series_ticker,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "interval_seconds": interval_seconds,
        "requested_iterations": iterations,
        "duration_seconds": duration_seconds,
        "iterations_completed": len(summaries),
        "successful_iterations": sum(1 for item in summaries if item.get("status") == "ok"),
        "error_iterations": sum(1 for item in summaries if item.get("status") == "error"),
        "observations_saved": sum(int(item.get("observations_saved") or 0) for item in summaries),
        "forecasts_saved": sum(int(item.get("forecasts_saved") or 0) for item in summaries),
        "iterations": summaries,
    }


async def _live_fair_value_preview_async(
    cfg: AppConfig,
    store: SQLiteStore,
    *,
    series_ticker: str,
    refresh_markets: bool,
    max_markets: int | None,
) -> dict[str, object]:
    if refresh_markets:
        rest = KalshiRestClient(cfg)
        try:
            markets = await rest.get_markets(series_ticker=series_ticker, status="open")
        finally:
            await rest.aclose()
        store.save_markets(markets, series_ticker)
    else:
        markets = [
            market
            for market in store.list_markets(series_ticker)
            if market.get("status") in {"open", "active"}
        ]
    return build_live_fair_value_preview(
        cfg,
        store,
        markets,
        series_ticker=series_ticker,
        max_markets=max_markets,
    )


async def _live_weather_rank_async(
    cfg: AppConfig,
    store: SQLiteStore,
    *,
    series_ticker: str,
    refresh_markets: bool,
    refresh_orderbooks: bool,
    max_ladders: int | None,
    max_opportunities: int | None,
) -> dict[str, object]:
    rest = KalshiRestClient(cfg)
    fetched_at = datetime.now(UTC)
    try:
        if refresh_markets:
            markets = await rest.get_markets(series_ticker=series_ticker, status="open")
            store.save_markets(markets, series_ticker)
        else:
            markets = [
                market
                for market in store.list_markets(series_ticker)
                if market.get("status") in {"open", "active"}
            ]
        if refresh_orderbooks:
            enriched_markets = []
            for market in markets:
                try:
                    orderbook = await rest.get_market_orderbook(market["ticker"])
                    enriched_markets.append(attach_rest_orderbook_top(market, orderbook, fetched_at=fetched_at))
                except Exception as exc:  # noqa: BLE001 - report per-market depth gaps without aborting the whole rank.
                    payload = dict(market)
                    payload["orderbook_error"] = str(exc)
                    enriched_markets.append(payload)
            markets = enriched_markets
    finally:
        await rest.aclose()
    return build_live_weather_rank_report(
        cfg,
        store,
        markets,
        series_ticker=series_ticker,
        max_ladders=max_ladders,
        max_opportunities=max_opportunities,
    )


async def _monitor_live_weather_async(
    cfg: AppConfig,
    store: SQLiteStore,
    *,
    series_ticker: str,
    interval_seconds: int,
    iterations: int | None,
    duration_seconds: int | None,
    output_jsonl: Path,
    refresh_markets: bool,
    refresh_orderbooks: bool,
    max_ladders: int | None,
    max_opportunities: int | None,
    stop_on_error: bool,
) -> dict[str, object]:
    started_at = datetime.now(UTC)
    run_id = f"weather-monitor-{started_at.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    store.start_run(run_id, "weather-monitor", cfg)
    deadline = started_at + timedelta(seconds=duration_seconds) if duration_seconds is not None else None
    max_iterations = iterations if iterations is not None else (1 if duration_seconds is None else None)
    previous_metrics: dict[str, dict[str, object]] = {}
    snapshots: list[dict[str, object]] = []
    error_count = 0
    iteration = 0

    while True:
        iteration += 1
        try:
            report = await _live_weather_rank_async(
                cfg,
                store,
                series_ticker=series_ticker,
                refresh_markets=refresh_markets,
                refresh_orderbooks=refresh_orderbooks,
                max_ladders=max_ladders,
                max_opportunities=max_opportunities,
            )
            snapshot, previous_metrics = build_weather_monitor_snapshot(
                report,
                config=cfg,
                iteration=iteration,
                previous_metrics=previous_metrics,
            )
            row = {
                "type": "weather_live_monitor_snapshot",
                "run_id": run_id,
                "iteration": iteration,
                "created_at": datetime.now(UTC).isoformat(),
                "snapshot": snapshot,
                "report": report,
            }
            append_weather_monitor_jsonl(output_jsonl, row)
            store.record_run_event(run_id, "weather_live_monitor_snapshot", snapshot)
            snapshots.append(snapshot)
            typer.echo(render_weather_monitor_summary(snapshot))
        except Exception as exc:  # noqa: BLE001 - monitor mode should report recoverable polling failures.
            error_count += 1
            error_payload = {
                "iteration": iteration,
                "created_at": datetime.now(UTC).isoformat(),
                "series_ticker": series_ticker,
                "error": str(exc),
            }
            append_weather_monitor_jsonl(
                output_jsonl,
                {
                    "type": "weather_live_monitor_error",
                    "run_id": run_id,
                    **error_payload,
                },
            )
            store.record_run_event(run_id, "weather_live_monitor_error", error_payload, level="ERROR")
            typer.echo(f"{error_payload['created_at']} iter={iteration} error={exc}", err=True)
            if stop_on_error:
                summary = {
                    "run_id": run_id,
                    "series_ticker": series_ticker,
                    "started_at": started_at.isoformat(),
                    "finished_at": datetime.now(UTC).isoformat(),
                    "iterations_completed": len(snapshots),
                    "error_iterations": error_count,
                    "output_jsonl": str(output_jsonl),
                    "status": "error",
                }
                store.finish_run(run_id, summary)
                raise

        if max_iterations is not None and iteration >= max_iterations:
            break
        now = datetime.now(UTC)
        if deadline is not None and now >= deadline:
            break
        sleep_seconds = interval_seconds
        if deadline is not None:
            sleep_seconds = min(sleep_seconds, max(0, int((deadline - now).total_seconds())))
        if sleep_seconds <= 0:
            break
        await asyncio.sleep(sleep_seconds)

    finished_at = datetime.now(UTC)
    summary = {
        "run_id": run_id,
        "series_ticker": series_ticker,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "interval_seconds": interval_seconds,
        "requested_iterations": iterations,
        "duration_seconds": duration_seconds,
        "iterations_completed": len(snapshots),
        "error_iterations": error_count,
        "output_jsonl": str(output_jsonl),
        "last_snapshot": snapshots[-1] if snapshots else None,
        "status": "ok" if error_count == 0 else "completed_with_errors",
    }
    store.finish_run(run_id, summary)
    return summary


async def _weather_decision_audit_async(
    cfg: AppConfig,
    store: SQLiteStore,
    *,
    series_ticker: str,
    refresh_markets: bool,
    refresh_orderbooks: bool,
    max_ladders: int | None,
    max_opportunities: int | None,
    max_decisions: int | None,
) -> dict[str, object]:
    rank_report = await _live_weather_rank_async(
        cfg,
        store,
        series_ticker=series_ticker,
        refresh_markets=refresh_markets,
        refresh_orderbooks=refresh_orderbooks,
        max_ladders=max_ladders,
        max_opportunities=max_opportunities,
    )
    return build_weather_decision_audit_report(
        cfg,
        rank_report,
        max_decisions=max_decisions,
    )


async def _paper_trade_weather_async(
    cfg: AppConfig,
    store: SQLiteStore,
    *,
    series_ticker: str,
    interval_seconds: int,
    iterations: int | None,
    duration_seconds: int | None,
    output_jsonl: Path,
    refresh_markets: bool,
    refresh_orderbooks: bool,
    max_ladders: int | None,
    max_opportunities: int | None,
    max_decisions: int | None,
    reset_state: bool,
    stop_on_error: bool,
) -> dict[str, object]:
    started_at = datetime.now(UTC)
    run_id = f"weather-paper-{started_at.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    store.start_run(run_id, "weather-paper-trade", cfg)
    deadline = started_at + timedelta(seconds=duration_seconds) if duration_seconds is not None else None
    max_iterations = iterations if iterations is not None else (1 if duration_seconds is None else None)
    snapshots: list[dict[str, object]] = []
    state: dict[str, object] | None = None if reset_state else load_weather_paper_state(output_jsonl)
    resumed_positions = len((state or {}).get("positions") or {})
    error_count = 0
    iteration = 0

    if reset_state:
        reset_payload = {
            "type": "weather_paper_state_reset",
            "run_id": run_id,
            "series_ticker": series_ticker,
            "created_at": started_at.isoformat(),
            "reason": "manual_reset_state_option",
        }
        append_weather_paper_jsonl(output_jsonl, reset_payload)
        store.record_run_event(run_id, "weather_paper_state_reset", reset_payload)

    while True:
        iteration += 1
        try:
            audit_report = await _weather_decision_audit_async(
                cfg,
                store,
                series_ticker=series_ticker,
                refresh_markets=refresh_markets,
                refresh_orderbooks=refresh_orderbooks,
                max_ladders=max_ladders,
                max_opportunities=max_opportunities,
                max_decisions=max_decisions,
            )
            snapshot, state = apply_weather_paper_decisions(
                cfg,
                audit_report,
                state,
                run_id=run_id,
                iteration=iteration,
            )
            row = {
                "type": "weather_paper_trade_snapshot",
                "run_id": run_id,
                "iteration": iteration,
                "created_at": datetime.now(UTC).isoformat(),
                "snapshot": snapshot,
                "paper_state": state,
                "audit_report": audit_report,
            }
            append_weather_paper_jsonl(output_jsonl, row)
            store.record_run_event(run_id, "weather_paper_trade_snapshot", snapshot)
            snapshots.append(snapshot)
            typer.echo(render_weather_paper_summary(snapshot))
        except Exception as exc:  # noqa: BLE001 - paper mode should keep diagnostics alive unless requested otherwise.
            error_count += 1
            error_payload = {
                "iteration": iteration,
                "created_at": datetime.now(UTC).isoformat(),
                "series_ticker": series_ticker,
                "error": str(exc),
            }
            append_weather_paper_jsonl(
                output_jsonl,
                {
                    "type": "weather_paper_trade_error",
                    "run_id": run_id,
                    **error_payload,
                },
            )
            store.record_run_event(run_id, "weather_paper_trade_error", error_payload, level="ERROR")
            typer.echo(f"{error_payload['created_at']} iter={iteration} error={exc}", err=True)
            if stop_on_error:
                summary = {
                    "run_id": run_id,
                    "series_ticker": series_ticker,
                    "started_at": started_at.isoformat(),
                    "finished_at": datetime.now(UTC).isoformat(),
                    "iterations_completed": len(snapshots),
                    "error_iterations": error_count,
                    "output_jsonl": str(output_jsonl),
                    "reset_state": reset_state,
                    "resumed_active_positions": resumed_positions,
                    "status": "error",
                    "final_state": state,
                }
                store.finish_run(run_id, summary)
                raise

        if max_iterations is not None and iteration >= max_iterations:
            break
        now = datetime.now(UTC)
        if deadline is not None and now >= deadline:
            break
        sleep_seconds = interval_seconds
        if deadline is not None:
            sleep_seconds = min(sleep_seconds, max(0, int((deadline - now).total_seconds())))
        if sleep_seconds <= 0:
            break
        await asyncio.sleep(sleep_seconds)

    finished_at = datetime.now(UTC)
    summary = {
        "run_id": run_id,
        "series_ticker": series_ticker,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "interval_seconds": interval_seconds,
        "requested_iterations": iterations,
        "duration_seconds": duration_seconds,
        "iterations_completed": len(snapshots),
        "error_iterations": error_count,
        "output_jsonl": str(output_jsonl),
        "reset_state": reset_state,
        "resumed_active_positions": resumed_positions,
        "last_snapshot": snapshots[-1] if snapshots else None,
        "final_state": state,
        "status": "ok" if error_count == 0 else "completed_with_errors",
    }
    store.finish_run(run_id, summary)
    return summary


async def _sync_climate_async(
    cfg: AppConfig,
    store: SQLiteStore,
    *,
    series_ticker: str | None,
    start: date,
    end: date,
) -> dict[str, object]:
    mappings = _weather_mappings(cfg, series_ticker)
    store.save_weather_station_mappings(station_mapping_from_config(mapping) for mapping in mappings)
    client = NOAAClimateClient(cfg.weather)
    records = []
    try:
        for mapping in mappings:
            records.extend(await client.daily_climate(mapping, start=start, end=end))
    finally:
        await client.aclose()
    store.save_climate_daily(records)
    return {
        "series": [mapping.series_ticker for mapping in mappings],
        "records_saved": len(records),
        "stations": [mapping.noaa_station_id for mapping in mappings],
        "start": start.isoformat(),
        "end": end.isoformat(),
    }


@app.command()
def doctor(config: Path = typer.Option(..., exists=True, readable=True)) -> None:
    cfg, store = _load_runtime(config)
    try:
        typer.echo(json.dumps({"config_loaded": True, "database": str(cfg.storage.database_path)}, indent=2))
        if cfg.kalshi.api_key_id and cfg.kalshi.private_key_path:
            typer.echo(json.dumps(asyncio.run(_doctor_auth_payload(cfg)), indent=2))
        else:
            typer.echo(json.dumps({"auth": "missing_credentials", "mode": "public-only dry run available"}, indent=2))
        typer.echo(json.dumps(_build_preflight_payload(cfg, config, "demo"), indent=2))
    finally:
        store.close()


@app.command()
def backfill(
    config: Path = typer.Option(..., exists=True, readable=True),
    days: int = typer.Option(30, min=1),
    start: str | None = typer.Option(None, help="YYYY-MM-DD"),
    end: str | None = typer.Option(None, help="YYYY-MM-DD"),
) -> None:
    cfg, store = _load_runtime(config)
    try:
        summary = asyncio.run(
            _run_backfill_async(
                cfg,
                store,
                start=_parse_date(start),
                end=_parse_date(end),
                days=days,
            )
        )
        typer.echo(json.dumps(summary, indent=2))
    finally:
        store.close()


@weather_app.command("sync-live")
def weather_sync_live(
    config: Path = typer.Option(..., exists=True, readable=True),
    series_ticker: str | None = typer.Option(None, help="Configured weather series ticker, e.g. KXHIGHNY"),
) -> None:
    cfg, store = _load_runtime(config)
    try:
        try:
            summary = asyncio.run(_sync_live_weather_async(cfg, store, series_ticker=series_ticker))
        except WeatherAPIError as exc:
            raise typer.BadParameter(str(exc)) from exc
        typer.echo(json.dumps(summary, indent=2))
    finally:
        store.close()


@weather_app.command("collect-live")
def weather_collect_live(
    config: Path = typer.Option(..., exists=True, readable=True),
    series_ticker: str | None = typer.Option(None, help="Configured weather series ticker, e.g. KXHIGHNY"),
    interval_seconds: int = typer.Option(900, min=60, help="Seconds between NWS snapshot syncs"),
    iterations: int | None = typer.Option(None, min=1, help="Number of snapshots to collect. Defaults to 1 unless duration is set."),
    duration_seconds: int | None = typer.Option(None, min=1, help="Run until this duration elapses"),
    stop_on_error: bool = typer.Option(False, help="Stop the collection loop on the first NWS API error"),
) -> None:
    cfg, store = _load_runtime(config)
    try:
        summary = asyncio.run(
            _collect_live_weather_async(
                cfg,
                store,
                series_ticker=series_ticker,
                interval_seconds=interval_seconds,
                iterations=iterations,
                duration_seconds=duration_seconds,
                stop_on_error=stop_on_error,
            )
        )
        typer.echo(json.dumps(summary, indent=2))
    finally:
        store.close()


@weather_app.command("collection-health")
def weather_collection_health(
    config: Path = typer.Option(..., exists=True, readable=True),
    series_ticker: str | None = typer.Option(None, help="Kalshi weather series ticker. Defaults to universe.series_ticker."),
    output: Path | None = typer.Option(None, help="Optional JSON report output path"),
    monitor_jsonl: Path | None = typer.Option(None, help="Monitor JSONL to inspect. Defaults to data/weather_live_monitor_{series}.jsonl"),
    paper_jsonl: Path | None = typer.Option(None, help="Paper JSONL to inspect. Defaults to data/weather_paper_trade_{series}.jsonl"),
    lookback_hours: int = typer.Option(48, min=1, help="Coverage window to inspect"),
    max_observation_gap_minutes: int = typer.Option(180, min=1),
    max_forecast_gap_minutes: int = typer.Option(720, min=1),
    max_monitor_gap_minutes: int = typer.Option(30, min=1),
    max_paper_gap_minutes: int = typer.Option(30, min=1),
    max_market_cache_age_minutes: int = typer.Option(60, min=1),
    max_examples: int = typer.Option(10, min=0),
) -> None:
    cfg, store = _load_runtime(config)
    target_series = series_ticker or cfg.universe.series_ticker
    target_monitor = monitor_jsonl or Path(f"data/weather_live_monitor_{target_series.lower()}.jsonl")
    target_paper = paper_jsonl or Path(f"data/weather_paper_trade_{target_series.lower()}.jsonl")
    try:
        report = build_weather_collection_health_report(
            cfg,
            store,
            series_ticker=target_series,
            monitor_jsonl=target_monitor,
            paper_jsonl=target_paper,
            health_config=WeatherCollectionHealthConfig(
                lookback_hours=lookback_hours,
                max_observation_gap_minutes=max_observation_gap_minutes,
                max_forecast_gap_minutes=max_forecast_gap_minutes,
                max_monitor_gap_minutes=max_monitor_gap_minutes,
                max_paper_gap_minutes=max_paper_gap_minutes,
                max_market_cache_age_minutes=max_market_cache_age_minutes,
                max_examples=max_examples,
            ),
        )
        if output is not None:
            report.setdefault("outputs", {})["report"] = str(output)
            write_weather_collection_health_report(report, output)
        typer.echo(json.dumps(report, indent=2))
    finally:
        store.close()


@weather_app.command("nws-feature-coverage")
def weather_nws_feature_coverage(
    config: Path = typer.Option(..., exists=True, readable=True),
    series_ticker: str | None = typer.Option(None, help="Kalshi weather series ticker. Defaults to universe.series_ticker."),
    output: Path | None = typer.Option(None, help="Optional JSON report output path"),
    include_events: bool = typer.Option(False, help="Include per-event feature coverage rows"),
    observation_lookback_hours: int = typer.Option(6, min=1, max=48),
) -> None:
    cfg, store = _load_runtime(config)
    try:
        report = build_nws_feature_coverage_report(
            store,
            series_ticker=series_ticker or cfg.universe.series_ticker,
            config=NWSFeatureConfig(observation_lookback_hours=observation_lookback_hours),
            include_events=include_events,
        )
        if output is not None:
            report.setdefault("outputs", {})["report"] = str(output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        typer.echo(json.dumps(report, indent=2))
    finally:
        store.close()


@weather_app.command("sync-climate")
def weather_sync_climate(
    config: Path = typer.Option(..., exists=True, readable=True),
    series_ticker: str | None = typer.Option(None, help="Configured weather series ticker, e.g. KXHIGHNY"),
    days: int = typer.Option(365, min=1),
    start: str | None = typer.Option(None, help="YYYY-MM-DD"),
    end: str | None = typer.Option(None, help="YYYY-MM-DD"),
) -> None:
    cfg, store = _load_runtime(config)
    end_date = _parse_date(end) or datetime.now(UTC).date()
    start_date = _parse_date(start) or (end_date - timedelta(days=days))
    try:
        try:
            summary = asyncio.run(
                _sync_climate_async(
                    cfg,
                    store,
                    series_ticker=series_ticker,
                    start=start_date,
                    end=end_date,
                )
            )
        except WeatherAPIError as exc:
            raise typer.BadParameter(str(exc)) from exc
        typer.echo(json.dumps(summary, indent=2))
    finally:
        store.close()


@weather_app.command("sync-settlement")
def weather_sync_settlement(
    config: Path = typer.Option(..., exists=True, readable=True),
    series_ticker: str | None = typer.Option(None, help="Kalshi weather series ticker. Defaults to universe.series_ticker."),
) -> None:
    cfg, store = _load_runtime(config)
    resolver = SettlementMetadataResolver(cfg.weather)
    target_series = series_ticker or cfg.universe.series_ticker
    try:
        markets = store.list_markets(target_series)
        store.save_weather_station_mappings(resolver.station_mappings())
        metadata = resolver.parse_markets(markets)
        store.save_market_settlement_metadata(metadata)
        typer.echo(
            json.dumps(
                {
                    "series_ticker": target_series,
                    "markets_scanned": len(markets),
                    "settlement_rows_saved": len(metadata),
                    "sample": [
                        {
                            "ticker": item.ticker,
                            "target_date": item.target_date.isoformat(),
                            "station_name": item.station_name,
                            "nws_station_id": item.nws_station_id,
                            "noaa_station_id": item.noaa_station_id,
                            "last_trading_time_local": item.last_trading_time_local.isoformat()
                            if item.last_trading_time_local
                            else None,
                            "predicate": item.predicate.type.value,
                            "lower_f": str(item.predicate.lower_f) if item.predicate.lower_f is not None else None,
                            "upper_f": str(item.predicate.upper_f) if item.predicate.upper_f is not None else None,
                        }
                        for item in metadata[:5]
                    ],
                },
                indent=2,
            )
        )
    finally:
        store.close()


@weather_app.command("validate-settlement")
def weather_validate_settlement(
    config: Path = typer.Option(..., exists=True, readable=True),
    series_ticker: str | None = typer.Option(None, help="Kalshi weather series ticker. Defaults to universe.series_ticker."),
    include_rows: bool = typer.Option(False, help="Include every validated/problem row in the JSON output"),
    max_examples: int = typer.Option(20, min=0, help="Maximum mismatch/problem examples to include"),
) -> None:
    cfg, store = _load_runtime(config)
    try:
        report = build_settlement_validation_report(
            store,
            series_ticker=series_ticker or cfg.universe.series_ticker,
            include_rows=include_rows,
            max_examples=max_examples,
        )
        typer.echo(json.dumps(report, indent=2))
    finally:
        store.close()


@weather_app.command("validate-ladders")
def weather_validate_ladders(
    config: Path = typer.Option(..., exists=True, readable=True),
    series_ticker: str | None = typer.Option(None, help="Kalshi weather series ticker. Defaults to universe.series_ticker."),
    include_ladders: bool = typer.Option(False, help="Include every finalized ladder in the JSON output"),
    only_problems: bool = typer.Option(True, help="Show problem ladders in examples instead of all ladders"),
    max_examples: int = typer.Option(20, min=0, help="Maximum ladder examples to include"),
) -> None:
    cfg, store = _load_runtime(config)
    try:
        report = build_ladder_settlement_report(
            store,
            series_ticker=series_ticker or cfg.universe.series_ticker,
            include_ladders=include_ladders,
            only_problems=only_problems,
            max_examples=max_examples,
        )
        typer.echo(json.dumps(report, indent=2))
    finally:
        store.close()


@weather_app.command("build-dataset")
def weather_build_dataset(
    config: Path = typer.Option(..., exists=True, readable=True),
    series_ticker: str | None = typer.Option(None, help="Kalshi weather series ticker. Defaults to universe.series_ticker."),
    output: Path | None = typer.Option(None, help="Optional JSONL output path"),
    rows: str = typer.Option("contracts", help="Rows to write when output is set: contracts, events, or both"),
    include_rows: bool = typer.Option(False, help="Include event and contract rows in stdout JSON"),
) -> None:
    if rows not in DATASET_ROW_TYPES:
        raise typer.BadParameter(f"Rows must be one of: {', '.join(sorted(DATASET_ROW_TYPES))}")

    cfg, store = _load_runtime(config)
    try:
        dataset = build_weather_training_dataset(
            store,
            series_ticker=series_ticker or cfg.universe.series_ticker,
            include_rows=include_rows or output is not None,
        )
        payload = dataset if include_rows else {"summary": dataset["summary"]}
        if output is not None:
            rows_written = write_weather_training_dataset(dataset, output, row_type=rows)
            payload["summary"]["output"] = str(output)
            payload["summary"]["output_row_type"] = rows
            payload["summary"]["output_rows_written"] = rows_written
        typer.echo(json.dumps(payload, indent=2))
    finally:
        store.close()


@weather_app.command("train-fair-value")
def weather_train_fair_value(
    config: Path = typer.Option(..., exists=True, readable=True),
    series_ticker: str | None = typer.Option(None, help="Kalshi weather series ticker. Defaults to universe.series_ticker."),
    output: Path | None = typer.Option(None, help="Optional JSON report output path"),
    predictions_output: Path | None = typer.Option(None, help="Optional JSONL output path for holdout predictions"),
    include_predictions: bool = typer.Option(False, help="Include holdout predictions in stdout/report JSON"),
    seasonal_window_days: int = typer.Option(45, min=1, max=183),
    min_history_samples: int = typer.Option(30, min=1),
    oos_fraction: float = typer.Option(0.25, min=0.05, max=0.9),
    calibration_bins: int = typer.Option(10, min=2, max=50),
    walk_forward_folds: int = typer.Option(4, min=1, max=20),
) -> None:
    cfg, store = _load_runtime(config)
    try:
        report = build_offline_fair_value_report(
            store,
            series_ticker=series_ticker or cfg.universe.series_ticker,
            config=FairValueModelConfig(
                seasonal_window_days=seasonal_window_days,
                min_history_samples=min_history_samples,
                oos_fraction=oos_fraction,
                calibration_bins=calibration_bins,
                walk_forward_folds=walk_forward_folds,
            ),
            include_predictions=include_predictions or predictions_output is not None,
        )
        holdout_predictions = report.get("predictions", [])
        walk_forward_predictions = report.get("walk_forward_predictions", [])
        if not include_predictions:
            report.pop("predictions", None)
            report.pop("walk_forward_predictions", None)
        if predictions_output is not None:
            rows_written = write_fair_value_predictions(holdout_predictions, predictions_output)
            report.setdefault("outputs", {})["predictions"] = str(predictions_output)
            report["outputs"]["prediction_rows_written"] = rows_written
        if include_predictions and walk_forward_predictions:
            report["walk_forward_predictions"] = walk_forward_predictions
        if output is not None:
            report.setdefault("outputs", {})["report"] = str(output)
            write_fair_value_report(report, output)
        typer.echo(json.dumps(report, indent=2))
    finally:
        store.close()


@weather_app.command("evaluate-nws-fair-value")
def weather_evaluate_nws_fair_value(
    config: Path = typer.Option(..., exists=True, readable=True),
    series_ticker: str | None = typer.Option(None, help="Kalshi weather series ticker. Defaults to universe.series_ticker."),
    output: Path | None = typer.Option(None, help="Optional JSON report output path"),
    predictions_output: Path | None = typer.Option(None, help="Optional JSONL output path for enhanced predictions"),
    include_predictions: bool = typer.Option(False, help="Include baseline/enhanced predictions in stdout/report JSON"),
    seasonal_window_days: int = typer.Option(45, min=1, max=183),
    min_history_samples: int = typer.Option(30, min=1),
    oos_fraction: float = typer.Option(0.25, min=0.05, max=0.9),
    calibration_bins: int = typer.Option(10, min=2, max=50),
    nws_min_feature_train_events: int = typer.Option(30, min=1),
    observation_lookback_hours: int = typer.Option(6, min=1, max=48),
) -> None:
    cfg, store = _load_runtime(config)
    try:
        report = build_nws_enhanced_fair_value_report(
            store,
            series_ticker=series_ticker or cfg.universe.series_ticker,
            config=FairValueModelConfig(
                seasonal_window_days=seasonal_window_days,
                min_history_samples=min_history_samples,
                oos_fraction=oos_fraction,
                calibration_bins=calibration_bins,
                nws_min_feature_train_events=nws_min_feature_train_events,
            ),
            feature_config=NWSFeatureConfig(observation_lookback_hours=observation_lookback_hours),
            include_predictions=include_predictions or predictions_output is not None,
        )
        enhanced_predictions = report.get("enhanced_predictions", [])
        if not include_predictions:
            report.pop("baseline_predictions", None)
            report.pop("enhanced_predictions", None)
        if predictions_output is not None:
            rows_written = write_fair_value_predictions(enhanced_predictions, predictions_output)
            report.setdefault("outputs", {})["enhanced_predictions"] = str(predictions_output)
            report["outputs"]["enhanced_prediction_rows_written"] = rows_written
        if output is not None:
            report.setdefault("outputs", {})["report"] = str(output)
            write_fair_value_report(report, output)
        typer.echo(json.dumps(report, indent=2))
    finally:
        store.close()


@weather_app.command("preview-live-fair-value")
def weather_preview_live_fair_value(
    config: Path = typer.Option(..., exists=True, readable=True),
    series_ticker: str | None = typer.Option(None, help="Kalshi weather series ticker. Defaults to universe.series_ticker."),
    output: Path | None = typer.Option(None, help="Optional JSON report output path"),
    refresh_markets: bool = typer.Option(True, help="Fetch current open markets before previewing"),
    max_markets: int | None = typer.Option(None, min=1, help="Maximum preview rows to return"),
) -> None:
    cfg, store = _load_runtime(config)
    target_series = series_ticker or cfg.universe.series_ticker
    try:
        report = asyncio.run(
            _live_fair_value_preview_async(
                cfg,
                store,
                series_ticker=target_series,
                refresh_markets=refresh_markets,
                max_markets=max_markets,
            )
        )
        if output is not None:
            report.setdefault("outputs", {})["report"] = str(output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        typer.echo(json.dumps(report, indent=2))
    finally:
        store.close()


@weather_app.command("rank-live-weather")
def weather_rank_live_weather(
    config: Path = typer.Option(..., exists=True, readable=True),
    series_ticker: str | None = typer.Option(None, help="Kalshi weather series ticker. Defaults to universe.series_ticker."),
    output: Path | None = typer.Option(None, help="Optional JSON report output path"),
    refresh_markets: bool = typer.Option(True, help="Fetch current open markets before ranking"),
    refresh_orderbooks: bool = typer.Option(True, help="Fetch current order books for depth and passive queue diagnostics"),
    max_ladders: int | None = typer.Option(None, min=1, help="Maximum ladders to return"),
    max_opportunities: int | None = typer.Option(None, min=1, help="Maximum ranked opportunities to return"),
) -> None:
    cfg, store = _load_runtime(config)
    target_series = series_ticker or cfg.universe.series_ticker
    try:
        report = asyncio.run(
            _live_weather_rank_async(
                cfg,
                store,
                series_ticker=target_series,
                refresh_markets=refresh_markets,
                refresh_orderbooks=refresh_orderbooks,
                max_ladders=max_ladders,
                max_opportunities=max_opportunities,
            )
        )
        if output is not None:
            report.setdefault("outputs", {})["report"] = str(output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        typer.echo(json.dumps(report, indent=2))
    finally:
        store.close()


@weather_app.command("decision-audit")
def weather_decision_audit(
    config: Path = typer.Option(..., exists=True, readable=True),
    series_ticker: str | None = typer.Option(None, help="Kalshi weather series ticker. Defaults to universe.series_ticker."),
    output: Path | None = typer.Option(None, help="Optional JSON report output path"),
    refresh_markets: bool = typer.Option(True, help="Fetch current open markets before auditing"),
    refresh_orderbooks: bool = typer.Option(True, help="Fetch current order books before auditing"),
    max_ladders: int | None = typer.Option(None, min=1, help="Maximum ladders to include in the source rank report"),
    max_opportunities: int | None = typer.Option(None, min=1, help="Maximum ranked opportunities to include in the source rank report"),
    max_decisions: int | None = typer.Option(None, min=1, help="Maximum decision rows to return"),
) -> None:
    cfg, store = _load_runtime(config)
    target_series = series_ticker or cfg.universe.series_ticker
    try:
        report = asyncio.run(
            _weather_decision_audit_async(
                cfg,
                store,
                series_ticker=target_series,
                refresh_markets=refresh_markets,
                refresh_orderbooks=refresh_orderbooks,
                max_ladders=max_ladders,
                max_opportunities=max_opportunities,
                max_decisions=max_decisions,
            )
        )
        if output is not None:
            report.setdefault("outputs", {})["report"] = str(output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        typer.echo(json.dumps(report, indent=2))
    finally:
        store.close()


@weather_app.command("monitor-live-weather")
def weather_monitor_live_weather(
    config: Path = typer.Option(..., exists=True, readable=True),
    series_ticker: str | None = typer.Option(None, help="Kalshi weather series ticker. Defaults to universe.series_ticker."),
    output_jsonl: Path | None = typer.Option(None, help="JSONL file receiving one full rank snapshot per iteration"),
    interval_seconds: int = typer.Option(180, min=1, help="Seconds between diagnostics iterations"),
    iterations: int | None = typer.Option(None, min=1, help="Optional fixed iteration count"),
    duration_seconds: int | None = typer.Option(None, min=1, help="Optional total runtime in seconds"),
    refresh_markets: bool = typer.Option(True, help="Fetch current open markets each iteration"),
    refresh_orderbooks: bool = typer.Option(True, help="Fetch current order books each iteration"),
    max_ladders: int | None = typer.Option(None, min=1, help="Maximum ladders to include in each rank report"),
    max_opportunities: int | None = typer.Option(None, min=1, help="Maximum opportunities to include in each rank report"),
    stop_on_error: bool = typer.Option(False, help="Stop immediately if an iteration fails"),
) -> None:
    cfg, store = _load_runtime(config)
    target_series = series_ticker or cfg.universe.series_ticker
    target_output = output_jsonl or Path(f"data/weather_live_monitor_{target_series.lower()}.jsonl")
    try:
        summary = asyncio.run(
            _monitor_live_weather_async(
                cfg,
                store,
                series_ticker=target_series,
                interval_seconds=interval_seconds,
                iterations=iterations,
                duration_seconds=duration_seconds,
                output_jsonl=target_output,
                refresh_markets=refresh_markets,
                refresh_orderbooks=refresh_orderbooks,
                max_ladders=max_ladders,
                max_opportunities=max_opportunities,
                stop_on_error=stop_on_error,
            )
        )
        typer.echo(json.dumps(summary, indent=2))
    finally:
        store.close()


@weather_app.command("paper-trade-weather")
def weather_paper_trade_weather(
    config: Path = typer.Option(..., exists=True, readable=True),
    series_ticker: str | None = typer.Option(None, help="Kalshi weather series ticker. Defaults to universe.series_ticker."),
    output_jsonl: Path | None = typer.Option(None, help="JSONL file receiving one paper snapshot and source audit report per iteration"),
    interval_seconds: int = typer.Option(180, min=1, help="Seconds between paper-trading iterations"),
    iterations: int | None = typer.Option(None, min=1, help="Optional fixed iteration count"),
    duration_seconds: int | None = typer.Option(None, min=1, help="Optional total runtime in seconds"),
    refresh_markets: bool = typer.Option(True, help="Fetch current open markets each iteration"),
    refresh_orderbooks: bool = typer.Option(True, help="Fetch current order books each iteration"),
    max_ladders: int | None = typer.Option(None, min=1, help="Maximum ladders to include in each source rank report"),
    max_opportunities: int | None = typer.Option(None, min=1, help="Maximum ranked opportunities to include in each source rank report"),
    max_decisions: int | None = typer.Option(None, min=1, help="Maximum decision rows to paper-simulate"),
    reset_state: bool = typer.Option(False, help="Append a reset marker and start paper state from flat"),
    stop_on_error: bool = typer.Option(False, help="Stop immediately if an iteration fails"),
) -> None:
    cfg, store = _load_runtime(config)
    target_series = series_ticker or cfg.universe.series_ticker
    target_output = output_jsonl or Path(f"data/weather_paper_trade_{target_series.lower()}.jsonl")
    try:
        summary = asyncio.run(
            _paper_trade_weather_async(
                cfg,
                store,
                series_ticker=target_series,
                interval_seconds=interval_seconds,
                iterations=iterations,
                duration_seconds=duration_seconds,
                output_jsonl=target_output,
                refresh_markets=refresh_markets,
                refresh_orderbooks=refresh_orderbooks,
                max_ladders=max_ladders,
                max_opportunities=max_opportunities,
                max_decisions=max_decisions,
                reset_state=reset_state,
                stop_on_error=stop_on_error,
            )
        )
        typer.echo(json.dumps(summary, indent=2))
    finally:
        store.close()


@weather_app.command("paper-status")
def weather_paper_status(
    config: Path = typer.Option(..., exists=True, readable=True),
    series_ticker: str | None = typer.Option(None, help="Kalshi weather series ticker. Defaults to universe.series_ticker."),
    input_jsonl: Path | None = typer.Option(None, help="Paper JSONL file to inspect"),
    output: Path | None = typer.Option(None, help="Optional JSON status output path"),
    json_output: bool = typer.Option(False, "--json", help="Print full JSON status instead of a compact status line"),
) -> None:
    cfg = AppConfig.load(config)
    target_series = series_ticker or cfg.universe.series_ticker
    target_input = input_jsonl or Path(f"data/weather_paper_trade_{target_series.lower()}.jsonl")
    status = build_weather_paper_status(target_input, series_ticker=target_series)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(status, indent=2), encoding="utf-8")
    if json_output:
        typer.echo(json.dumps(status, indent=2))
    else:
        typer.echo(render_weather_paper_status(status))


@weather_app.command("paper-report")
def weather_paper_report(
    config: Path = typer.Option(..., exists=True, readable=True),
    series_ticker: str | None = typer.Option(None, help="Kalshi weather series ticker. Defaults to universe.series_ticker."),
    input_jsonl: Path | None = typer.Option(None, help="Paper JSONL ledger to report on"),
    output: Path | None = typer.Option(None, help="Optional JSON report output path"),
    include_rows: bool = typer.Option(False, help="Include full order/fill/entry/equity rows in the JSON report"),
    max_examples: int = typer.Option(20, min=0, help="Maximum example rows to include per section"),
) -> None:
    cfg, store = _load_runtime(config)
    target_series = series_ticker or cfg.universe.series_ticker
    target_input = input_jsonl or Path(f"data/weather_paper_trade_{target_series.lower()}.jsonl")
    try:
        report = build_weather_paper_report(
            store,
            series_ticker=target_series,
            input_jsonl=target_input,
            include_rows=include_rows,
            max_examples=max_examples,
        )
        if output is not None:
            report.setdefault("outputs", {})["report"] = str(output)
            write_weather_paper_report(report, output)
        typer.echo(json.dumps(report, indent=2))
    finally:
        store.close()


@weather_app.command("readiness-report")
def weather_readiness_report(
    config: Path = typer.Option(..., exists=True, readable=True),
    series_ticker: str | None = typer.Option(None, help="Kalshi weather series ticker. Defaults to universe.series_ticker."),
    output: Path | None = typer.Option(None, help="Optional JSON report output path"),
    paper_jsonl: Path | None = typer.Option(None, help="Paper JSONL ledger. Defaults to data/weather_paper_trade_{series}.jsonl"),
    decision_audit_input: Path | None = typer.Option(None, help="Decision audit JSON. Defaults to data/weather_decision_audit_{series}.json if present"),
    include_subreports: bool = typer.Option(False, help="Embed NWS, paper, and decision-audit subreports"),
    min_trusted_events: int = typer.Option(60, min=1),
    min_trainable_contracts: int = typer.Option(200, min=1),
    min_nws_feature_events: int = typer.Option(30, min=1),
    min_paper_entries: int = typer.Option(20, min=1),
    min_trusted_settled_paper_entries: int = typer.Option(20, min=1),
    min_paper_hit_rate: float = typer.Option(0.52, min=0.0, max=1.0),
    max_paper_drawdown_dollars: str = typer.Option("50.00", help="Maximum tolerated paper drawdown in dollars"),
    require_enhanced_beats_baseline: bool = typer.Option(True, help="Require NWS-enhanced OOS Brier score to beat baseline"),
    seasonal_window_days: int = typer.Option(45, min=1, max=183),
    min_history_samples: int = typer.Option(30, min=1),
    oos_fraction: float = typer.Option(0.25, min=0.05, max=0.9),
    calibration_bins: int = typer.Option(10, min=2, max=50),
    nws_min_feature_train_events: int = typer.Option(30, min=1),
    observation_lookback_hours: int = typer.Option(6, min=1, max=48),
) -> None:
    cfg, store = _load_runtime(config)
    target_series = series_ticker or cfg.universe.series_ticker
    target_paper = paper_jsonl or Path(f"data/weather_paper_trade_{target_series.lower()}.jsonl")
    target_decision_audit = decision_audit_input
    if target_decision_audit is None:
        candidate = Path(f"data/weather_decision_audit_{target_series.lower()}.json")
        target_decision_audit = candidate if candidate.exists() else None
    try:
        try:
            max_drawdown = Decimal(max_paper_drawdown_dollars)
        except Exception as exc:
            raise typer.BadParameter("max-paper-drawdown-dollars must be a decimal amount") from exc
        report = build_weather_readiness_report(
            cfg,
            store,
            series_ticker=target_series,
            paper_jsonl=target_paper,
            decision_audit_input=target_decision_audit,
            thresholds=WeatherReadinessThresholds(
                min_trusted_events=min_trusted_events,
                min_trainable_contracts=min_trainable_contracts,
                min_nws_feature_events=min_nws_feature_events,
                require_enhanced_beats_baseline=require_enhanced_beats_baseline,
                min_paper_entries=min_paper_entries,
                min_trusted_settled_paper_entries=min_trusted_settled_paper_entries,
                min_paper_hit_rate=min_paper_hit_rate,
                max_paper_drawdown_dollars=max_drawdown,
            ),
            fair_value_config=FairValueModelConfig(
                seasonal_window_days=seasonal_window_days,
                min_history_samples=min_history_samples,
                oos_fraction=oos_fraction,
                calibration_bins=calibration_bins,
                nws_min_feature_train_events=nws_min_feature_train_events,
            ),
            feature_config=NWSFeatureConfig(observation_lookback_hours=observation_lookback_hours),
            include_subreports=include_subreports,
        )
        if output is not None:
            report.setdefault("outputs", {})["report"] = str(output)
            write_weather_readiness_report(report, output)
        typer.echo(json.dumps(report, indent=2))
    finally:
        store.close()


@app.command("order-probe")
def order_probe(
    config: Path = typer.Option(..., exists=True, readable=True),
    ticker: str = typer.Option(..., help="Exact Kalshi market ticker to probe"),
    side: Side = typer.Option(..., help="Contract side to bid for: yes or no"),
    price: str = typer.Option(..., help="Passive bid price in dollars, e.g. 0.01"),
    count: str = typer.Option("1.00", help="Probe size, capped at 1 contract"),
    min_away_cents: int = typer.Option(1, min=0, help="Minimum cents below the current ask"),
    output: Path | None = typer.Option(None, help="Optional JSON report output path"),
) -> None:
    cfg, store = _load_runtime(config)
    try:
        try:
            price_decimal = Decimal(price)
            count_decimal = Decimal(count)
        except Exception as exc:
            raise typer.BadParameter("price and count must be decimal numbers") from exc
        try:
            report = asyncio.run(
                _order_probe_async(
                    cfg,
                    store,
                    ticker=ticker,
                    side=side,
                    price=price_decimal,
                    count_fp=count_decimal,
                    min_away_cents=min_away_cents,
                )
            )
        except OrderProbeError as exc:
            raise typer.BadParameter(str(exc)) from exc
        if output is not None:
            report.setdefault("outputs", {})["report"] = str(output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        typer.echo(json.dumps(report, indent=2))
    finally:
        store.close()


@app.command()
def backtest(
    config: Path = typer.Option(..., exists=True, readable=True),
    start: str = typer.Option(..., help="YYYY-MM-DD"),
    end: str = typer.Option(..., help="YYYY-MM-DD"),
) -> None:
    cfg, store = _load_runtime(config)
    try:
        result = Backtester(cfg, store).run(_parse_date(start), _parse_date(end))
        typer.echo(json.dumps(result.summary, indent=2))
    finally:
        store.close()


@app.command()
def run(
    config: Path = typer.Option(..., exists=True, readable=True),
    mode: str = typer.Option("dry-run", help="dry-run, demo, or prod"),
    duration_seconds: int | None = typer.Option(None, min=1),
) -> None:
    cfg, store = _load_runtime(config)
    try:
        selected_mode = _normalize_mode(mode)
        if selected_mode in {"demo", "prod"} and not (cfg.kalshi.api_key_id and cfg.kalshi.private_key_path):
            raise typer.BadParameter(f"{selected_mode} mode requires Kalshi API credentials")
        if selected_mode == "prod" and not cfg.kalshi.allow_live_orders:
            raise typer.BadParameter("Production mode requires kalshi.allow_live_orders=true")
        summary = asyncio.run(BotRunner(cfg, store).run(mode=selected_mode, duration_seconds=duration_seconds))
        typer.echo(json.dumps(summary, indent=2))
    finally:
        store.close()


@app.command()
def report(
    config: Path = typer.Option(..., exists=True, readable=True),
    limit: int = typer.Option(20, min=1),
    alerts_limit: int = typer.Option(20, min=1),
) -> None:
    cfg, store = _load_runtime(config)
    try:
        typer.echo(
            json.dumps(
                build_report(
                    store,
                    limit=limit,
                    alert_limit=alerts_limit,
                    stale_after_seconds=cfg.ops.alerts.stale_run_after_seconds,
                ),
                indent=2,
            )
        )
    finally:
        store.close()


@app.command()
def preflight(
    config: Path = typer.Option(..., exists=True, readable=True),
    mode: str = typer.Option("demo", help="dry-run, demo, or prod"),
) -> None:
    cfg = AppConfig.load(config)
    configure_logging(cfg.logging.level, cfg.logging.json_output)
    typer.echo(json.dumps(_build_preflight_payload(cfg, config, _normalize_mode(mode)), indent=2))


@app.command()
def supervisor(
    config: Path = typer.Option(..., exists=True, readable=True),
    mode: str = typer.Option("demo", help="dry-run, demo, or prod"),
    format: str = typer.Option("launchd", help="launchd or systemd"),
    output: Path | None = typer.Option(None, help="Optional file path to write the rendered supervisor unit"),
) -> None:
    cfg = AppConfig.load(config)
    configure_logging(cfg.logging.level, cfg.logging.json_output)
    rendered = render_supervisor(cfg, config_path=config, mode=_normalize_mode(mode), format_name=format)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    typer.echo(rendered)


def _build_preflight_payload(config: AppConfig, config_path: Path, mode: str) -> dict[str, object]:
    kill_switch_path = config.ops.kill_switch.file_path
    render_supervisor(config, config_path=config_path, mode=mode, format_name="launchd")
    render_supervisor(config, config_path=config_path, mode=mode, format_name="systemd")
    return {
        "mode": mode,
        "python_executable": sys.executable,
        "kill_switch": {
            "enabled": config.ops.kill_switch.enabled,
            "file_path": str(kill_switch_path),
            "triggered": kill_switch_path.exists(),
            "check_interval_seconds": config.ops.kill_switch.check_interval_seconds,
        },
        "reconciliation": {
            "enabled": config.ops.reconciliation.enabled,
            "interval_seconds": config.ops.reconciliation.interval_seconds,
            "include_balance": config.ops.reconciliation.include_balance,
            "cancel_unknown_orders": config.ops.reconciliation.cancel_unknown_orders,
        },
        "alerts": {
            "enabled": config.ops.alerts.enabled,
            "heartbeat_interval_seconds": config.ops.alerts.heartbeat_interval_seconds,
            "alert_log_path": str(config.ops.alerts.alert_log_path),
        },
        "raw_events": {
            "log_dir": str(config.storage.raw_event_log_dir),
            "max_file_size_mb": config.ops.raw_events.max_file_size_mb,
            "retention_days": config.ops.raw_events.retention_days,
            "compress_after_days": config.ops.raw_events.compress_after_days,
            "cleanup_interval_seconds": config.ops.raw_events.cleanup_interval_seconds,
        },
        "startup_backfill": {
            "enabled": config.ops.startup_backfill.enabled,
            "fresh_after_seconds": config.ops.startup_backfill.fresh_after_seconds,
        },
        "supervision": build_supervision_metadata(config, config_path=config_path, mode=mode),
    }


if __name__ == "__main__":
    app()
