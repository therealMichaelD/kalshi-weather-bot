from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import uuid4

from .clients.rest import KalshiRestClient
from .clients.websocket import KalshiWebSocketClient, WSSubscription
from .config import AppConfig
from .data.backfill import BackfillService
from .data.market_data import LiveMarketDataCache
from .data.universe import UniverseSelector
from .domain import MarketState, OrderBookTop, PositionState, RiskDecision, RunMode, Side, SignalDecision
from .execution.engine import ExecutionEngine
from .monitoring.metrics import RunMetrics
from .reporting import build_runtime_snapshot
from .risk.manager import RiskContext, RiskManager
from .storage.sqlite import RawEventLogger, SQLiteStore
from .strategy.signals import DirectionalStrategy
from .utils import parse_datetime, stable_json_dumps, to_decimal

LOGGER = logging.getLogger(__name__)
RECONCILIATION_TICKER_SAMPLE_SIZE = 10
SIGNAL_DIAGNOSTIC_INTERVAL_SECONDS = 300
SIGNAL_DIAGNOSTIC_SUMMARY_SIZE = 10

ALERT_LEVELS = {
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


class BotRunner:
    def __init__(self, config: AppConfig, store: SQLiteStore) -> None:
        self.config = config
        self.store = store
        self.raw_logger = RawEventLogger(
            config.storage.raw_event_log_dir,
            max_file_size_mb=config.ops.raw_events.max_file_size_mb,
            retention_days=config.ops.raw_events.retention_days,
            compress_after_days=config.ops.raw_events.compress_after_days,
        )
        self.rest = KalshiRestClient(config)
        self.universe = UniverseSelector(config)
        self.strategy = DirectionalStrategy(config.strategy)
        self.risk_manager = RiskManager(config.risk, config.execution, config.strategy)
        self.execution = ExecutionEngine(config)
        self.metrics = RunMetrics()
        self.last_eval: dict[str, datetime] = {}
        self.run_id = uuid4().hex
        self.started_at = datetime.now(UTC)
        self.shutdown_reason = "completed"
        self.last_reconciliation_at: datetime | None = None
        self.last_reconciliation: dict[str, Any] | None = None
        self.last_balance: dict[str, Any] | None = None
        self._background_tasks: list[asyncio.Task[Any]] = []
        self._last_alert_at: dict[str, datetime] = {}
        self._last_signal_diagnostic_at: dict[str, datetime] = {}
        self.last_signal_diagnostics: dict[str, dict[str, Any]] = {}
        self.active_tickers: set[str] = set()

    async def run(self, mode: RunMode, duration_seconds: int | None = None) -> dict[str, Any]:
        if isinstance(mode, str):
            mode = RunMode(mode)
        self.started_at = datetime.now(UTC)
        self.store.start_run(self.run_id, mode.value, self.config.model_dump())
        self._record_run_event(
            "run_started",
            {
                "mode": mode.value,
                "duration_seconds": duration_seconds,
                "kill_switch_file": str(self.config.ops.kill_switch.file_path),
            },
        )
        stop_event = asyncio.Event()
        if duration_seconds:
            asyncio.get_running_loop().call_later(duration_seconds, stop_event.set)

        try:
            self._verify_kill_switch_startup()
            raw_event_cleanup = self.raw_logger.enforce_retention()
            if raw_event_cleanup["compressed"] or raw_event_cleanup["deleted"]:
                self._record_run_event("raw_event_cleanup", raw_event_cleanup)
            await self._prime_history()
            self._background_tasks = self._start_background_tasks(mode, stop_event)
            if mode == RunMode.DRY_RUN and not self._has_auth():
                await self._run_polling(stop_event)
            else:
                await self._run_websocket(mode, stop_event)
            if self.shutdown_reason == "completed" and stop_event.is_set() and duration_seconds is not None:
                self.shutdown_reason = "duration_elapsed"
        except Exception as exc:
            self.shutdown_reason = "error"
            self._emit_alert(
                "run_failed",
                "ERROR",
                "Run failed unexpectedly",
                {"error": str(exc), "mode": mode.value},
                dedupe_window_seconds=0,
            )
            raise
        finally:
            stop_event.set()
            await self._await_background_tasks()
            if self.config.execution.cancel_on_shutdown and mode != RunMode.DRY_RUN and self._has_auth():
                await self._cancel_tracked_open_orders(reason=self.shutdown_reason)
            summary = self._build_final_summary(mode)
            self.store.finish_run(self.run_id, summary)
            self._record_run_event("run_finished", summary)
            await self.rest.aclose()
        return summary

    async def _prime_history(self) -> None:
        lookback_days = max(7, (self.config.strategy.lookback_candles * self.config.strategy.candle_interval_minutes) // 1440 + 2)
        skip_payload = self._startup_backfill_skip_payload(lookback_days)
        if skip_payload is not None:
            LOGGER.info("Startup backfill skipped", extra=skip_payload)
            self._record_run_event("startup_backfill_skipped", skip_payload)
            return
        summary = await BackfillService(self.config, self.rest, self.store).run(days=lookback_days)
        payload = {
            **summary,
            "series_ticker": self.config.universe.series_ticker,
            "lookback_days": lookback_days,
        }
        self._record_run_event("startup_backfill_completed", payload)

    def _startup_backfill_skip_payload(self, lookback_days: int) -> dict[str, Any] | None:
        startup_backfill = self.config.ops.startup_backfill
        payload: dict[str, Any] = {
            "series_ticker": self.config.universe.series_ticker,
            "lookback_days": lookback_days,
        }
        if not startup_backfill.enabled:
            return {**payload, "reason": "disabled"}
        latest_market_update = self.store.latest_market_update(self.config.universe.series_ticker)
        if latest_market_update is None:
            return None
        age_seconds = int((datetime.now(UTC) - latest_market_update).total_seconds())
        if age_seconds <= startup_backfill.fresh_after_seconds:
            return {
                **payload,
                "reason": "fresh_cache",
                "latest_market_update": latest_market_update.isoformat(),
                "age_seconds": max(age_seconds, 0),
                "fresh_after_seconds": startup_backfill.fresh_after_seconds,
            }
        return None

    async def _run_polling(self, stop_event: asyncio.Event) -> dict[str, Any]:
        while not stop_event.is_set():
            markets = await self.rest.get_markets(series_ticker=self.config.universe.series_ticker, status="open")
            self.store.save_markets(markets, self.config.universe.series_ticker)
            selected = self.universe.filter_markets(markets)
            self.active_tickers = {market.ticker for market in selected}
            for market in selected:
                book = await self.rest.get_market_orderbook(market.ticker)
                yes_levels = [(to_decimal(price) or Decimal("0"), to_decimal(size) or Decimal("0")) for price, size in book.get("orderbook_fp", {}).get("yes_dollars", [])]
                no_levels = [(to_decimal(price) or Decimal("0"), to_decimal(size) or Decimal("0")) for price, size in book.get("orderbook_fp", {}).get("no_dollars", [])]
                market.orderbook_top = OrderBookTop.from_levels(market.ticker, yes_levels, no_levels)
            if self.config.universe.refresh_interval_seconds <= 0:
                break
            await self._wait_or_stop(stop_event, self.config.universe.refresh_interval_seconds)
        return self.metrics.as_summary()

    async def _run_websocket(self, mode: RunMode, stop_event: asyncio.Event) -> dict[str, Any]:
        selected = await self.universe.refresh(self.rest, self.store)
        self.active_tickers = {market.ticker for market in selected}
        if not selected:
            self.shutdown_reason = "no_markets_selected"
            return self.metrics.as_summary()
        cache = LiveMarketDataCache(self.config, self.store)
        cache.seed_markets(selected)

        tickers = [market.ticker for market in selected]
        ws_client = KalshiWebSocketClient(self.config, raw_event_logger=self.raw_logger)
        subscriptions = [
            WSSubscription(channels=["ticker", "trade"], market_tickers=tickers),
            WSSubscription(channels=["orderbook_delta"], market_tickers=tickers),
            WSSubscription(channels=["fill", "market_positions", "user_orders"]),
        ]
        async for event in ws_client.stream(subscriptions, stop_event=stop_event):
            await self._handle_event(mode, cache, event)
            if stop_event.is_set():
                break
        return self.metrics.as_summary()

    async def _handle_event(self, mode: RunMode, cache: LiveMarketDataCache, event: dict[str, Any]) -> None:
        msg_type = event.get("type")
        payload = event.get("msg", {})
        ticker = payload.get("market_ticker") or payload.get("ticker")

        if msg_type == "ticker":
            cache.update_ticker(payload)
        elif msg_type == "trade":
            cache.update_trade(payload)
        elif msg_type == "orderbook_snapshot":
            cache.update_orderbook_snapshot(payload)
        elif msg_type == "orderbook_delta":
            cache.update_orderbook_delta(payload)
        elif msg_type == "fill":
            self.metrics.fills += 1
            self.store.save_fill(payload)
            if ticker:
                self.store.save_position(self._update_position_from_fill(cache.store.get_position(ticker), payload))
        elif msg_type == "user_order":
            self.store.save_order(payload)
        elif msg_type == "market_position":
            self.store.save_position(self._position_from_payload(payload))

        if ticker and ticker in cache.markets and msg_type in {"ticker", "trade", "orderbook_snapshot", "orderbook_delta"}:
            await self._maybe_evaluate_market(mode, cache, ticker)

    async def _maybe_evaluate_market(self, mode: RunMode, cache: LiveMarketDataCache, ticker: str) -> None:
        now = datetime.now(UTC)
        last = self.last_eval.get(ticker)
        if last and now - last < timedelta(seconds=self.config.execution.repricing_cooldown_seconds):
            return
        self.last_eval[ticker] = now
        snapshot = cache.snapshot(ticker)
        signal = self.strategy.evaluate(snapshot.market, snapshot.trades, snapshot.candles)
        context = RiskContext(
            mode=mode,
            open_market_count=0 if snapshot.position.is_flat else 1,
            total_notional_cents=self._total_notional_cents(),
            daily_realized_pnl_cents=int(snapshot.position.realized_pnl_dollars * Decimal("100")),
            has_stale_data=(now - snapshot.market.updated_at).total_seconds() > self.config.execution.stale_data_seconds,
        )
        risk = self.risk_manager.evaluate(signal, snapshot.market, snapshot.position, context)
        diagnostic = self._build_signal_diagnostic_payload(signal, snapshot.market, risk, now)
        self.last_signal_diagnostics[ticker] = diagnostic
        if self._should_record_signal_diagnostic(ticker, risk.reason, now):
            self._record_run_event("signal_diagnostic", diagnostic)
        intents = self.execution.plan_orders(signal, snapshot.market, snapshot.position, risk, run_id=self.run_id, now=now)
        result = await self.execution.reconcile(
            intents,
            snapshot.open_orders,
            self.rest,
            self.store,
            mode=mode.value,
        )
        self.metrics.orders_created += result.created
        self.metrics.orders_amended += result.amended
        self.metrics.orders_cancelled += result.cancelled
        self.metrics.trade_reasons[risk.reason] += 1
        self.metrics.update_equity(snapshot.position.mark_to_market_pnl(snapshot.market.reference_yes_price))

    def _has_auth(self) -> bool:
        return bool(self.config.kalshi.api_key_id and self.config.kalshi.private_key_path)

    def _start_background_tasks(self, mode: RunMode, stop_event: asyncio.Event) -> list[asyncio.Task[Any]]:
        tasks: list[asyncio.Task[Any]] = []
        if self.config.ops.kill_switch.enabled:
            tasks.append(asyncio.create_task(self._kill_switch_loop(mode, stop_event), name="kill-switch"))
        if self.config.ops.reconciliation.enabled and self._has_auth():
            tasks.append(asyncio.create_task(self._reconciliation_loop(mode, stop_event), name="reconciliation"))
        if self.config.ops.alerts.enabled:
            tasks.append(asyncio.create_task(self._heartbeat_loop(mode, stop_event), name="heartbeat"))
        if self.config.ops.raw_events.cleanup_interval_seconds > 0:
            tasks.append(asyncio.create_task(self._raw_event_cleanup_loop(stop_event), name="raw-event-cleanup"))
        return tasks

    async def _await_background_tasks(self) -> None:
        if not self._background_tasks:
            return
        results = await asyncio.gather(*self._background_tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, Exception) and not isinstance(result, asyncio.CancelledError):
                LOGGER.error("Background task failed", exc_info=result)
        self._background_tasks = []

    async def _kill_switch_loop(self, mode: RunMode, stop_event: asyncio.Event) -> None:
        while not stop_event.is_set():
            await self._check_kill_switch(mode, stop_event)
            if stop_event.is_set():
                return
            await self._wait_or_stop(stop_event, self.config.ops.kill_switch.check_interval_seconds)

    async def _heartbeat_loop(self, mode: RunMode, stop_event: asyncio.Event) -> None:
        while not stop_event.is_set():
            snapshot = build_runtime_snapshot(
                self.store,
                run_id=self.run_id,
                mode=mode.value,
                started_at=self.started_at,
                metrics=self.metrics,
                last_reconciliation_at=self.last_reconciliation_at,
                last_balance=self.last_balance,
                shutdown_reason=self.shutdown_reason,
            )
            self.metrics.heartbeat_reports += 1
            self._record_run_event("heartbeat", snapshot)
            self._evaluate_runtime_alerts(snapshot)
            LOGGER.info(
                "Run heartbeat run_id=%s mode=%s uptime=%ss open_orders=%s open_positions=%s alerts=%s reconciliations=%s",
                self.run_id,
                mode.value,
                snapshot["uptime_seconds"],
                snapshot["open_orders"],
                snapshot["open_positions"],
                self.metrics.alerts_emitted,
                self.metrics.reconciliations,
            )
            await self._wait_or_stop(stop_event, self.config.ops.alerts.heartbeat_interval_seconds)

    async def _reconciliation_loop(self, mode: RunMode, stop_event: asyncio.Event) -> None:
        while not stop_event.is_set():
            try:
                payload = await self._reconcile_remote_state(mode)
                self.metrics.reconciliations += 1
                self.last_reconciliation_at = datetime.now(UTC)
                self.last_reconciliation = payload
                level = "INFO"
                if payload["missing_remote_orders"] or payload["unexpected_remote_orders"] or payload["mismatched_positions"]:
                    level = "WARNING"
                    self._emit_alert(
                        "reconciliation_mismatch",
                        "WARNING",
                        "Exchange state diverged from the local cache",
                        self._compact_reconciliation_payload(payload) or {},
                    )
                self._record_run_event("reconciliation", payload, level=level)
            except Exception as exc:
                self.metrics.reconciliation_failures += 1
                self._emit_alert(
                    "reconciliation_failed",
                    "ERROR",
                    "Periodic reconciliation failed",
                    {"error": str(exc)},
                )
            await self._wait_or_stop(stop_event, self.config.ops.reconciliation.interval_seconds)

    async def _raw_event_cleanup_loop(self, stop_event: asyncio.Event) -> None:
        while not stop_event.is_set():
            result = self.raw_logger.enforce_retention()
            if result["compressed"] or result["deleted"]:
                self._record_run_event("raw_event_cleanup", result)
            await self._wait_or_stop(stop_event, self.config.ops.raw_events.cleanup_interval_seconds)

    async def _reconcile_remote_state(self, mode: RunMode) -> dict[str, Any]:
        tracked_tickers = self._tracked_tickers()
        local_open_orders = self.store.list_open_orders()
        local_active_positions = self.store.list_positions(active_only=True)

        remote_orders = [
            order
            for order in await self.rest.get_orders(status="resting")
            if self._ticker_belongs_to_series(order.get("ticker"))
        ]

        remote_positions_payload = await self.rest.get_positions()
        remote_position_states = {
            position.ticker: position
            for position in (
                self._position_from_payload(payload)
                for payload in remote_positions_payload
                if self._ticker_belongs_to_series(payload.get("market_ticker") or payload.get("ticker"))
            )
        }
        remote_active_positions = {
            ticker: position
            for ticker, position in remote_position_states.items()
            if not position.is_flat
        }

        tracked_tickers.update(order.get("ticker") for order in local_open_orders if self._ticker_belongs_to_series(order.get("ticker")))
        tracked_tickers.update(position.ticker for position in local_active_positions if self._ticker_belongs_to_series(position.ticker))
        tracked_tickers.update(order.get("ticker") for order in remote_orders if self._ticker_belongs_to_series(order.get("ticker")))
        tracked_tickers.update(remote_active_positions)
        tracked_tickers.discard(None)

        local_orders = {
            order["order_id"]: order
            for order in local_open_orders
            if order.get("ticker") in tracked_tickers
        }
        local_positions = {ticker: self.store.get_position(ticker) for ticker in tracked_tickers}
        remote_orders = [order for order in remote_orders if order.get("ticker") in tracked_tickers]
        remote_orders_by_id = {order["order_id"]: order for order in remote_orders}

        missing_remote_orders = sorted(order_id for order_id in local_orders if order_id not in remote_orders_by_id)
        unexpected_remote_orders = sorted(order_id for order_id in remote_orders_by_id if order_id not in local_orders)

        mismatched_positions: list[dict[str, Any]] = []
        mismatch_threshold = self.config.ops.reconciliation.position_mismatch_threshold_fp
        for ticker in sorted(tracked_tickers):
            local_position = local_positions.get(ticker, PositionState.flat(ticker))
            remote_position = remote_position_states.get(ticker, PositionState.flat(ticker))
            if abs(local_position.position_fp - remote_position.position_fp) > mismatch_threshold or local_position.side != remote_position.side:
                mismatched_positions.append(
                    {
                        "ticker": ticker,
                        "local_side": local_position.side.value if local_position.side else None,
                        "remote_side": remote_position.side.value if remote_position.side else None,
                        "local_position_fp": str(local_position.position_fp),
                        "remote_position_fp": str(remote_position.position_fp),
                    }
                )

        for order in remote_orders:
            self.store.save_order(order)
        if missing_remote_orders:
            self.store.mark_orders_status(missing_remote_orders, "reconciled_missing")
        for ticker in tracked_tickers:
            self.store.save_position(remote_position_states.get(ticker, PositionState.flat(ticker)))

        cancelled_unknown_orders: list[str] = []
        if unexpected_remote_orders and self.config.ops.reconciliation.cancel_unknown_orders and mode != RunMode.DRY_RUN:
            for order_id in unexpected_remote_orders:
                response = await self.rest.cancel_order(order_id)
                self.store.save_order(response)
                self.metrics.orders_cancelled += 1
                cancelled_unknown_orders.append(order_id)

        if self.config.ops.reconciliation.include_balance:
            self.last_balance = await self.rest.get_balance()

        return {
            "tracked_tickers": sorted(tracked_tickers),
            "remote_order_count": len(remote_orders),
            "local_order_count": len(local_orders),
            "missing_remote_orders": missing_remote_orders,
            "unexpected_remote_orders": unexpected_remote_orders,
            "cancelled_unknown_orders": cancelled_unknown_orders,
            "mismatched_positions": mismatched_positions,
            "balance": self.last_balance,
        }

    @staticmethod
    def _compact_reconciliation_payload(payload: dict[str, Any] | None) -> dict[str, Any] | None:
        if payload is None:
            return None
        tracked_tickers = sorted(payload.get("tracked_tickers") or [])
        compact = {key: value for key, value in payload.items() if key != "tracked_tickers"}
        compact["tracked_ticker_count"] = len(tracked_tickers)
        if tracked_tickers:
            compact["tracked_tickers_sample"] = tracked_tickers[:RECONCILIATION_TICKER_SAMPLE_SIZE]
            omitted = len(tracked_tickers) - RECONCILIATION_TICKER_SAMPLE_SIZE
            if omitted > 0:
                compact["tracked_tickers_omitted"] = omitted
        return compact

    async def _cancel_tracked_open_orders(self, *, reason: str) -> int:
        tracked_tickers = self._tracked_tickers()
        remote_orders = await self.rest.get_orders(status="resting")
        target_orders = [
            order
            for order in remote_orders
            if not tracked_tickers or order.get("ticker") in tracked_tickers
        ]
        cancelled = 0
        for order in target_orders:
            try:
                response = await self.rest.cancel_order(order["order_id"])
                self.store.save_order(response)
                cancelled += 1
            except Exception as exc:
                self._emit_alert(
                    "shutdown_cancel_failed",
                    "ERROR",
                    "Failed to cancel open order during shutdown",
                    {"order_id": order.get("order_id"), "ticker": order.get("ticker"), "reason": reason, "error": str(exc)},
                )
        if cancelled:
            self.metrics.orders_cancelled += cancelled
            self._record_run_event("orders_cancelled", {"reason": reason, "count": cancelled})
        return cancelled

    async def _check_kill_switch(self, mode: RunMode, stop_event: asyncio.Event) -> None:
        if not self.config.ops.kill_switch.enabled:
            return
        self.metrics.kill_switch_checks += 1
        kill_switch_path = self.config.ops.kill_switch.file_path
        if not kill_switch_path.exists():
            return
        self.metrics.kill_switch_trips += 1
        self.shutdown_reason = "kill_switch"
        payload = {"file_path": str(kill_switch_path), "mode": mode.value}
        self._emit_alert(
            "kill_switch_tripped",
            "CRITICAL",
            "Kill-switch trigger file detected",
            payload,
            dedupe_window_seconds=0,
        )
        self._record_run_event("kill_switch", payload, level="CRITICAL")
        if mode != RunMode.DRY_RUN and self._has_auth() and self.config.ops.kill_switch.cancel_open_orders_on_trigger:
            await self._cancel_tracked_open_orders(reason="kill_switch")
        stop_event.set()

    def _verify_kill_switch_startup(self) -> None:
        if not self.config.ops.kill_switch.enabled:
            return
        self.metrics.kill_switch_checks += 1
        kill_switch_path = self.config.ops.kill_switch.file_path
        try:
            triggered = kill_switch_path.exists()
        except OSError as exc:  # pragma: no cover - filesystem failure
            raise RuntimeError(f"Unable to verify kill-switch file {kill_switch_path}: {exc}") from exc
        payload = {"file_path": str(kill_switch_path), "triggered": triggered}
        self._record_run_event("kill_switch_verified", payload)
        if triggered:
            self.shutdown_reason = "kill_switch"
            self._emit_alert(
                "kill_switch_present_at_startup",
                "CRITICAL",
                "Kill-switch trigger file is already present",
                payload,
                dedupe_window_seconds=0,
            )
            raise RuntimeError(f"Kill-switch trigger file is present: {kill_switch_path}")

    def _evaluate_runtime_alerts(self, snapshot: dict[str, Any]) -> None:
        if not self.config.ops.reconciliation.enabled or not self._has_auth():
            return
        interval = self.config.ops.reconciliation.interval_seconds
        if snapshot["uptime_seconds"] < interval * 2:
            return
        if self.last_reconciliation_at is None:
            self._emit_alert(
                "reconciliation_stale",
                "WARNING",
                "No successful reconciliation has completed yet",
                {"uptime_seconds": snapshot["uptime_seconds"], "expected_interval_seconds": interval},
            )
            return
        stale_seconds = (datetime.now(UTC) - self.last_reconciliation_at).total_seconds()
        if stale_seconds > interval * 2:
            self._emit_alert(
                "reconciliation_stale",
                "WARNING",
                "Last successful reconciliation is stale",
                {"stale_seconds": int(stale_seconds), "expected_interval_seconds": interval},
            )

    def _record_run_event(self, event_type: str, payload: dict[str, Any], level: str = "INFO") -> None:
        self.store.record_run_event(self.run_id, event_type, payload, level=level)

    def _emit_alert(
        self,
        code: str,
        severity: str,
        message: str,
        payload: dict[str, Any],
        *,
        dedupe_window_seconds: int = 60,
    ) -> None:
        now = datetime.now(UTC)
        key = f"{severity}:{code}"
        last_emitted = self._last_alert_at.get(key)
        if dedupe_window_seconds and last_emitted and (now - last_emitted).total_seconds() < dedupe_window_seconds:
            return
        self._last_alert_at[key] = now
        alert = {
            "run_id": self.run_id,
            "code": code,
            "severity": severity,
            "message": message,
            "payload": payload,
            "ts": now.isoformat(),
        }
        with self.config.ops.alerts.alert_log_path.open("a", encoding="utf-8") as handle:
            handle.write(stable_json_dumps(alert))
            handle.write("\n")
        self.metrics.alerts_emitted += 1
        self._record_run_event("alert", alert, level=severity)
        LOGGER.log(ALERT_LEVELS.get(severity, logging.WARNING), "%s: %s", code, message)

    def _tracked_tickers(self) -> set[str]:
        tickers = {ticker for ticker in self.active_tickers if self._ticker_belongs_to_series(ticker)}
        tickers.update(
            order.get("ticker")
            for order in self.store.list_open_orders()
            if self._ticker_belongs_to_series(order.get("ticker"))
        )
        tickers.update(
            position.ticker
            for position in self.store.list_positions(active_only=True)
            if self._ticker_belongs_to_series(position.ticker)
        )
        tickers.discard(None)
        return tickers

    def _ticker_belongs_to_series(self, ticker: str | None) -> bool:
        if not ticker:
            return False
        return ticker.startswith(f"{self.config.universe.series_ticker}-")

    def _build_final_summary(self, mode: RunMode) -> dict[str, Any]:
        summary = build_runtime_snapshot(
            self.store,
            run_id=self.run_id,
            mode=mode.value,
            started_at=self.started_at,
            metrics=self.metrics,
            last_reconciliation_at=self.last_reconciliation_at,
            last_balance=self.last_balance,
            shutdown_reason=self.shutdown_reason,
        )
        summary["finished_at"] = datetime.now(UTC).isoformat()
        summary["alerts_log_path"] = str(self.config.ops.alerts.alert_log_path)
        summary["kill_switch_file"] = str(self.config.ops.kill_switch.file_path)
        summary["last_reconciliation"] = self._compact_reconciliation_payload(self.last_reconciliation)
        diagnostics = sorted(self.last_signal_diagnostics.values(), key=lambda item: item["ticker"])
        summary["latest_signal_diagnostics"] = diagnostics[:SIGNAL_DIAGNOSTIC_SUMMARY_SIZE]
        return summary

    def _should_record_signal_diagnostic(self, ticker: str, risk_reason: str, now: datetime) -> bool:
        last = self._last_signal_diagnostic_at.get(ticker)
        should_record = (
            risk_reason != "no_trade_signal"
            or last is None
            or (now - last).total_seconds() >= SIGNAL_DIAGNOSTIC_INTERVAL_SECONDS
        )
        if should_record:
            self._last_signal_diagnostic_at[ticker] = now
        return should_record

    def _build_signal_diagnostic_payload(
        self,
        signal: SignalDecision,
        market: MarketState,
        risk: RiskDecision,
        now: datetime,
    ) -> dict[str, Any]:
        top = market.orderbook_top
        return {
            "ticker": market.ticker,
            "ts": now.isoformat(),
            "risk_reason": risk.reason,
            "risk_allowed": risk.allowed,
            "risk_block_new_entries": risk.block_new_entries,
            "risk_force_flatten": risk.force_flatten,
            "should_trade": signal.should_trade,
            "desired_side": signal.desired_side.value if signal.desired_side else None,
            "aggressive": signal.aggressive,
            "score": self._decimal_str(signal.score),
            "edge_cents": self._decimal_str(signal.edge_cents),
            "edge_threshold_cents": self._decimal_str(self.config.strategy.edge_threshold_cents),
            "aggressive_edge_threshold_cents": self._decimal_str(self.config.strategy.aggressive_edge_threshold_cents),
            "fair_yes_price": self._decimal_str(signal.fair_yes_price),
            "signal_reference_yes_price": self._decimal_str(signal.reference_yes_price),
            "market_reference_yes_price": self._decimal_str(market.reference_yes_price),
            "last_price": self._decimal_str(market.last_price),
            "yes_bid": self._decimal_str(market.yes_bid),
            "yes_ask": self._decimal_str(market.yes_ask),
            "no_bid": self._decimal_str(market.no_bid),
            "no_ask": self._decimal_str(market.no_ask),
            "best_yes_bid": self._decimal_str(top.best_yes_bid if top else None),
            "best_yes_ask": self._decimal_str(top.best_yes_ask if top else None),
            "best_no_bid": self._decimal_str(top.best_no_bid if top else None),
            "best_no_ask": self._decimal_str(top.best_no_ask if top else None),
            "features": {
                key: self._decimal_str(value) if isinstance(value, Decimal) else value
                for key, value in signal.reasons.items()
            },
        }

    @staticmethod
    def _decimal_str(value: Decimal | None) -> str | None:
        return str(value) if value is not None else None

    async def _wait_or_stop(self, stop_event: asyncio.Event, seconds: int) -> None:
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=seconds)
        except TimeoutError:
            return

    async def _reconcile_portfolio_truth(self, ticker: str) -> None:
        remote_positions = await self.rest.get_positions()
        remote_orders = await self.rest.get_orders(status="resting")
        remote_fills = await self.rest.get_fills()

        relevant_fills = [
            fill
            for fill in remote_fills
            if (fill.get("market_ticker") or fill.get("ticker")) == ticker
        ]
        for fill in relevant_fills:
            self.store.save_fill(fill)

        position_payload = next(
            (
                payload
                for payload in remote_positions
                if (payload.get("market_ticker") or payload.get("ticker")) == ticker
            ),
            None,
        )
        if position_payload is None:
            self.store.save_position(PositionState.flat(ticker))
        else:
            self.store.save_position(self._position_from_rest(ticker, position_payload, relevant_fills))

        remote_orders_for_ticker = [order for order in remote_orders if order.get("ticker") == ticker]
        remote_order_ids = {order["order_id"] for order in remote_orders_for_ticker}
        for order in remote_orders_for_ticker:
            self.store.save_order(order)

        for order in self.store.list_open_orders(ticker):
            if order["order_id"] in remote_order_ids:
                continue
            self.store.save_order(self._finalize_missing_order(order, relevant_fills))

    def _total_notional_cents(self) -> int:
        total = Decimal("0")
        for market_payload in self.store.list_markets(self.config.universe.series_ticker):
            position = self.store.get_position(market_payload["ticker"])
            total += position.position_cost_dollars
        return int(total * Decimal("100"))

    @staticmethod
    def _update_position_from_fill(position: PositionState, payload: dict[str, Any]) -> PositionState:
        price = to_decimal(payload.get("yes_price_dollars"), Decimal("0")) or Decimal("0")
        count = to_decimal(payload.get("count_fp"), Decimal("0")) or Decimal("0")
        side = Side(payload.get("side", "yes"))
        action = payload.get("action")
        if action == "buy":
            total_size = position.position_fp + count
            avg_price = ((position.average_price or Decimal("0")) * position.position_fp + price * count) / total_size if total_size > 0 else price
            return PositionState(
                ticker=position.ticker,
                side=side,
                position_fp=total_size,
                position_cost_dollars=avg_price * total_size,
                realized_pnl_dollars=position.realized_pnl_dollars,
                fees_paid_dollars=position.fees_paid_dollars + to_decimal(payload.get("fee_cost"), Decimal("0")),
                average_price=avg_price,
                opened_at=position.opened_at or datetime.now(UTC),
                updated_at=datetime.now(UTC),
            )
        realized = (price - (position.average_price or Decimal("0"))) * count
        remaining = max(position.position_fp - count, Decimal("0"))
        return PositionState(
            ticker=position.ticker,
            side=position.side if remaining > 0 else None,
            position_fp=remaining,
            position_cost_dollars=(position.average_price or Decimal("0")) * remaining,
            realized_pnl_dollars=position.realized_pnl_dollars + realized,
            fees_paid_dollars=position.fees_paid_dollars + to_decimal(payload.get("fee_cost"), Decimal("0")),
            average_price=position.average_price if remaining > 0 else None,
            opened_at=position.opened_at if remaining > 0 else None,
            updated_at=datetime.now(UTC),
        )

    @staticmethod
    def _position_from_payload(payload: dict[str, Any]) -> PositionState:
        position_fp = to_decimal(payload.get("position_fp"), Decimal("0")) or Decimal("0")
        side = None
        if position_fp > 0:
            side = Side.YES
        elif position_fp < 0:
            side = Side.NO
        return PositionState(
            ticker=payload.get("market_ticker") or payload["ticker"],
            side=side,
            position_fp=abs(position_fp),
            position_cost_dollars=to_decimal(payload.get("position_cost_dollars"), Decimal("0")) or Decimal("0"),
            realized_pnl_dollars=to_decimal(payload.get("realized_pnl_dollars"), Decimal("0")) or Decimal("0"),
            fees_paid_dollars=to_decimal(payload.get("fees_paid_dollars"), Decimal("0")) or Decimal("0"),
            average_price=None,
            opened_at=None,
            updated_at=datetime.now(UTC),
        )

    @staticmethod
    def _position_from_rest(ticker: str, payload: dict[str, Any], fills: list[dict[str, Any]]) -> PositionState:
        signed_position = to_decimal(payload.get("position_fp"), Decimal("0")) or Decimal("0")
        position_fp = abs(signed_position)
        side = None
        if signed_position > 0:
            side = Side.YES
        elif signed_position < 0:
            side = Side.NO

        opening_fills = [
            fill
            for fill in fills
            if (fill.get("market_ticker") or fill.get("ticker")) == ticker and fill.get("action") == "buy"
        ]
        fill_count = sum(to_decimal(fill.get("count_fp"), Decimal("0")) or Decimal("0") for fill in opening_fills)

        average_price = None
        opened_at = None
        if position_fp > 0 and fill_count >= position_fp and opening_fills:
            weighted_notional = Decimal("0")
            for fill in opening_fills:
                count = to_decimal(fill.get("count_fp"), Decimal("0")) or Decimal("0")
                if side == Side.NO:
                    price = to_decimal(fill.get("no_price_dollars"))
                else:
                    price = to_decimal(fill.get("yes_price_dollars"))
                weighted_notional += (price or Decimal("0")) * count
            average_price = weighted_notional / fill_count if fill_count else None
            opened_candidates = [parsed for parsed in (parse_datetime(fill.get("created_time")) for fill in opening_fills) if parsed is not None]
            opened_at = min(opened_candidates, default=None)
        elif position_fp > 0:
            exposure = to_decimal(payload.get("market_exposure_dollars"), Decimal("0")) or Decimal("0")
            average_price = exposure / position_fp if position_fp else None

        position_cost = to_decimal(payload.get("market_exposure_dollars"), Decimal("0")) or Decimal("0")
        updated_at = parse_datetime(payload.get("last_updated_ts")) or datetime.now(UTC)
        return PositionState(
            ticker=ticker,
            side=side,
            position_fp=position_fp,
            position_cost_dollars=position_cost,
            realized_pnl_dollars=to_decimal(payload.get("realized_pnl_dollars"), Decimal("0")) or Decimal("0"),
            fees_paid_dollars=to_decimal(payload.get("fees_paid_dollars"), Decimal("0")) or Decimal("0"),
            average_price=average_price,
            opened_at=opened_at,
            updated_at=updated_at,
        )

    @staticmethod
    def _finalize_missing_order(order: dict[str, Any], fills: list[dict[str, Any]]) -> dict[str, Any]:
        matching_fills = [fill for fill in fills if fill.get("order_id") == order.get("order_id")]
        filled_count = sum(to_decimal(fill.get("count_fp"), Decimal("0")) or Decimal("0") for fill in matching_fills)
        initial_count = to_decimal(order.get("initial_count_fp"), Decimal("0")) or Decimal("0")
        remaining_count = max(initial_count - filled_count, Decimal("0"))

        updated = dict(order)
        updated["fill_count_fp"] = str(filled_count)
        updated["remaining_count_fp"] = str(remaining_count)
        if filled_count <= 0:
            updated["status"] = "cancelled"
        elif remaining_count <= 0:
            updated["status"] = "executed"
        else:
            updated["status"] = "partially_executed"
        updated["last_update_time"] = datetime.now(UTC).isoformat()
        return updated
