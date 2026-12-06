from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from uuid import uuid4

from ..config import AppConfig
from ..domain import Action, MarketState, OrderIntent, Side
from ..utils import CENT, reciprocal_price, stable_json_dumps, to_decimal
from ..weather.ladder_ranking import attach_rest_orderbook_top
from .engine import ExecutionEngine


class OrderProbeError(RuntimeError):
    pass


async def run_demo_order_probe(
    config: AppConfig,
    rest_client: Any,
    store: Any,
    *,
    ticker: str,
    side: Side,
    price: Decimal,
    count_fp: Decimal,
    min_away_cents: int = 1,
) -> dict[str, Any]:
    _validate_probe_config(config)
    _validate_probe_inputs(price=price, count_fp=count_fp, min_away_cents=min_away_cents)

    started_at = datetime.now(UTC)
    market_payload = _extract_market(await rest_client.get_market(ticker))
    orderbook_payload = _extract_orderbook(await rest_client.get_market_orderbook(ticker))
    enriched_market = attach_rest_orderbook_top(market_payload, orderbook_payload, fetched_at=started_at)
    store.save_markets([enriched_market], enriched_market.get("series_ticker") or config.universe.series_ticker)
    market = MarketState.from_api(enriched_market, series_ticker=enriched_market.get("series_ticker") or config.universe.series_ticker)
    _validate_market_for_probe(market, side=side, price=price, min_away_cents=min_away_cents)

    client_order_id = f"probe-{started_at.strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:10]}"
    intent = OrderIntent(
        ticker=ticker,
        side=side,
        action=Action.BUY,
        count_fp=count_fp,
        price=price,
        post_only=True,
        reduce_only=False,
        time_in_force="good_till_canceled",
        client_order_id=client_order_id,
        reason="demo_order_probe",
        aggressive=False,
    )
    payload = ExecutionEngine._create_payload(intent)

    created_response: dict[str, Any] | None = None
    cancel_response: dict[str, Any] | None = None
    created_order_id: str | None = None
    cancel_attempted = False
    report: dict[str, Any] = {
        "probe_mode": "demo_create_cancel_reconcile",
        "started_at": started_at.isoformat(),
        "ticker": ticker,
        "side": side.value,
        "action": Action.BUY.value,
        "price_dollars": str(price),
        "count_fp": str(count_fp),
        "client_order_id": client_order_id,
        "post_only": True,
        "reduce_only": False,
        "time_in_force": "good_till_canceled",
        "market_checks": _market_checks(market, side=side, price=price, min_away_cents=min_away_cents),
        "request_payload": payload,
        "created": False,
        "resting_after_create": False,
        "cancelled": False,
        "resting_after_cancel": False,
        "fills": [],
    }

    try:
        created_response = await rest_client.create_order(payload)
        created_order = _extract_order(created_response)
        created_order_id = created_order.get("order_id")
        if not created_order_id:
            raise OrderProbeError(f"Kalshi create_order response did not include order_id: {stable_json_dumps(created_response)}")
        store.save_order(created_response)
        report["created"] = True
        report["created_order"] = _compact_order(created_order)

        orders_after_create = await rest_client.get_orders(status="resting")
        relevant_after_create = _relevant_orders(orders_after_create, ticker=ticker, order_id=created_order_id, client_order_id=client_order_id)
        for order in relevant_after_create:
            store.save_order(order)
        report["orders_after_create"] = [_compact_order(order) for order in relevant_after_create]
        report["resting_after_create"] = any(order.get("order_id") == created_order_id for order in relevant_after_create)

        fills_after_create = await rest_client.get_fills()
        relevant_fills_after_create = _relevant_fills(fills_after_create, ticker=ticker, order_id=created_order_id)
        for fill in relevant_fills_after_create:
            store.save_fill(fill)
        report["fills_after_create"] = [_compact_fill(fill) for fill in relevant_fills_after_create]

        cancel_attempted = True
        cancel_response = await rest_client.cancel_order(created_order_id)
        store.save_order(cancel_response)
        report["cancelled"] = True
        report["cancel_response"] = _compact_order(_extract_order(cancel_response))

        orders_after_cancel = await rest_client.get_orders(status="resting")
        relevant_after_cancel = _relevant_orders(orders_after_cancel, ticker=ticker, order_id=created_order_id, client_order_id=client_order_id)
        for order in relevant_after_cancel:
            store.save_order(order)
        report["orders_after_cancel"] = [_compact_order(order) for order in relevant_after_cancel]
        report["resting_after_cancel"] = any(order.get("order_id") == created_order_id for order in relevant_after_cancel)

        fills_after_cancel = await rest_client.get_fills()
        relevant_fills_after_cancel = _relevant_fills(fills_after_cancel, ticker=ticker, order_id=created_order_id)
        for fill in relevant_fills_after_cancel:
            store.save_fill(fill)
        report["fills_after_cancel"] = [_compact_fill(fill) for fill in relevant_fills_after_cancel]
        report["fills"] = report["fills_after_cancel"]
        report["finished_at"] = datetime.now(UTC).isoformat()
        report["status"] = "ok"
        return report
    except Exception:
        if created_order_id and not cancel_attempted:
            try:
                cancel_response = await rest_client.cancel_order(created_order_id)
                store.save_order(cancel_response)
                report["cancelled"] = True
                report["cancel_response"] = _compact_order(_extract_order(cancel_response))
            except Exception as cancel_error:  # noqa: BLE001 - preserve the original exception while reporting cleanup failure.
                report["cancel_error"] = str(cancel_error)
        report["finished_at"] = datetime.now(UTC).isoformat()
        report["status"] = "error"
        raise


def _validate_probe_config(config: AppConfig) -> None:
    if config.kalshi.environment != "demo":
        raise OrderProbeError("order-probe only runs against the Kalshi demo environment")
    if not config.kalshi.allow_live_orders:
        raise OrderProbeError("order-probe requires kalshi.allow_live_orders=true in demo config")
    if not config.kalshi.api_key_id or not config.kalshi.private_key_path:
        raise OrderProbeError("order-probe requires Kalshi demo API credentials")


def _validate_probe_inputs(*, price: Decimal, count_fp: Decimal, min_away_cents: int) -> None:
    if price < CENT or price > Decimal("0.99"):
        raise OrderProbeError("order-probe price must be between 0.01 and 0.99")
    if count_fp <= 0:
        raise OrderProbeError("order-probe count must be positive")
    if count_fp > Decimal("1.00"):
        raise OrderProbeError("order-probe count is capped at 1 contract")
    if min_away_cents < 0:
        raise OrderProbeError("order-probe min-away-cents cannot be negative")


def _validate_market_for_probe(market: MarketState, *, side: Side, price: Decimal, min_away_cents: int) -> None:
    if market.status not in {"open", "active"}:
        raise OrderProbeError(f"market is not open: status={market.status}")
    best_ask = _best_ask(market, side)
    if best_ask is None:
        raise OrderProbeError(f"missing {side.value} ask; refusing to submit probe order")
    min_away = Decimal(min_away_cents) / Decimal("100")
    if price >= best_ask:
        raise OrderProbeError(f"probe price would cross {side.value} ask: price={price} ask={best_ask}")
    if best_ask - price < min_away:
        raise OrderProbeError(f"probe price is too close to {side.value} ask: price={price} ask={best_ask} min_away_cents={min_away_cents}")


def _market_checks(market: MarketState, *, side: Side, price: Decimal, min_away_cents: int) -> dict[str, Any]:
    best_bid = _best_bid(market, side)
    best_ask = _best_ask(market, side)
    return {
        "status": market.status,
        "side": side.value,
        "best_bid_dollars": str(best_bid) if best_bid is not None else None,
        "best_ask_dollars": str(best_ask) if best_ask is not None else None,
        "price_dollars": str(price),
        "distance_to_ask_cents": str(((best_ask - price) * Decimal("100")).quantize(Decimal("0.0001"))) if best_ask is not None else None,
        "min_away_cents": min_away_cents,
        "orderbook_updated_at": market.orderbook_top.updated_at.isoformat() if market.orderbook_top else None,
    }


def _best_bid(market: MarketState, side: Side) -> Decimal | None:
    if side == Side.YES:
        return market.orderbook_top.best_yes_bid if market.orderbook_top and market.orderbook_top.best_yes_bid is not None else market.yes_bid
    return market.orderbook_top.best_no_bid if market.orderbook_top and market.orderbook_top.best_no_bid is not None else market.no_bid


def _best_ask(market: MarketState, side: Side) -> Decimal | None:
    if side == Side.YES:
        if market.orderbook_top and market.orderbook_top.best_yes_ask is not None:
            return market.orderbook_top.best_yes_ask
        return market.yes_ask or reciprocal_price(market.no_bid)
    if market.orderbook_top and market.orderbook_top.best_no_ask is not None:
        return market.orderbook_top.best_no_ask
    return market.no_ask or reciprocal_price(market.yes_bid)


def _extract_market(payload: dict[str, Any]) -> dict[str, Any]:
    market = payload.get("market") if isinstance(payload, dict) else None
    return dict(market or payload)


def _extract_orderbook(payload: dict[str, Any]) -> dict[str, Any]:
    orderbook = payload.get("orderbook") if isinstance(payload, dict) else None
    return dict(orderbook or payload)


def _extract_order(payload: dict[str, Any]) -> dict[str, Any]:
    order = payload.get("order") if isinstance(payload, dict) else None
    return dict(order or payload)


def _relevant_orders(orders: list[dict[str, Any]], *, ticker: str, order_id: str, client_order_id: str) -> list[dict[str, Any]]:
    return [
        order
        for order in orders
        if order.get("ticker") == ticker and (order.get("order_id") == order_id or order.get("client_order_id") == client_order_id)
    ]


def _relevant_fills(fills: list[dict[str, Any]], *, ticker: str, order_id: str) -> list[dict[str, Any]]:
    return [
        fill
        for fill in fills
        if (fill.get("market_ticker") or fill.get("ticker")) == ticker and (not fill.get("order_id") or fill.get("order_id") == order_id)
    ]


def _compact_order(order: dict[str, Any]) -> dict[str, Any]:
    return {
        "order_id": order.get("order_id"),
        "ticker": order.get("ticker"),
        "client_order_id": order.get("client_order_id"),
        "status": order.get("status"),
        "side": order.get("side"),
        "action": order.get("action"),
        "yes_price_dollars": order.get("yes_price_dollars"),
        "no_price_dollars": order.get("no_price_dollars"),
        "fill_count_fp": order.get("fill_count_fp"),
        "remaining_count_fp": order.get("remaining_count_fp"),
        "initial_count_fp": order.get("initial_count_fp"),
        "created_time": order.get("created_time"),
        "last_update_time": order.get("last_update_time"),
    }


def _compact_fill(fill: dict[str, Any]) -> dict[str, Any]:
    return {
        "fill_id": fill.get("fill_id"),
        "trade_id": fill.get("trade_id"),
        "order_id": fill.get("order_id"),
        "ticker": fill.get("ticker") or fill.get("market_ticker"),
        "side": fill.get("side"),
        "action": fill.get("action"),
        "count_fp": fill.get("count_fp"),
        "yes_price_dollars": fill.get("yes_price_dollars"),
        "no_price_dollars": fill.get("no_price_dollars"),
        "fee_cost": fill.get("fee_cost") or fill.get("fee_cost_dollars"),
        "created_time": fill.get("created_time"),
        "ts": fill.get("ts") or fill.get("ts_ms"),
    }
