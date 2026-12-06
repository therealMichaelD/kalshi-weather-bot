from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from decimal import Decimal, ROUND_CEILING
from typing import Any

from ..backtest import FEE_GRANULARITY, TAKER_FEE_RATE
from ..config import AppConfig
from ..domain import OrderBookTop, Side
from ..utils import reciprocal_price, to_decimal
from .live_preview import UNTRUSTED_NWS_REASON, build_live_fair_value_preview

LADDER_RANK_BLOCKER = "ladder_rank_command_never_places_orders"
PROBABILITY_SUM_TOLERANCE = Decimal("0.05")
ONE = Decimal("1")
ZERO = Decimal("0")


def attach_rest_orderbook_top(
    market: dict[str, Any],
    orderbook: dict[str, Any],
    *,
    fetched_at: datetime | None = None,
) -> dict[str, Any]:
    top = rest_orderbook_top(market["ticker"], orderbook, fetched_at=fetched_at)
    payload = dict(market)
    payload["orderbook_top"] = _orderbook_top_payload(top)
    return payload


def rest_orderbook_top(
    ticker: str,
    orderbook: dict[str, Any],
    *,
    fetched_at: datetime | None = None,
) -> OrderBookTop:
    book = orderbook.get("orderbook_fp") or {}
    yes_levels = [
        (to_decimal(price, ZERO) or ZERO, to_decimal(size, ZERO) or ZERO)
        for price, size in book.get("yes_dollars", [])
    ]
    no_levels = [
        (to_decimal(price, ZERO) or ZERO, to_decimal(size, ZERO) or ZERO)
        for price, size in book.get("no_dollars", [])
    ]
    return OrderBookTop.from_levels(ticker, yes_levels, no_levels, updated_at=fetched_at or datetime.now(UTC))


def build_live_weather_rank_report(
    config: AppConfig,
    store: Any,
    markets: list[dict[str, Any]],
    *,
    series_ticker: str,
    as_of_utc: datetime | None = None,
    max_ladders: int | None = None,
    max_opportunities: int | None = None,
) -> dict[str, Any]:
    now = as_of_utc or datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)

    preview_report = build_live_fair_value_preview(
        config,
        store,
        markets,
        series_ticker=series_ticker,
        as_of_utc=now,
        max_markets=len(markets),
    )
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for preview in preview_report.get("previews", []):
        ladder_key = preview.get("event_ticker") or preview.get("target_date") or preview["ticker"]
        grouped[str(ladder_key)].append(preview)

    ladders = [_build_ladder_report(config, ladder_key, rows) for ladder_key, rows in grouped.items()]
    ladders.sort(key=_ladder_sort_key)
    if max_ladders is not None:
        ladders = ladders[:max_ladders]

    opportunities = []
    for ladder in ladders:
        for contract in ladder["contracts"]:
            opportunities.append(
                {
                    "event_ticker": ladder["event_ticker"],
                    "target_date": ladder["target_date"],
                    "coverage_status": ladder["coverage_status"],
                    "ticker": contract["ticker"],
                    "best_side": contract["best_side"],
                    "net_edge_cents_after_costs": contract["net_edge_cents_after_costs"],
                    "passive_limit_price_dollars": contract["passive_limit_price_dollars"],
                    "queue_ahead_fp": contract["queue_ahead_fp"],
                    "blockers": contract["blockers"],
                    "should_trade": False,
                }
            )
    opportunities.sort(key=_opportunity_sort_key)
    if max_opportunities is None:
        max_opportunities = config.universe.max_markets
    opportunities = opportunities[:max_opportunities]

    return {
        "series_ticker": series_ticker,
        "generated_at": now.isoformat(),
        "trade_mode": "rank_only_no_orders",
        "global_trade_blockers": _dedupe(
            [
                UNTRUSTED_NWS_REASON,
                "live_preview_command_never_places_orders",
                LADDER_RANK_BLOCKER,
            ]
        ),
        "markets_scanned": preview_report.get("markets_scanned", len(markets)),
        "ladders_scanned": len(grouped),
        "ladders_returned": len(ladders),
        "opportunities_returned": len(opportunities),
        "ranking_inputs": {
            "probability_sum_tolerance": str(PROBABILITY_SUM_TOLERANCE),
            "assumed_slippage_cents": config.execution.max_cross_cents,
            "default_order_size_fp": str(config.execution.default_order_size),
            "max_queue_ahead_fp": str(_max_queue_ahead(config)),
        },
        "ladders": ladders,
        "opportunities": opportunities,
    }


def _build_ladder_report(config: AppConfig, ladder_key: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    sorted_rows = sorted(rows, key=_contract_sort_key)
    coverage = _coverage_report(sorted_rows)
    fair_sum = _sum_decimal(row.get("fair_yes_probability") for row in sorted_rows)
    fair_count = sum(1 for row in sorted_rows if to_decimal(row.get("fair_yes_probability")) is not None)
    normalization_applied = coverage["coverage_status"] == "complete" and fair_count == len(sorted_rows) and fair_sum and fair_sum > ZERO
    fair_sum_issue = fair_sum is not None and abs(fair_sum - ONE) > PROBABILITY_SUM_TOLERANCE
    issues = list(coverage["issues"])
    if fair_count != len(sorted_rows):
        issues.append("missing_contract_fair_probability")
    if fair_sum_issue and normalization_applied:
        issues.append("raw_fair_probability_sum_normalized")
    elif fair_sum_issue:
        issues.append("raw_fair_probability_sum_outside_tolerance")

    no_arb = _no_arbitrage_report(sorted_rows, coverage["coverage_status"] == "complete")
    issues.extend(no_arb["issues"])
    monotonic = _monotonic_report(sorted_rows, fair_sum if normalization_applied else None)
    issues.extend(monotonic["issues"])
    issues = _dedupe(issues)

    contracts = [
        _rank_contract(
            config,
            row,
            fair_sum=fair_sum,
            normalization_applied=normalization_applied,
            ladder_issues=issues,
            coverage_status=coverage["coverage_status"],
        )
        for row in sorted_rows
    ]
    contracts.sort(key=_contract_rank_sort_key)
    target_date = next((row.get("target_date") for row in sorted_rows if row.get("target_date")), None)
    event_ticker = next((row.get("event_ticker") for row in sorted_rows if row.get("event_ticker")), ladder_key)
    best_edge = next((contract["net_edge_cents_after_costs"] for contract in contracts if contract["net_edge_cents_after_costs"] is not None), None)
    return {
        "event_ticker": event_ticker,
        "target_date": target_date,
        "contract_count": len(sorted_rows),
        "coverage_status": coverage["coverage_status"],
        "coverage": coverage,
        "normalization_applied": normalization_applied,
        "raw_fair_probability_sum": str(fair_sum) if fair_sum is not None else None,
        "no_arbitrage": no_arb,
        "monotonicity": monotonic,
        "issues": issues,
        "best_net_edge_cents_after_costs": best_edge,
        "contracts": contracts,
    }


def _rank_contract(
    config: AppConfig,
    row: dict[str, Any],
    *,
    fair_sum: Decimal | None,
    normalization_applied: bool,
    ladder_issues: list[str],
    coverage_status: str,
) -> dict[str, Any]:
    raw_probability = to_decimal(row.get("fair_yes_probability"))
    fair_probability = None
    if raw_probability is not None:
        fair_probability = (raw_probability / fair_sum).quantize(Decimal("0.000001")) if normalization_applied and fair_sum else raw_probability
    edge = _edge_for_probability(config, row, fair_probability)
    passive = _passive_order_context(config, row, edge["best_side"])
    blockers = _contract_blockers(config, row, edge, passive, ladder_issues, coverage_status)
    return {
        "ticker": row["ticker"],
        "title": row.get("title"),
        "predicate": row.get("predicate"),
        "lower_f": row.get("lower_f"),
        "upper_f": row.get("upper_f"),
        "raw_fair_yes_probability": str(raw_probability) if raw_probability is not None else None,
        "rank_fair_yes_probability": str(fair_probability) if fair_probability is not None else None,
        "market_yes_bid_dollars": row.get("yes_bid_dollars"),
        "market_yes_ask_dollars": row.get("yes_ask_dollars"),
        "market_no_bid_dollars": row.get("no_bid_dollars"),
        "market_no_ask_dollars": row.get("no_ask_dollars"),
        "spread_cents": row.get("spread_cents"),
        "volume_fp": row.get("volume_fp"),
        "open_interest_fp": row.get("open_interest_fp"),
        "orderbook_updated_at": row.get("orderbook_updated_at"),
        "nws_feature_status": row.get("nws_feature_status"),
        "nws_prediction_status": row.get("nws_prediction_status"),
        "nws_forecast_high_f": row.get("nws_forecast_high_f"),
        "nws_modeled_forecast_high_f": row.get("nws_modeled_forecast_high_f"),
        "nws_current_temp_f": row.get("nws_current_temp_f"),
        "best_side": edge["best_side"],
        "net_edge_cents_after_costs": edge["best_edge_cents_after_costs"],
        "yes_edge_cents_after_costs": edge["yes_edge_cents_after_costs"],
        "no_edge_cents_after_costs": edge["no_edge_cents_after_costs"],
        "estimated_fee_cents": edge["estimated_fee_cents"],
        "assumed_slippage_cents": edge["assumed_slippage_cents"],
        "passive_limit_price_dollars": passive["passive_limit_price_dollars"],
        "passive_price_action": passive["passive_price_action"],
        "queue_ahead_fp": passive["queue_ahead_fp"],
        "best_side_ask_depth_fp": passive["best_side_ask_depth_fp"],
        "blockers": blockers,
        "should_trade": False,
    }


def _edge_for_probability(config: AppConfig, row: dict[str, Any], fair_yes_probability: Decimal | None) -> dict[str, Any]:
    if fair_yes_probability is None:
        return _empty_edge(config)
    yes_ask = to_decimal(row.get("yes_ask_dollars"))
    no_ask = to_decimal(row.get("no_ask_dollars"))
    if yes_ask is None and row.get("no_bid_dollars") is not None:
        yes_ask = reciprocal_price(to_decimal(row.get("no_bid_dollars")))
    if no_ask is None and row.get("yes_bid_dollars") is not None:
        no_ask = reciprocal_price(to_decimal(row.get("yes_bid_dollars")))
    slippage = Decimal(str(config.execution.max_cross_cents))
    yes_edge = _side_edge_cents(fair_yes_probability, yes_ask, slippage)
    no_edge = _side_edge_cents(ONE - fair_yes_probability, no_ask, slippage)
    best_side = None
    best_edge = None
    if yes_edge is not None:
        best_side = Side.YES.value
        best_edge = yes_edge
    if no_edge is not None and (best_edge is None or no_edge > best_edge):
        best_side = Side.NO.value
        best_edge = no_edge
    reference_price = yes_ask if best_side == Side.YES.value else no_ask
    fee = _fee_cents(reference_price) if reference_price is not None else None
    return {
        "best_side": best_side,
        "best_edge_cents_after_costs": str(best_edge) if best_edge is not None else None,
        "yes_edge_cents_after_costs": str(yes_edge) if yes_edge is not None else None,
        "no_edge_cents_after_costs": str(no_edge) if no_edge is not None else None,
        "estimated_fee_cents": str(fee) if fee is not None else None,
        "assumed_slippage_cents": str(slippage),
    }


def _empty_edge(config: AppConfig) -> dict[str, Any]:
    return {
        "best_side": None,
        "best_edge_cents_after_costs": None,
        "yes_edge_cents_after_costs": None,
        "no_edge_cents_after_costs": None,
        "estimated_fee_cents": None,
        "assumed_slippage_cents": str(config.execution.max_cross_cents),
    }


def _side_edge_cents(fair_probability: Decimal, ask: Decimal | None, slippage_cents: Decimal) -> Decimal | None:
    if ask is None:
        return None
    fee = _fee_cents(ask) or ZERO
    return ((fair_probability - ask) * Decimal("100") - fee - slippage_cents).quantize(Decimal("0.0001"))


def _fee_cents(price: Decimal | None) -> Decimal | None:
    if price is None:
        return None
    fee = (TAKER_FEE_RATE * price * (ONE - price)).quantize(FEE_GRANULARITY, rounding=ROUND_CEILING)
    return (fee * Decimal("100")).quantize(Decimal("0.0001"))


def _passive_order_context(config: AppConfig, row: dict[str, Any], side: str | None) -> dict[str, Any]:
    if side not in {Side.YES.value, Side.NO.value}:
        return {
            "passive_limit_price_dollars": None,
            "passive_price_action": None,
            "queue_ahead_fp": None,
            "best_side_ask_depth_fp": None,
        }
    tick = to_decimal(row.get("tick_size_dollars"), Decimal("0.01")) or Decimal("0.01")
    bid = to_decimal(row.get("yes_bid_dollars" if side == Side.YES.value else "no_bid_dollars"))
    ask = to_decimal(row.get("yes_ask_dollars" if side == Side.YES.value else "no_ask_dollars"))
    bid_size = to_decimal(row.get("best_yes_bid_size_fp" if side == Side.YES.value else "best_no_bid_size_fp"))
    ask_size = to_decimal(row.get("best_yes_ask_size_fp" if side == Side.YES.value else "best_no_ask_size_fp"))
    improve_by = tick * Decimal(config.execution.inside_spread_join_ticks)
    passive_price = None
    action = None
    queue_ahead = None
    if bid is not None and ask is not None and bid + improve_by < ask:
        passive_price = bid + improve_by
        action = "improve_inside_spread"
        queue_ahead = ZERO
    elif bid is not None:
        passive_price = bid
        action = "join_best_bid"
        queue_ahead = bid_size
    elif ask is not None and ask > tick:
        passive_price = ask - tick
        action = "post_below_best_ask"
        queue_ahead = ZERO
    return {
        "passive_limit_price_dollars": str(passive_price.quantize(Decimal("0.0001"))) if passive_price is not None else None,
        "passive_price_action": action,
        "queue_ahead_fp": str(queue_ahead) if queue_ahead is not None else None,
        "best_side_ask_depth_fp": str(ask_size) if ask_size is not None else None,
    }


def _contract_blockers(
    config: AppConfig,
    row: dict[str, Any],
    edge: dict[str, Any],
    passive: dict[str, Any],
    ladder_issues: list[str],
    coverage_status: str,
) -> list[str]:
    blockers = list(row.get("trade_blockers") or [])
    blockers.append(LADDER_RANK_BLOCKER)
    if coverage_status != "complete":
        blockers.append(f"ladder_not_complete:{coverage_status}")
    for issue in ladder_issues:
        if issue in {"yes_ask_sum_below_one", "yes_bid_sum_above_one"}:
            blockers.append(f"ladder_market_arbitrage:{issue}")
        elif issue in {"missing_contract_fair_probability", "fair_tail_monotonicity_violation"}:
            blockers.append(f"ladder_fair_value_issue:{issue}")
    best_edge = to_decimal(edge.get("best_edge_cents_after_costs"))
    if best_edge is None or best_edge <= ZERO:
        blockers.append("no_positive_ladder_edge_after_fee_spread_slippage")
    if passive.get("passive_limit_price_dollars") is None:
        blockers.append("passive_limit_price_unavailable")
    ask_depth = to_decimal(passive.get("best_side_ask_depth_fp"))
    if ask_depth is None:
        blockers.append("missing_orderbook_depth")
    elif ask_depth < config.execution.default_order_size:
        blockers.append("best_side_ask_depth_below_default_order_size")
    queue_ahead = to_decimal(passive.get("queue_ahead_fp"))
    if queue_ahead is not None and queue_ahead > _max_queue_ahead(config):
        blockers.append("passive_queue_ahead_above_threshold")
    return _dedupe(blockers)


def _coverage_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    intervals = [_interval(row) for row in rows]
    issues = []
    if len(rows) < 2:
        issues.append("single_contract_ladder")
    if any(interval["predicate"] is None for interval in intervals):
        issues.append("unknown_predicate")
    low_tails = [interval for interval in intervals if interval["predicate"] == "less_than"]
    high_tails = [interval for interval in intervals if interval["predicate"] == "greater_than"]
    if len(low_tails) != 1:
        issues.append("missing_or_duplicate_low_tail")
    if len(high_tails) != 1:
        issues.append("missing_or_duplicate_high_tail")
    finite = sorted([interval for interval in intervals if interval["low"] is not None or interval["high"] is not None], key=_interval_sort_key)
    for previous, current in zip(finite, finite[1:]):
        previous_high = previous["high"]
        current_low = current["low"]
        if previous_high is None or current_low is None:
            continue
        if previous["predicate"] == "less_than":
            if current_low > previous_high:
                issues.append("ladder_temperature_gap")
        elif current["predicate"] == "greater_than":
            if current_low < previous_high:
                issues.append("ladder_temperature_overlap")
            elif current_low > previous_high:
                issues.append("ladder_temperature_gap")
        else:
            if current_low <= previous_high:
                issues.append("ladder_temperature_overlap")
            elif current_low > previous_high + ONE:
                issues.append("ladder_temperature_gap")
    coverage_status = "complete" if not issues else "incomplete_or_ambiguous"
    return {
        "coverage_status": coverage_status,
        "issues": _dedupe(issues),
        "has_low_tail": len(low_tails) == 1,
        "has_high_tail": len(high_tails) == 1,
    }


def _no_arbitrage_report(rows: list[dict[str, Any]], is_complete: bool) -> dict[str, Any]:
    yes_bid_sum = _sum_decimal(row.get("yes_bid_dollars") for row in rows)
    yes_ask_sum = _sum_decimal(row.get("yes_ask_dollars") for row in rows)
    issues = []
    evaluated = is_complete and yes_bid_sum is not None and yes_ask_sum is not None
    if evaluated:
        if yes_ask_sum < ONE:
            issues.append("yes_ask_sum_below_one")
        if yes_bid_sum > ONE:
            issues.append("yes_bid_sum_above_one")
    return {
        "evaluated": evaluated,
        "yes_bid_sum_dollars": str(yes_bid_sum) if yes_bid_sum is not None else None,
        "yes_ask_sum_dollars": str(yes_ask_sum) if yes_ask_sum is not None else None,
        "buy_all_yes_arbitrage_cents": str(((ONE - yes_ask_sum) * Decimal("100")).quantize(Decimal("0.0001"))) if evaluated and yes_ask_sum < ONE else "0.0000",
        "sell_all_yes_arbitrage_cents": str(((yes_bid_sum - ONE) * Decimal("100")).quantize(Decimal("0.0001"))) if evaluated and yes_bid_sum > ONE else "0.0000",
        "issues": issues,
    }


def _monotonic_report(rows: list[dict[str, Any]], fair_sum: Decimal | None) -> dict[str, Any]:
    sorted_rows = sorted(rows, key=_contract_sort_key)
    normalized_probs = []
    for row in sorted_rows:
        probability = to_decimal(row.get("fair_yes_probability"))
        if probability is None:
            return {"evaluated": False, "tail_probabilities": [], "issues": ["missing_contract_fair_probability"]}
        normalized_probs.append((probability / fair_sum).quantize(Decimal("0.000001")) if fair_sum else probability)
    tails = []
    running = ZERO
    for row, probability in reversed(list(zip(sorted_rows, normalized_probs))):
        running += probability
        interval = _interval(row)
        if interval["low"] is not None:
            tails.append(
                {
                    "threshold_f": str(interval["low"]),
                    "tail_probability": str(running.quantize(Decimal("0.000001"))),
                }
            )
    tails.reverse()
    issues = []
    previous = None
    for tail in tails:
        current = to_decimal(tail["tail_probability"]) or ZERO
        if previous is not None and current > previous + Decimal("0.000001"):
            issues.append("fair_tail_monotonicity_violation")
        previous = current
    return {"evaluated": True, "tail_probabilities": tails, "issues": _dedupe(issues)}


def _interval(row: dict[str, Any]) -> dict[str, Any]:
    predicate = row.get("predicate")
    if predicate == "less_than":
        return {"predicate": predicate, "low": None, "high": to_decimal(row.get("upper_f"))}
    if predicate == "greater_than":
        return {"predicate": predicate, "low": to_decimal(row.get("lower_f")), "high": None}
    if predicate == "between_inclusive":
        return {"predicate": predicate, "low": to_decimal(row.get("lower_f")), "high": to_decimal(row.get("upper_f"))}
    return {"predicate": None, "low": to_decimal(row.get("lower_f")), "high": to_decimal(row.get("upper_f"))}


def _interval_sort_key(interval: dict[str, Any]) -> tuple[Decimal, Decimal]:
    low = interval["low"] if interval["low"] is not None else Decimal("-9999")
    high = interval["high"] if interval["high"] is not None else Decimal("9999")
    return (low, high)


def _contract_sort_key(row: dict[str, Any]) -> tuple[Decimal, Decimal, str]:
    interval = _interval(row)
    low, high = _interval_sort_key(interval)
    return (low, high, row.get("ticker") or "")


def _contract_rank_sort_key(contract: dict[str, Any]) -> tuple[int, Decimal, str]:
    edge = to_decimal(contract.get("net_edge_cents_after_costs"), Decimal("-9999")) or Decimal("-9999")
    return (len(contract.get("blockers") or []), -edge, contract["ticker"])


def _ladder_sort_key(ladder: dict[str, Any]) -> tuple[int, Decimal, str]:
    edge = to_decimal(ladder.get("best_net_edge_cents_after_costs"), Decimal("-9999")) or Decimal("-9999")
    return (len(ladder.get("issues") or []), -edge, ladder.get("event_ticker") or "")


def _opportunity_sort_key(opportunity: dict[str, Any]) -> tuple[int, Decimal, str]:
    edge = to_decimal(opportunity.get("net_edge_cents_after_costs"), Decimal("-9999")) or Decimal("-9999")
    return (len(opportunity.get("blockers") or []), -edge, opportunity["ticker"])


def _sum_decimal(values: Any) -> Decimal | None:
    total = ZERO
    seen = False
    for value in values:
        decimal_value = to_decimal(value)
        if decimal_value is None:
            return None
        total += decimal_value
        seen = True
    return total if seen else None


def _orderbook_top_payload(top: OrderBookTop) -> dict[str, str]:
    payload = {
        "best_yes_bid": top.best_yes_bid,
        "best_yes_ask": top.best_yes_ask,
        "best_no_bid": top.best_no_bid,
        "best_no_ask": top.best_no_ask,
        "best_yes_bid_size": top.best_yes_bid_size,
        "best_yes_ask_size": top.best_yes_ask_size,
        "best_no_bid_size": top.best_no_bid_size,
        "best_no_ask_size": top.best_no_ask_size,
        "updated_at": top.updated_at,
    }
    return {key: str(value) for key, value in payload.items() if value is not None}


def _max_queue_ahead(config: AppConfig) -> Decimal:
    return max(config.execution.default_order_size * Decimal("20"), config.risk.max_order_contracts * Decimal("5"))


def _dedupe(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))
