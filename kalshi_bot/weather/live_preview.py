from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal, ROUND_CEILING
from typing import Any

from ..backtest import FEE_GRANULARITY, MAKER_FEE_RATE, TAKER_FEE_RATE
from ..config import AppConfig
from ..data.universe import UniverseSelector
from ..domain import MarketState, Side
from ..storage.sqlite import SQLiteStore
from ..utils import decimal_to_cents, reciprocal_price, to_decimal
from .fair_value import FairValueModelConfig, HistoricalClimatologyFairValueModel, NWSForecastFairValueModel, _load_climate_history
from .features import NWSFeatureConfig, build_nws_features_for_event

UNTRUSTED_NWS_REASON = "nws_enhancement_not_oos_validated"


def build_live_fair_value_preview(
    config: AppConfig,
    store: SQLiteStore,
    markets: list[dict[str, Any]],
    *,
    series_ticker: str,
    as_of_utc: datetime | None = None,
    fair_value_config: FairValueModelConfig | None = None,
    feature_config: NWSFeatureConfig | None = None,
    max_markets: int | None = None,
) -> dict[str, Any]:
    now = as_of_utc or datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    selector = UniverseSelector(config)
    metadata_by_ticker = {
        row["ticker"]: row
        for row in store.list_market_settlement_metadata(series_ticker=series_ticker)
    }
    candidate_rows = _candidate_contract_rows(markets, metadata_by_ticker, series_ticker=series_ticker)
    climate_by_station = _load_climate_history(store, candidate_rows)
    climatology_model = HistoricalClimatologyFairValueModel(fair_value_config or FairValueModelConfig())

    previews = []
    for market_payload in markets:
        market = MarketState.from_api(market_payload, series_ticker=series_ticker)
        metadata = metadata_by_ticker.get(market.ticker)
        contract_row = _contract_row_from_market(market_payload, metadata, series_ticker=series_ticker)
        if contract_row is None:
            preview = _market_preview_base(market, now)
            preview["trade_blockers"] = ["missing_settlement_metadata"]
            preview["should_trade"] = False
            previews.append(preview)
            continue

        climatology_prediction = climatology_model.predict_contract(contract_row, climate_by_station)
        nws_feature = build_nws_features_for_event(
            store,
            contract_row,
            config=feature_config or NWSFeatureConfig(),
            as_of_utc=now,
        )
        nws_prediction = NWSForecastFairValueModel(fair_value_config or FairValueModelConfig()).predict_contract(contract_row, nws_feature)
        fair_probability = to_decimal(climatology_prediction.get("fair_yes_probability"))
        preview = _market_preview_base(market, now)
        preview.update(
            {
                "event_ticker": market.event_ticker,
                "target_date": contract_row.get("target_date"),
                "predicate": contract_row.get("predicate"),
                "lower_f": contract_row.get("lower_f"),
                "upper_f": contract_row.get("upper_f"),
                "model": "historical_climatology_v0",
                "model_trust": "baseline_only",
                "fair_yes_probability": str(fair_probability) if fair_probability is not None else None,
                "climatology_prediction_status": climatology_prediction.get("prediction_status"),
                "climatology_history_sample_count": climatology_prediction.get("history_sample_count"),
                "nws_feature_status": nws_feature.get("feature_status"),
                "nws_forecast_high_f": nws_feature.get("forecast_high_f"),
                "nws_modeled_forecast_high_f": nws_feature.get("modeled_forecast_high_f"),
                "nws_current_temp_f": nws_feature.get("current_temp_f"),
                "nws_prediction_status": nws_prediction.get("prediction_status"),
                "nws_fair_yes_probability_untrusted": nws_prediction.get("fair_yes_probability"),
            }
        )
        edge = _edge_payload(market, fair_probability, market_payload)
        preview.update(edge)
        blockers = _trade_blockers(config, selector, market, fair_probability, edge, climatology_prediction, nws_feature, now=now)
        preview["trade_blockers"] = blockers
        preview["should_trade"] = False
        previews.append(preview)

    previews.sort(key=_preview_sort_key)
    limit = max_markets if max_markets is not None else config.universe.max_markets
    limited_previews = previews[:limit]
    return {
        "series_ticker": series_ticker,
        "generated_at": now.isoformat(),
        "markets_scanned": len(markets),
        "markets_returned": len(limited_previews),
        "trade_mode": "preview_only_no_orders",
        "global_trade_blockers": [
            UNTRUSTED_NWS_REASON,
            "live_preview_command_never_places_orders",
        ],
        "previews": limited_previews,
    }


def _candidate_contract_rows(
    markets: list[dict[str, Any]],
    metadata_by_ticker: dict[str, dict[str, Any]],
    *,
    series_ticker: str,
) -> list[dict[str, Any]]:
    rows = []
    for market in markets:
        row = _contract_row_from_market(market, metadata_by_ticker.get(market.get("ticker")), series_ticker=series_ticker)
        if row is not None:
            rows.append(row)
    return rows


def _contract_row_from_market(
    market: dict[str, Any],
    metadata: dict[str, Any] | None,
    *,
    series_ticker: str,
) -> dict[str, Any] | None:
    if metadata is None:
        return None
    predicate = metadata.get("predicate") or {}
    return {
        "series_ticker": series_ticker,
        "event_ticker": metadata.get("event_ticker") or market.get("event_ticker"),
        "ticker": market.get("ticker"),
        "target_date": metadata.get("target_date"),
        "noaa_station_id": metadata.get("noaa_station_id"),
        "nws_station_id": metadata.get("nws_station_id"),
        "measurement_start_utc": metadata.get("measurement_start_utc"),
        "measurement_end_utc": metadata.get("measurement_end_utc"),
        "predicate": predicate.get("type"),
        "lower_f": predicate.get("lower_f"),
        "upper_f": predicate.get("upper_f"),
        "best_effective_semantics": "raw_text_inclusive",
        "training_label": None,
    }


def _market_preview_base(market: MarketState, now: datetime) -> dict[str, Any]:
    spread_cents = _market_spread_cents(market)
    close_time = market.close_time
    yes_bid = market.orderbook_top.best_yes_bid if market.orderbook_top and market.orderbook_top.best_yes_bid is not None else market.yes_bid
    yes_ask = market.orderbook_top.best_yes_ask if market.orderbook_top and market.orderbook_top.best_yes_ask is not None else market.yes_ask
    no_bid = market.orderbook_top.best_no_bid if market.orderbook_top and market.orderbook_top.best_no_bid is not None else market.no_bid
    no_ask = market.orderbook_top.best_no_ask if market.orderbook_top and market.orderbook_top.best_no_ask is not None else market.no_ask
    return {
        "ticker": market.ticker,
        "title": market.title,
        "status": market.status,
        "close_time": close_time.isoformat() if close_time else None,
        "seconds_to_close": int((close_time - now).total_seconds()) if close_time else None,
        "last_price_dollars": str(market.last_price) if market.last_price is not None else None,
        "yes_bid_dollars": str(yes_bid) if yes_bid is not None else None,
        "yes_ask_dollars": str(yes_ask) if yes_ask is not None else None,
        "no_bid_dollars": str(no_bid) if no_bid is not None else None,
        "no_ask_dollars": str(no_ask) if no_ask is not None else None,
        "volume_fp": str(market.volume_fp),
        "open_interest_fp": str(market.open_interest_fp),
        "liquidity_dollars": str(market.liquidity_dollars) if market.liquidity_dollars is not None else None,
        "tick_size_dollars": str(market.tick_size),
        "spread_cents": spread_cents,
        "orderbook_updated_at": market.orderbook_top.updated_at.isoformat() if market.orderbook_top else None,
        "best_yes_bid_size_fp": str(market.orderbook_top.best_yes_bid_size) if market.orderbook_top and market.orderbook_top.best_yes_bid_size is not None else None,
        "best_yes_ask_size_fp": str(market.orderbook_top.best_yes_ask_size) if market.orderbook_top and market.orderbook_top.best_yes_ask_size is not None else None,
        "best_no_bid_size_fp": str(market.orderbook_top.best_no_bid_size) if market.orderbook_top and market.orderbook_top.best_no_bid_size is not None else None,
        "best_no_ask_size_fp": str(market.orderbook_top.best_no_ask_size) if market.orderbook_top and market.orderbook_top.best_no_ask_size is not None else None,
    }


def _edge_payload(market: MarketState, fair_yes_probability: Decimal | None, payload: dict[str, Any]) -> dict[str, Any]:
    if fair_yes_probability is None:
        return {
            "best_side": None,
            "best_edge_cents_after_costs": None,
            "yes_edge_cents_after_costs": None,
            "no_edge_cents_after_costs": None,
            "estimated_fee_cents": None,
        }
    yes_ask = market.orderbook_top.best_yes_ask if market.orderbook_top and market.orderbook_top.best_yes_ask is not None else market.yes_ask
    no_ask = market.orderbook_top.best_no_ask if market.orderbook_top and market.orderbook_top.best_no_ask is not None else market.no_ask
    if yes_ask is None and market.no_bid is not None:
        yes_ask = reciprocal_price(market.no_bid)
    if no_ask is None and market.yes_bid is not None:
        no_ask = reciprocal_price(market.yes_bid)
    fee_multiplier = to_decimal(payload.get("fee_multiplier"), Decimal("1")) or Decimal("1")
    fee_type = str(payload.get("fee_type") or "quadratic")
    fee_rate = MAKER_FEE_RATE if fee_type == "quadratic_with_maker_fees" else TAKER_FEE_RATE
    yes_edge = _side_edge_cents(fair_yes_probability, yes_ask, fee_rate, fee_multiplier)
    no_edge = _side_edge_cents(Decimal("1") - fair_yes_probability, no_ask, fee_rate, fee_multiplier)
    best_side = None
    best_edge = None
    if yes_edge is not None and (best_edge is None or yes_edge > best_edge):
        best_side = Side.YES.value
        best_edge = yes_edge
    if no_edge is not None and (best_edge is None or no_edge > best_edge):
        best_side = Side.NO.value
        best_edge = no_edge
    reference_price = yes_ask if best_side == Side.YES.value else no_ask
    estimated_fee = _fee_cents(reference_price, fee_rate, fee_multiplier) if reference_price is not None else None
    return {
        "best_side": best_side,
        "best_edge_cents_after_costs": str(best_edge) if best_edge is not None else None,
        "yes_edge_cents_after_costs": str(yes_edge) if yes_edge is not None else None,
        "no_edge_cents_after_costs": str(no_edge) if no_edge is not None else None,
        "estimated_fee_cents": str(estimated_fee) if estimated_fee is not None else None,
    }


def _side_edge_cents(
    fair_probability: Decimal,
    ask: Decimal | None,
    fee_rate: Decimal,
    fee_multiplier: Decimal,
) -> Decimal | None:
    if ask is None:
        return None
    fee = _fee_cents(ask, fee_rate, fee_multiplier) or Decimal("0")
    return ((fair_probability - ask) * Decimal("100") - fee).quantize(Decimal("0.0001"))


def _fee_cents(price: Decimal | None, fee_rate: Decimal, fee_multiplier: Decimal) -> Decimal | None:
    if price is None:
        return None
    fee = (fee_multiplier * fee_rate * price * (Decimal("1") - price)).quantize(FEE_GRANULARITY, rounding=ROUND_CEILING)
    return (fee * Decimal("100")).quantize(Decimal("0.0001"))


def _trade_blockers(
    config: AppConfig,
    selector: UniverseSelector,
    market: MarketState,
    fair_probability: Decimal | None,
    edge: dict[str, Any],
    prediction: dict[str, Any],
    nws_feature: dict[str, Any],
    *,
    now: datetime | None = None,
) -> list[str]:
    blockers = [UNTRUSTED_NWS_REASON, "live_preview_command_never_places_orders"]
    if not selector._is_tradable_status(market.status):
        blockers.append("market_not_open")
    if market.volume_fp < config.universe.min_volume_fp:
        blockers.append("volume_below_minimum")
    if market.open_interest_fp < config.universe.min_open_interest_fp:
        blockers.append("open_interest_below_minimum")
    seconds_to_close = int((market.close_time - (now or datetime.now(UTC))).total_seconds()) if market.close_time else None
    if seconds_to_close is None:
        blockers.append("missing_close_time")
    elif seconds_to_close < config.universe.min_seconds_to_close:
        blockers.append("too_close_to_settlement")
    elif seconds_to_close > config.universe.max_seconds_to_close:
        blockers.append("too_far_from_settlement")
    spread = _market_spread_cents(market)
    if spread is None:
        blockers.append("missing_spread")
    elif spread > config.universe.max_spread_cents:
        blockers.append("spread_too_wide")
    if fair_probability is None or prediction.get("prediction_status") != "ok":
        blockers.append(f"fair_value_unavailable:{prediction.get('prediction_status')}")
    best_edge = to_decimal(edge.get("best_edge_cents_after_costs"))
    if best_edge is None or best_edge <= 0:
        blockers.append("no_positive_edge_after_fee_spread")
    if nws_feature.get("feature_status") != "ok":
        blockers.append(f"nws_features_unavailable:{nws_feature.get('feature_status')}")
    return blockers


def _market_spread_cents(market: MarketState) -> int | None:
    yes_bid = market.orderbook_top.best_yes_bid if market.orderbook_top and market.orderbook_top.best_yes_bid is not None else market.yes_bid
    yes_ask = market.orderbook_top.best_yes_ask if market.orderbook_top and market.orderbook_top.best_yes_ask is not None else market.yes_ask
    if yes_ask is None and market.no_bid is not None:
        yes_ask = reciprocal_price(market.no_bid)
    if yes_bid is None or yes_ask is None:
        return None
    return decimal_to_cents(yes_ask - yes_bid)


def _preview_sort_key(preview: dict[str, Any]) -> tuple[int, Decimal, int]:
    blockers = preview.get("trade_blockers") or []
    edge = to_decimal(preview.get("best_edge_cents_after_costs"), Decimal("-999")) or Decimal("-999")
    seconds = preview.get("seconds_to_close")
    return (len(blockers), -edge, int(seconds if seconds is not None else 999999999))
