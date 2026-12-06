from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

from kalshi_bot.weather.readiness import (
    WeatherReadinessThresholds,
    build_weather_readiness_report_from_inputs,
)


def _config_summary(*, allow_live_orders: bool = False, environment: str = "demo") -> dict:
    return {
        "kalshi_environment": environment,
        "allow_live_orders": allow_live_orders,
        "risk_kill_switch": False,
        "file_kill_switch_enabled": True,
        "file_kill_switch_exists": False,
    }


def _feature_coverage(*, ok_events: int = 0) -> dict:
    return {
        "series_ticker": "KXHIGHNY",
        "trusted_training_coverage": {
            "events_total": 408,
            "events_with_ok_features": ok_events,
            "event_feature_rate": ok_events / 408,
            "feature_status_counts": {"missing_forecast_snapshot": 408 - ok_events},
            "contracts_total": 2598,
            "contracts_with_ok_features": ok_events * 6,
        },
    }


def _nws_fair_value(*, ok_events: int = 0, evaluated: bool = False, beats_baseline: bool = False) -> dict:
    comparison = (
        {
            "status": "evaluated",
            "enhanced_beats_baseline": beats_baseline,
            "brier_improvement": 0.0123 if beats_baseline else -0.002,
            "log_loss_improvement": 0.01 if beats_baseline else -0.001,
            "nws_feature_train_events": ok_events,
        }
        if evaluated
        else {
            "status": "not_evaluated",
            "reason": "insufficient_historical_nws_feature_coverage",
        }
    )
    return {
        "series_ticker": "KXHIGHNY",
        "dataset": {
            "trusted_events": 408,
            "trainable_contracts": 2598,
        },
        "nws_feature_coverage": {
            "events_with_ok_features": ok_events,
            "contracts_with_ok_features": ok_events * 6,
            "feature_status_counts": {"missing_forecast_snapshot": 408 - ok_events},
        },
        "comparison": comparison,
    }


def _paper_report(
    *,
    journal_exists: bool = True,
    entries: int = 0,
    settled_entries: int = 0,
    hit_rate: float | None = None,
    drawdown: str = "0.0000",
    real_orders: int = 0,
) -> dict:
    warnings = []
    if not journal_exists:
        warnings.append("paper_ledger_missing")
    if entries == 0:
        warnings.append("no_paper_entries")
    if entries and settled_entries == 0:
        warnings.append("no_trusted_settled_paper_entries")
    return {
        "type": "weather_paper_report",
        "summary": {
            "journal_exists": journal_exists,
            "entry_count": entries,
            "trusted_settled_entry_count": settled_entries,
            "hit_rate": hit_rate,
            "max_drawdown_dollars": drawdown,
            "total_pnl_dollars": "0.0000",
            "real_orders_placed": real_orders,
            "warnings": warnings,
        },
    }


def _decision_audit(*, model_blocked: bool = True) -> dict:
    blockers = ["nws_enhancement_not_oos_validated"] if model_blocked else []
    return {
        "series_ticker": "KXHIGHNY",
        "generated_at": "2026-04-24T12:00:00+00:00",
        "decision_counts": {"blocked": 1} if model_blocked else {"paper_trade": 1},
        "global_trade_blockers": blockers
        + [
            "live_preview_command_never_places_orders",
            "ladder_rank_command_never_places_orders",
            "decision_audit_command_never_places_orders",
        ],
        "decisions": [
            {
                "ticker": "KXHIGHNY-26APR24-B62.5",
                "all_blockers": blockers,
            }
        ],
    }


def test_readiness_current_state_allows_only_diagnostics() -> None:
    report = build_weather_readiness_report_from_inputs(
        series_ticker="KXHIGHNY",
        config_summary=_config_summary(),
        nws_feature_coverage=_feature_coverage(ok_events=0),
        nws_fair_value=_nws_fair_value(ok_events=0, evaluated=False),
        paper_report=_paper_report(entries=0),
        decision_audit=_decision_audit(model_blocked=True),
        as_of_utc=datetime(2026, 4, 24, 12, 0, tzinfo=UTC),
    )

    assert report["readiness"]["recommended_mode"] == "paper_diagnostics_only"
    assert report["readiness"]["paper_diagnostics_allowed"] is True
    assert report["readiness"]["paper_model_trust_allowed"] is False
    assert report["readiness"]["demo_probe_allowed"] is False
    assert report["readiness"]["real_trading_allowed"] is False
    assert "nws_feature_events" in report["gates"]["nws_feature_coverage"]["failed_requirements"]
    assert "nws_comparison_evaluated" in report["gates"]["nws_oos_validation"]["failed_requirements"]
    assert "no_current_model_blockers" in report["gates"]["current_live_model_blockers"]["failed_requirements"]


def test_readiness_missing_paper_ledger_falls_back_to_data_collection() -> None:
    report = build_weather_readiness_report_from_inputs(
        series_ticker="KXHIGHNY",
        config_summary=_config_summary(),
        nws_feature_coverage=_feature_coverage(ok_events=40),
        nws_fair_value=_nws_fair_value(ok_events=40, evaluated=True, beats_baseline=True),
        paper_report=_paper_report(journal_exists=False, entries=0),
        decision_audit=_decision_audit(model_blocked=False),
    )

    assert report["readiness"]["recommended_mode"] == "data_collection_only"
    assert report["readiness"]["paper_diagnostics_allowed"] is False
    assert "paper_journal_exists" in report["gates"]["paper_ledger_health"]["failed_requirements"]


def test_readiness_can_pass_demo_probe_gate_but_never_real_trading() -> None:
    report = build_weather_readiness_report_from_inputs(
        series_ticker="KXHIGHNY",
        config_summary=_config_summary(allow_live_orders=True),
        nws_feature_coverage=_feature_coverage(ok_events=50),
        nws_fair_value=_nws_fair_value(ok_events=50, evaluated=True, beats_baseline=True),
        paper_report=_paper_report(entries=25, settled_entries=25, hit_rate=0.64, drawdown="8.2500"),
        decision_audit=_decision_audit(model_blocked=False),
        thresholds=WeatherReadinessThresholds(
            min_nws_feature_events=30,
            min_paper_entries=20,
            min_trusted_settled_paper_entries=20,
            min_paper_hit_rate=0.52,
            max_paper_drawdown_dollars=Decimal("50.00"),
        ),
    )

    assert report["readiness"]["recommended_mode"] == "demo_probe_only"
    assert report["readiness"]["paper_model_trust_allowed"] is True
    assert report["readiness"]["demo_probe_allowed"] is True
    assert report["readiness"]["real_trading_allowed"] is False
    assert report["readiness"]["real_trading_prohibited"] is True
    assert report["gates"]["real_trading"]["status"] == "prohibited"
