from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from ..config import AppConfig
from ..storage.sqlite import SQLiteStore
from ..utils import ensure_dir, to_decimal
from .fair_value import FairValueModelConfig, build_nws_enhanced_fair_value_report
from .features import NWSFeatureConfig, build_nws_feature_coverage_report
from .paper_report import build_weather_paper_report

ZERO = Decimal("0")
REPORT_ONLY_BLOCKERS = {
    "live_preview_command_never_places_orders",
    "ladder_rank_command_never_places_orders",
    "decision_audit_command_never_places_orders",
}


@dataclass(frozen=True, slots=True)
class WeatherReadinessThresholds:
    min_trusted_events: int = 60
    min_trainable_contracts: int = 200
    min_nws_feature_events: int = 30
    require_enhanced_beats_baseline: bool = True
    min_paper_entries: int = 20
    min_trusted_settled_paper_entries: int = 20
    min_paper_hit_rate: float = 0.52
    max_paper_drawdown_dollars: Decimal = Decimal("50.00")


def build_weather_readiness_report(
    config: AppConfig,
    store: SQLiteStore,
    *,
    series_ticker: str,
    paper_jsonl: Path,
    decision_audit_input: Path | None = None,
    thresholds: WeatherReadinessThresholds | None = None,
    fair_value_config: FairValueModelConfig | None = None,
    feature_config: NWSFeatureConfig | None = None,
    include_subreports: bool = False,
    as_of_utc: datetime | None = None,
) -> dict[str, Any]:
    nws_feature_coverage = build_nws_feature_coverage_report(
        store,
        series_ticker=series_ticker,
        config=feature_config,
        include_events=False,
    )
    nws_fair_value = build_nws_enhanced_fair_value_report(
        store,
        series_ticker=series_ticker,
        config=fair_value_config,
        feature_config=feature_config,
        include_predictions=False,
    )
    paper_report = build_weather_paper_report(
        store,
        series_ticker=series_ticker,
        input_jsonl=paper_jsonl,
        include_rows=False,
        max_examples=10,
    )
    decision_audit = _load_json_if_exists(decision_audit_input)
    return build_weather_readiness_report_from_inputs(
        series_ticker=series_ticker,
        config_summary={
            "kalshi_environment": config.kalshi.environment,
            "allow_live_orders": config.kalshi.allow_live_orders,
            "risk_kill_switch": config.risk.kill_switch,
            "file_kill_switch_enabled": config.ops.kill_switch.enabled,
            "file_kill_switch_exists": config.ops.kill_switch.file_path.exists(),
        },
        nws_feature_coverage=nws_feature_coverage,
        nws_fair_value=nws_fair_value,
        paper_report=paper_report,
        decision_audit=decision_audit,
        thresholds=thresholds,
        include_subreports=include_subreports,
        as_of_utc=as_of_utc,
    )


def build_weather_readiness_report_from_inputs(
    *,
    series_ticker: str,
    config_summary: dict[str, Any],
    nws_feature_coverage: dict[str, Any],
    nws_fair_value: dict[str, Any],
    paper_report: dict[str, Any],
    decision_audit: dict[str, Any] | None = None,
    thresholds: WeatherReadinessThresholds | None = None,
    include_subreports: bool = False,
    as_of_utc: datetime | None = None,
) -> dict[str, Any]:
    thresholds = thresholds or WeatherReadinessThresholds()
    generated_at = as_of_utc or datetime.now(UTC)
    facts = _facts(
        config_summary=config_summary,
        nws_feature_coverage=nws_feature_coverage,
        nws_fair_value=nws_fair_value,
        paper_report=paper_report,
        decision_audit=decision_audit,
    )
    live_blockers = _current_live_blockers(decision_audit)
    gates = _gates(facts, live_blockers, thresholds)
    recommended_mode = _recommended_mode(gates)
    report: dict[str, Any] = {
        "type": "weather_readiness_report",
        "series_ticker": series_ticker,
        "generated_at": generated_at.isoformat(),
        "trade_mode": "readiness_report_no_orders",
        "thresholds": _thresholds_dict(thresholds),
        "config": config_summary,
        "facts": facts,
        "current_live_blockers": live_blockers,
        "gates": gates,
        "readiness": {
            "recommended_mode": recommended_mode,
            "paper_diagnostics_allowed": gates["paper_diagnostics"]["passed"],
            "paper_model_trust_allowed": gates["paper_model_trust"]["passed"],
            "demo_probe_allowed": gates["demo_probe_only"]["passed"],
            "real_trading_allowed": gates["real_trading"]["passed"],
            "real_trading_prohibited": not gates["real_trading"]["passed"],
        },
        "next_actions": _next_actions(gates, facts, live_blockers),
    }
    if include_subreports:
        report["subreports"] = {
            "nws_feature_coverage": nws_feature_coverage,
            "nws_fair_value": nws_fair_value,
            "paper_report": paper_report,
            "decision_audit": decision_audit,
        }
    return report


def write_weather_readiness_report(report: dict[str, Any], output: Path) -> None:
    ensure_dir(output.parent)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _facts(
    *,
    config_summary: dict[str, Any],
    nws_feature_coverage: dict[str, Any],
    nws_fair_value: dict[str, Any],
    paper_report: dict[str, Any],
    decision_audit: dict[str, Any] | None,
) -> dict[str, Any]:
    coverage = nws_feature_coverage.get("trusted_training_coverage") or {}
    fair_dataset = nws_fair_value.get("dataset") or {}
    comparison = nws_fair_value.get("comparison") or {}
    feature_coverage = nws_fair_value.get("nws_feature_coverage") or {}
    paper_summary = paper_report.get("summary") or {}
    return {
        "trusted_events": fair_dataset.get("trusted_events") or coverage.get("events_total") or 0,
        "trainable_contracts": fair_dataset.get("trainable_contracts") or coverage.get("contracts_total") or 0,
        "nws_events_with_ok_features": feature_coverage.get("events_with_ok_features") or coverage.get("events_with_ok_features") or 0,
        "nws_contracts_with_ok_features": feature_coverage.get("contracts_with_ok_features") or coverage.get("contracts_with_ok_features") or 0,
        "nws_feature_status_counts": feature_coverage.get("feature_status_counts") or coverage.get("feature_status_counts") or {},
        "nws_comparison_status": comparison.get("status"),
        "nws_comparison_reason": comparison.get("reason"),
        "nws_enhanced_beats_baseline": bool(comparison.get("enhanced_beats_baseline")),
        "nws_brier_improvement": comparison.get("brier_improvement"),
        "nws_log_loss_improvement": comparison.get("log_loss_improvement"),
        "nws_feature_train_events": comparison.get("nws_feature_train_events"),
        "paper_journal_exists": bool(paper_summary.get("journal_exists")),
        "paper_entry_count": paper_summary.get("entry_count") or 0,
        "paper_trusted_settled_entry_count": paper_summary.get("trusted_settled_entry_count") or 0,
        "paper_hit_rate": paper_summary.get("hit_rate"),
        "paper_total_pnl_dollars": paper_summary.get("total_pnl_dollars"),
        "paper_max_drawdown_dollars": paper_summary.get("max_drawdown_dollars"),
        "paper_real_orders_placed": paper_summary.get("real_orders_placed") or 0,
        "paper_warnings": paper_summary.get("warnings") or [],
        "decision_audit_available": decision_audit is not None,
        "decision_counts": (decision_audit or {}).get("decision_counts") or {},
        "kalshi_environment": config_summary.get("kalshi_environment"),
        "allow_live_orders": bool(config_summary.get("allow_live_orders")),
        "risk_kill_switch": bool(config_summary.get("risk_kill_switch")),
        "file_kill_switch_enabled": bool(config_summary.get("file_kill_switch_enabled")),
        "file_kill_switch_exists": bool(config_summary.get("file_kill_switch_exists")),
    }


def _current_live_blockers(decision_audit: dict[str, Any] | None) -> dict[str, Any]:
    if decision_audit is None:
        return {
            "available": False,
            "global_blockers": [],
            "actionable_global_blockers": [],
            "decision_blocker_counts": {},
            "top_blockers": [],
            "decision_counts": {},
        }
    blocker_counts: Counter[str] = Counter()
    for decision in decision_audit.get("decisions") or []:
        blocker_counts.update(decision.get("all_blockers") or [])
    global_blockers = list(decision_audit.get("global_trade_blockers") or [])
    actionable_global = [blocker for blocker in global_blockers if blocker not in REPORT_ONLY_BLOCKERS]
    return {
        "available": True,
        "generated_at": decision_audit.get("generated_at"),
        "global_blockers": global_blockers,
        "actionable_global_blockers": actionable_global,
        "decision_blocker_counts": dict(blocker_counts.most_common()),
        "top_blockers": [key for key, _ in blocker_counts.most_common(10)],
        "decision_counts": decision_audit.get("decision_counts") or {},
    }


def _gates(
    facts: dict[str, Any],
    live_blockers: dict[str, Any],
    thresholds: WeatherReadinessThresholds,
) -> dict[str, Any]:
    foundation = _gate(
        [
            ("trusted_events", (facts["trusted_events"] or 0) >= thresholds.min_trusted_events, f"{facts['trusted_events']} >= {thresholds.min_trusted_events}"),
            ("trainable_contracts", (facts["trainable_contracts"] or 0) >= thresholds.min_trainable_contracts, f"{facts['trainable_contracts']} >= {thresholds.min_trainable_contracts}"),
        ]
    )
    paper_ledger = _gate(
        [
            ("paper_journal_exists", bool(facts["paper_journal_exists"]), "paper JSONL ledger exists"),
            ("paper_no_real_orders", facts["paper_real_orders_placed"] == 0, f"real_orders_placed={facts['paper_real_orders_placed']}"),
            ("paper_ledger_parseable", "paper_ledger_rows_ignored" not in facts["paper_warnings"], "no ignored ledger rows"),
        ]
    )
    nws_coverage = _gate(
        [
            (
                "nws_feature_events",
                (facts["nws_events_with_ok_features"] or 0) >= thresholds.min_nws_feature_events,
                f"{facts['nws_events_with_ok_features']} >= {thresholds.min_nws_feature_events}",
            ),
        ]
    )
    oos_requirements = [
        ("nws_comparison_evaluated", facts["nws_comparison_status"] == "evaluated", str(facts["nws_comparison_status"])),
    ]
    if thresholds.require_enhanced_beats_baseline:
        oos_requirements.append(
            ("enhanced_beats_baseline", bool(facts["nws_enhanced_beats_baseline"]), f"brier_improvement={facts['nws_brier_improvement']}")
        )
    nws_oos = _gate(oos_requirements)
    live_model_blockers = set(live_blockers.get("actionable_global_blockers") or [])
    live_decision_blockers = set((live_blockers.get("decision_blocker_counts") or {}).keys())
    model_blocker_names = {
        blocker
        for blocker in live_model_blockers | live_decision_blockers
        if blocker.startswith("nws_enhancement_not_oos_validated") or blocker.startswith("nws_features_unavailable:")
    }
    current_live = _gate(
        [
            ("decision_audit_available", bool(live_blockers.get("available")), "decision audit report loaded"),
            ("no_current_model_blockers", not model_blocker_names, ", ".join(sorted(model_blocker_names)) or "none"),
            ("no_kill_switch", not facts["risk_kill_switch"] and not facts["file_kill_switch_exists"], "kill switches off"),
        ]
    )
    paper_performance = _gate(
        [
            ("paper_entry_count", (facts["paper_entry_count"] or 0) >= thresholds.min_paper_entries, f"{facts['paper_entry_count']} >= {thresholds.min_paper_entries}"),
            (
                "trusted_settled_paper_entries",
                (facts["paper_trusted_settled_entry_count"] or 0) >= thresholds.min_trusted_settled_paper_entries,
                f"{facts['paper_trusted_settled_entry_count']} >= {thresholds.min_trusted_settled_paper_entries}",
            ),
            (
                "paper_hit_rate",
                facts["paper_hit_rate"] is not None and facts["paper_hit_rate"] >= thresholds.min_paper_hit_rate,
                f"{facts['paper_hit_rate']} >= {thresholds.min_paper_hit_rate}",
            ),
            (
                "paper_drawdown_cap",
                _decimal(facts["paper_max_drawdown_dollars"]) <= thresholds.max_paper_drawdown_dollars,
                f"{facts['paper_max_drawdown_dollars']} <= {thresholds.max_paper_drawdown_dollars}",
            ),
        ]
    )
    paper_model_requirements = _combine_requirements(foundation, paper_ledger, nws_coverage, nws_oos, current_live)
    paper_model = _gate_from_requirements(paper_model_requirements)
    demo_probe_requirements = _combine_requirements(paper_model, paper_performance) + [
        _requirement("demo_environment", facts["kalshi_environment"] == "demo", str(facts["kalshi_environment"])),
        _requirement("allow_live_orders_enabled_for_demo_probe", bool(facts["allow_live_orders"]), f"allow_live_orders={facts['allow_live_orders']}"),
    ]
    demo_probe = _gate_from_requirements(demo_probe_requirements)
    real_trading = _gate(
        [
            ("manual_real_trading_prohibition", False, "real trading remains hard-blocked until explicitly reviewed outside readiness report"),
        ]
    )
    return {
        "foundation": foundation,
        "paper_ledger_health": paper_ledger,
        "paper_diagnostics": _gate_from_requirements(_combine_requirements(paper_ledger)),
        "nws_feature_coverage": nws_coverage,
        "nws_oos_validation": nws_oos,
        "current_live_model_blockers": current_live,
        "paper_model_trust": paper_model,
        "paper_performance": paper_performance,
        "demo_probe_only": demo_probe,
        "real_trading": {**real_trading, "status": "prohibited"},
    }


def _gate(requirements: list[tuple[str, bool, str]]) -> dict[str, Any]:
    return _gate_from_requirements([_requirement(name, passed, detail) for name, passed, detail in requirements])


def _gate_from_requirements(requirements: list[dict[str, Any]]) -> dict[str, Any]:
    failed = [item for item in requirements if not item["passed"]]
    return {
        "passed": not failed,
        "status": "pass" if not failed else "fail",
        "failed_requirements": [item["name"] for item in failed],
        "requirements": requirements,
    }


def _requirement(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}


def _combine_requirements(*gates: dict[str, Any]) -> list[dict[str, Any]]:
    requirements: list[dict[str, Any]] = []
    for gate in gates:
        requirements.extend(gate.get("requirements") or [])
    return requirements


def _recommended_mode(gates: dict[str, Any]) -> str:
    if gates["real_trading"]["passed"]:
        return "real_trading"
    if gates["demo_probe_only"]["passed"]:
        return "demo_probe_only"
    if gates["paper_model_trust"]["passed"]:
        return "paper_model_trust"
    if gates["paper_diagnostics"]["passed"]:
        return "paper_diagnostics_only"
    return "data_collection_only"


def _next_actions(gates: dict[str, Any], facts: dict[str, Any], live_blockers: dict[str, Any]) -> list[str]:
    actions = []
    if not gates["nws_feature_coverage"]["passed"] or not gates["nws_oos_validation"]["passed"]:
        actions.append("Keep running weather sync-live/collect-live through live market days, then rerun evaluate-nws-fair-value after markets settle.")
    if "nws_enhancement_not_oos_validated" in (live_blockers.get("actionable_global_blockers") or []):
        actions.append("Do not trust current NWS-enhanced signals yet; the live audit is still blocked by nws_enhancement_not_oos_validated.")
    if facts["paper_entry_count"] == 0:
        actions.append("Keep paper-trade-weather running; the paper report has no entries to score yet.")
    elif not gates["paper_performance"]["passed"]:
        actions.append("Wait for enough trusted settled paper entries before considering demo order probes.")
    if not gates["demo_probe_only"]["passed"] and facts["kalshi_environment"] == "demo" and not facts["allow_live_orders"]:
        actions.append("Leave allow_live_orders=false until model and paper-performance gates pass; demo probes require deliberately enabling it.")
    actions.append("Real trading remains prohibited by readiness policy until a separate manual review changes that gate.")
    return list(dict.fromkeys(actions))


def _load_json_if_exists(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _thresholds_dict(thresholds: WeatherReadinessThresholds) -> dict[str, Any]:
    payload = asdict(thresholds)
    payload["max_paper_drawdown_dollars"] = str(thresholds.max_paper_drawdown_dollars)
    return payload


def _decimal(value: Any) -> Decimal:
    return to_decimal(value, ZERO) or ZERO
