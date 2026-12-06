from __future__ import annotations

from datetime import UTC, datetime

from kalshi_bot.reporting import build_report
from kalshi_bot.storage.sqlite import RawEventLogger, SQLiteStore


def test_build_report_includes_active_runs_and_alerts(tmp_path) -> None:
    store = SQLiteStore(tmp_path / "bot.db")
    try:
        store.start_run("finished-run", "demo", {"series": "TEST"})
        store.record_run_event("finished-run", "heartbeat", {"ok": True})
        store.finish_run(
            "finished-run",
            {
                "orders_created": 2,
                "orders_amended": 1,
                "orders_cancelled": 0,
                "fills": 1,
                "reconciliations": 3,
                "alerts_emitted": 1,
            },
        )

        store.start_run("active-run", "demo", {"series": "TEST"})
        store.record_run_event("active-run", "heartbeat", {"ok": True})
        store.record_run_event("active-run", "alert", {"message": "reconciliation mismatch"}, level="WARNING")

        report = build_report(store, limit=10, alert_limit=10, stale_after_seconds=60)
    finally:
        store.close()

    assert report["totals"]["runs"] == 2
    assert report["totals"]["active_runs"] == 1
    assert report["totals"]["orders_created"] == 2
    assert report["totals"]["reconciliations"] == 3
    assert report["totals"]["alerts_emitted"] == 1
    assert report["active_runs"][0]["run_id"] == "active-run"
    assert report["active_runs"][0]["stale"] is False
    assert report["alerts"][0]["level"] == "WARNING"


def test_raw_event_logger_rotates_and_retires_old_files(tmp_path) -> None:
    logger = RawEventLogger(tmp_path, max_file_size_mb=1, retention_days=10, compress_after_days=1)
    logger.max_file_bytes = 1

    logger.write("ticker", {"market_ticker": "TEST", "price": "0.50"})
    logger.write("ticker", {"market_ticker": "TEST", "price": "0.51"})

    date_key = datetime.now(UTC).strftime("%Y-%m-%d")
    assert (tmp_path / f"{date_key}.jsonl").exists()
    assert (tmp_path / f"{date_key}.1.jsonl").exists()

    compress_target = tmp_path / "2026-01-01.jsonl"
    compress_target.write_text('{"type":"ticker"}\n', encoding="utf-8")
    delete_target = tmp_path / "2025-12-01.jsonl.gz"
    delete_target.write_bytes(b"old")

    result = logger.enforce_retention(now=datetime(2026, 1, 4, tzinfo=UTC))

    assert result["compressed"] == 1
    assert result["deleted"] == 1
    assert not compress_target.exists()
    assert (tmp_path / "2026-01-01.jsonl.gz").exists()
    assert not delete_target.exists()
