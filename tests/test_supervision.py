from __future__ import annotations

from pathlib import Path

from kalshi_bot.config import AppConfig
from kalshi_bot.supervision import build_supervision_metadata, render_supervisor


def _config() -> AppConfig:
    return AppConfig.model_validate(
        {
            "kalshi": {"environment": "demo"},
            "universe": {"series_ticker": "KXHIGHNY"},
        }
    )


def test_render_supervisor_outputs_launchd_and_systemd(tmp_path: Path) -> None:
    config = _config()
    config_path = tmp_path / "config.toml"
    config_path.write_text("", encoding="utf-8")

    launchd = render_supervisor(config, config_path=config_path, mode="demo", format_name="launchd")
    systemd = render_supervisor(config, config_path=config_path, mode="demo", format_name="systemd")
    metadata = build_supervision_metadata(config, config_path=config_path, mode="demo")

    assert "<key>Label</key>" in launchd
    assert "kalshi_bot.cli" in launchd
    assert "ExecStart=" in systemd
    assert "kalshi_bot.cli" in systemd
    assert metadata["label"] == config.ops.supervision.label
