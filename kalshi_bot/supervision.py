from __future__ import annotations

import plistlib
import shlex
import sys
from pathlib import Path
from typing import Any

from .config import AppConfig


def build_supervision_metadata(config: AppConfig, *, config_path: Path, mode: str) -> dict[str, Any]:
    label = config.ops.supervision.label
    launchd_path = Path.home() / "Library" / "LaunchAgents" / f"{label}.plist"
    systemd_path = Path.home() / ".config" / "systemd" / "user" / f"{label}.service"
    return {
        "label": label,
        "mode": mode,
        "config_path": str(config_path.resolve()),
        "working_directory": str(_working_directory(config).resolve()),
        "stdout_log_path": str(config.ops.supervision.stdout_log_path.resolve()),
        "stderr_log_path": str(config.ops.supervision.stderr_log_path.resolve()),
        "launchd_path": str(launchd_path),
        "systemd_path": str(systemd_path),
    }


def render_supervisor(config: AppConfig, *, config_path: Path, mode: str, format_name: str) -> str:
    format_name = format_name.lower()
    if format_name == "launchd":
        return _render_launchd(config, config_path=config_path, mode=mode)
    if format_name == "systemd":
        return _render_systemd(config, config_path=config_path, mode=mode)
    raise ValueError(f"Unsupported supervisor format: {format_name}")


def _program_arguments(config_path: Path, mode: str) -> list[str]:
    return [
        sys.executable,
        "-m",
        "kalshi_bot.cli",
        "run",
        "--config",
        str(config_path.resolve()),
        "--mode",
        mode,
    ]


def _render_launchd(config: AppConfig, *, config_path: Path, mode: str) -> str:
    payload = {
        "Label": config.ops.supervision.label,
        "ProgramArguments": _program_arguments(config_path, mode),
        "WorkingDirectory": str(_working_directory(config).resolve()),
        "RunAtLoad": True,
        "KeepAlive": config.ops.supervision.keepalive,
        "ThrottleInterval": config.ops.supervision.restart_delay_seconds,
        "StandardOutPath": str(config.ops.supervision.stdout_log_path.resolve()),
        "StandardErrorPath": str(config.ops.supervision.stderr_log_path.resolve()),
        "EnvironmentVariables": {
            "PYTHONUNBUFFERED": "1",
        },
    }
    return plistlib.dumps(payload).decode("utf-8")


def _render_systemd(config: AppConfig, *, config_path: Path, mode: str) -> str:
    quoted_args = " ".join(shlex.quote(part) for part in _program_arguments(config_path, mode))
    stdout_path = shlex.quote(str(config.ops.supervision.stdout_log_path.resolve()))
    stderr_path = shlex.quote(str(config.ops.supervision.stderr_log_path.resolve()))
    working_directory = shlex.quote(str(_working_directory(config).resolve()))
    return "\n".join(
        [
            "[Unit]",
            "Description=Kalshi Weather Bot",
            "After=network-online.target",
            "Wants=network-online.target",
            "",
            "[Service]",
            "Type=simple",
            f"WorkingDirectory={working_directory}",
            f"ExecStart={quoted_args}",
            f"Restart={'always' if config.ops.supervision.keepalive else 'no'}",
            f"RestartSec={config.ops.supervision.restart_delay_seconds}",
            "Environment=PYTHONUNBUFFERED=1",
            f"StandardOutput=append:{stdout_path}",
            f"StandardError=append:{stderr_path}",
            "",
            "[Install]",
            "WantedBy=default.target",
            "",
        ]
    )


def _working_directory(config: AppConfig) -> Path:
    return config.ops.supervision.working_directory
