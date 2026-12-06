from __future__ import annotations

import os
import tomllib
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .utils import ensure_dir

DEMO_API_URL = "https://demo-api.kalshi.co/trade-api/v2"
DEMO_WS_URL = "wss://demo-api.kalshi.co/trade-api/ws/v2"
PROD_API_URL = "https://api.elections.kalshi.com/trade-api/v2"
PROD_WS_URL = "wss://api.elections.kalshi.com/trade-api/ws/v2"


class KalshiConfig(BaseModel):
    environment: Literal["demo", "prod"] = "demo"
    api_url: str | None = None
    websocket_url: str | None = None
    api_key_id: str | None = None
    private_key_path: Path | None = None
    subaccount: int = 0
    request_timeout_seconds: float = 10.0
    max_retries: int = 5
    allow_live_orders: bool = False
    read_tokens_per_second: int = 200
    write_tokens_per_second: int = 100

    @model_validator(mode="after")
    def apply_environment_defaults(self) -> "KalshiConfig":
        if not self.api_url:
            self.api_url = DEMO_API_URL if self.environment == "demo" else PROD_API_URL
        if not self.websocket_url:
            self.websocket_url = DEMO_WS_URL if self.environment == "demo" else PROD_WS_URL
        return self


class UniverseConfig(BaseModel):
    series_ticker: str
    max_markets: int = 6
    refresh_interval_seconds: int = 60
    min_volume_fp: Decimal = Decimal("250.00")
    min_open_interest_fp: Decimal = Decimal("100.00")
    max_spread_cents: int = 8
    min_seconds_to_close: int = 600
    max_seconds_to_close: int = 172800


class WeatherSeriesConfig(BaseModel):
    series_ticker: str
    city: str
    settlement_station_name: str
    nws_station_id: str
    noaa_station_id: str
    timezone: str
    latitude: Decimal | None = None
    longitude: Decimal | None = None
    noaa_dataset_id: str = "GHCND"
    settlement_source: str = "NWS Climatological Report (Daily)"


def _default_weather_series() -> list[WeatherSeriesConfig]:
    return [
        WeatherSeriesConfig(
            series_ticker="KXHIGHNY",
            city="New York, NY",
            settlement_station_name="Central Park, New York",
            nws_station_id="KNYC",
            noaa_station_id="GHCND:USW00094728",
            timezone="America/New_York",
            latitude=Decimal("40.77898"),
            longitude=Decimal("-73.96925"),
        )
    ]


class WeatherConfig(BaseModel):
    nws_api_url: str = "https://api.weather.gov"
    noaa_api_url: str = "https://www.ncei.noaa.gov/cdo-web/api/v2"
    user_agent: str = "kalshi-weather-bot/0.1"
    noaa_token: str | None = None
    request_timeout_seconds: float = 15.0
    max_retries: int = 3
    series: list[WeatherSeriesConfig] = Field(default_factory=_default_weather_series)

    def mapping_for_series(self, series_ticker: str) -> WeatherSeriesConfig | None:
        return next((mapping for mapping in self.series if mapping.series_ticker == series_ticker), None)


class StrategyConfig(BaseModel):
    candle_interval_minutes: int = 1
    lookback_candles: int = 60
    momentum_short_window: int = 1
    momentum_long_window: int = 5
    volume_window: int = 20
    trade_window_seconds: int = 300
    vwap_window_trades: int = 100
    score_to_fair_cents: Decimal = Decimal("6.0")
    edge_threshold_cents: Decimal = Decimal("2.0")
    aggressive_edge_threshold_cents: Decimal = Decimal("4.0")
    momentum_weight: Decimal = Decimal("0.35")
    imbalance_weight: Decimal = Decimal("0.25")
    volume_weight: Decimal = Decimal("0.15")
    open_interest_weight: Decimal = Decimal("0.10")
    vwap_weight: Decimal = Decimal("0.15")
    target_profit_cents: Decimal = Decimal("4.0")
    stop_loss_cents: Decimal = Decimal("5.0")
    max_holding_minutes: int = 180
    pre_resolution_buffer_seconds: int = 900


class ExecutionConfig(BaseModel):
    default_order_size: Decimal = Decimal("5.00")
    min_order_size: Decimal = Decimal("1.00")
    max_order_size: Decimal = Decimal("10.00")
    repricing_cooldown_seconds: int = 15
    portfolio_reconciliation_interval_seconds: int = 30
    stale_data_seconds: int = 20
    max_cross_cents: int = 2
    inside_spread_join_ticks: int = 1
    post_only: bool = True
    cancel_on_shutdown: bool = True
    time_in_force: Literal["good_till_canceled", "fill_or_kill", "immediate_or_cancel"] = "good_till_canceled"


class RiskConfig(BaseModel):
    kill_switch: bool = False
    max_order_contracts: Decimal = Decimal("10.00")
    max_position_per_market: Decimal = Decimal("20.00")
    max_total_notional_cents: int = 5000
    max_daily_loss_cents: int = 2000
    max_concurrent_markets: int = 3


class StorageConfig(BaseModel):
    database_path: Path = Path("data/kalshi_bot.db")
    raw_event_log_dir: Path = Path("data/raw_events")


class ReconciliationConfig(BaseModel):
    enabled: bool = True
    interval_seconds: int = Field(default=60, ge=5)
    include_balance: bool = True
    position_mismatch_threshold_fp: Decimal = Decimal("0.00")
    cancel_unknown_orders: bool = False


class AlertingConfig(BaseModel):
    enabled: bool = True
    heartbeat_interval_seconds: int = Field(default=300, ge=10)
    stale_run_after_seconds: int = Field(default=900, ge=30)
    alert_log_path: Path = Path("data/alerts.jsonl")


class KillSwitchConfig(BaseModel):
    enabled: bool = True
    file_path: Path = Path("data/kill-switch.trigger")
    check_interval_seconds: int = Field(default=5, ge=1)
    cancel_open_orders_on_trigger: bool = True


class RawEventOpsConfig(BaseModel):
    max_file_size_mb: int = Field(default=128, ge=1)
    retention_days: int = Field(default=14, ge=1)
    compress_after_days: int = Field(default=1, ge=0)
    cleanup_interval_seconds: int = Field(default=3600, ge=60)


class StartupBackfillConfig(BaseModel):
    enabled: bool = True
    fresh_after_seconds: int = Field(default=3600, ge=0)


class SupervisionConfig(BaseModel):
    label: str = "com.kalshi.weather-bot"
    working_directory: Path = Path(".")
    stdout_log_path: Path = Path("data/supervisor/stdout.log")
    stderr_log_path: Path = Path("data/supervisor/stderr.log")
    restart_delay_seconds: int = Field(default=10, ge=1)
    keepalive: bool = True


class OpsConfig(BaseModel):
    reconciliation: ReconciliationConfig = Field(default_factory=ReconciliationConfig)
    alerts: AlertingConfig = Field(default_factory=AlertingConfig)
    kill_switch: KillSwitchConfig = Field(default_factory=KillSwitchConfig)
    raw_events: RawEventOpsConfig = Field(default_factory=RawEventOpsConfig)
    startup_backfill: StartupBackfillConfig = Field(default_factory=StartupBackfillConfig)
    supervision: SupervisionConfig = Field(default_factory=SupervisionConfig)


class LoggingConfig(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    level: str = "INFO"
    json_output: bool = Field(default=False, alias="json")


class AppConfig(BaseModel):
    kalshi: KalshiConfig
    universe: UniverseConfig
    weather: WeatherConfig = Field(default_factory=WeatherConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    ops: OpsConfig = Field(default_factory=OpsConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @field_validator("logging")
    @classmethod
    def uppercase_log_level(cls, value: LoggingConfig) -> LoggingConfig:
        value.level = value.level.upper()
        return value

    @classmethod
    def load(cls, path: str | Path) -> "AppConfig":
        config_path = Path(path)
        with config_path.open("rb") as handle:
            raw = tomllib.load(handle)
        raw = _merge_env(raw)
        config = cls.model_validate(raw)
        ensure_dir(config.storage.database_path.parent)
        ensure_dir(config.storage.raw_event_log_dir)
        ensure_dir(config.ops.alerts.alert_log_path.parent)
        ensure_dir(config.ops.kill_switch.file_path.parent)
        ensure_dir(config.ops.supervision.working_directory)
        ensure_dir(config.ops.supervision.stdout_log_path.parent)
        ensure_dir(config.ops.supervision.stderr_log_path.parent)
        return config


def _merge_env(raw: dict[str, Any]) -> dict[str, Any]:
    raw = dict(raw)
    raw.setdefault("kalshi", {})
    env_map = {
        "api_key_id": os.getenv("KALSHI_API_KEY_ID"),
        "private_key_path": os.getenv("KALSHI_PRIVATE_KEY_PATH"),
    }
    for key, value in env_map.items():
        if value:
            raw["kalshi"][key] = value
    raw.setdefault("weather", {})
    weather_env_map = {
        "user_agent": os.getenv("NWS_USER_AGENT"),
        "noaa_token": os.getenv("NOAA_CDO_TOKEN"),
    }
    for key, value in weather_env_map.items():
        if value:
            raw["weather"][key] = value
    return raw
