from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import asdict, is_dataclass
from datetime import UTC, date, datetime
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Iterable

CENT = Decimal("0.01")
ONE_DOLLAR = Decimal("1.00")


def now_utc() -> datetime:
    return datetime.now(UTC)


def now_ts_ms() -> int:
    return int(time.time() * 1000)


def parse_datetime(value: str | int | float | datetime | None) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, (int, float)):
        seconds = value / 1000 if value > 10_000_000_000 else value
        return datetime.fromtimestamp(seconds, tz=UTC)
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    return datetime.fromisoformat(value).astimezone(UTC)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def to_decimal(value: Decimal | str | int | float | None, default: Decimal | None = None) -> Decimal | None:
    if value is None or value == "":
        return default
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def quantize_price(value: Decimal | str | int | float, step: Decimal = CENT) -> Decimal:
    decimal_value = to_decimal(value) or Decimal("0")
    return (decimal_value / step).quantize(Decimal("1"), rounding=ROUND_HALF_UP) * step


def clamp_decimal(value: Decimal, low: Decimal, high: Decimal) -> Decimal:
    return min(max(value, low), high)


def decimal_to_cents(value: Decimal | str | int | float | None) -> int:
    decimal_value = to_decimal(value) or Decimal("0")
    return int((decimal_value * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def cents_to_decimal(value: int | float | str | Decimal) -> Decimal:
    decimal_value = to_decimal(value) or Decimal("0")
    return (decimal_value / Decimal("100")).quantize(Decimal("0.0001"))


def reciprocal_price(value: Decimal | str | int | float | None) -> Decimal | None:
    decimal_value = to_decimal(value)
    if decimal_value is None:
        return None
    return (ONE_DOLLAR - decimal_value).quantize(Decimal("0.0001"))


def safe_ratio(numerator: Decimal, denominator: Decimal) -> Decimal:
    if denominator == 0:
        return Decimal("0")
    return numerator / denominator


def chunks(items: Iterable[Any], size: int) -> list[list[Any]]:
    bucket: list[Any] = []
    output: list[list[Any]] = []
    for item in items:
        bucket.append(item)
        if len(bucket) >= size:
            output.append(bucket)
            bucket = []
    if bucket:
        output.append(bucket)
    return output


def stable_json_dumps(value: Any) -> str:
    if is_dataclass(value):
        value = asdict(value)
    return json.dumps(value, sort_keys=True, default=_json_default, separators=(",", ":"))


def config_fingerprint(value: Any) -> str:
    return hashlib.sha256(stable_json_dumps(value).encode("utf-8")).hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if is_dataclass(value):
        return asdict(value)
    raise TypeError(f"Object of type {type(value)!r} is not JSON serializable")


def env_value(name: str, default: str | None = None) -> str | None:
    return os.getenv(name, default)


def floor_div_decimal(value: Decimal, step: Decimal) -> Decimal:
    if step == 0:
        return value
    return (math.floor(value / step) * step).quantize(step)
