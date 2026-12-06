from __future__ import annotations

import asyncio
import logging
import re
from collections import defaultdict
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Iterable

import httpx

from ..config import WeatherConfig, WeatherSeriesConfig
from ..utils import parse_datetime
from ..weather.models import DailyClimateRecord, ForecastPeriod, WeatherObservation

LOGGER = logging.getLogger(__name__)

TENTH = Decimal("0.1")
HUNDREDTH = Decimal("0.01")


class WeatherAPIError(RuntimeError):
    pass


def celsius_to_fahrenheit(value: Decimal | int | float | str | None) -> Decimal | None:
    decimal_value = _to_decimal(value)
    if decimal_value is None:
        return None
    return ((decimal_value * Decimal("9") / Decimal("5")) + Decimal("32")).quantize(TENTH, rounding=ROUND_HALF_UP)


def meters_per_second_to_mph(value: Decimal | int | float | str | None) -> Decimal | None:
    decimal_value = _to_decimal(value)
    if decimal_value is None:
        return None
    return (decimal_value * Decimal("2.2369362921")).quantize(HUNDREDTH, rounding=ROUND_HALF_UP)


def normalize_noaa_daily_records(
    rows: Iterable[dict[str, Any]],
    *,
    station_id: str,
    dataset_id: str,
    timezone: str,
    units: str = "standard",
) -> list[DailyClimateRecord]:
    grouped: dict[date, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        row_date = date.fromisoformat(str(row["date"])[:10])
        grouped[row_date].append(row)

    records: list[DailyClimateRecord] = []
    for observation_date, items in sorted(grouped.items()):
        record = DailyClimateRecord(
            station_id=station_id,
            observation_date=observation_date,
            source="noaa_cdo",
            dataset_id=dataset_id,
            timezone=timezone,
            raw_payload=items,
        )
        for item in items:
            datatype = item.get("datatype")
            value = item.get("value")
            if datatype == "TMAX":
                record.tmax_f = _normalize_temperature(value, units)
            elif datatype == "TMIN":
                record.tmin_f = _normalize_temperature(value, units)
            elif datatype == "PRCP":
                record.prcp_in = _normalize_precip(value, units)
            elif datatype == "SNOW":
                record.snow_in = _normalize_precip(value, units)
            if datatype:
                record.attributes[datatype] = item.get("attributes")
        records.append(record)
    return records


def normalize_nws_observation(station_id: str, payload: dict[str, Any]) -> WeatherObservation:
    properties = payload.get("properties", payload)
    observed_at = parse_datetime(properties.get("timestamp"))
    if observed_at is None:
        raise WeatherAPIError(f"NWS observation for {station_id} did not include a timestamp")

    cloud_layers = properties.get("cloudLayers") or []
    cloud_cover = None
    if cloud_layers:
        cloud_cover = ",".join(str(layer.get("amount")) for layer in cloud_layers if layer.get("amount"))

    return WeatherObservation(
        station_id=station_id,
        observed_at=observed_at,
        source="nws",
        temperature_f=_normalize_nws_temperature(properties.get("temperature")),
        dewpoint_f=_normalize_nws_temperature(properties.get("dewpoint")),
        relative_humidity_pct=_value(properties.get("relativeHumidity")),
        wind_speed_mph=_normalize_nws_speed(properties.get("windSpeed")),
        wind_direction_degrees=_value(properties.get("windDirection")),
        barometric_pressure_pa=_value(properties.get("barometricPressure")),
        cloud_cover=cloud_cover,
        text_description=properties.get("textDescription"),
        raw_payload=payload,
    )


def normalize_nws_forecast_period(
    mapping: WeatherSeriesConfig,
    period: dict[str, Any],
    *,
    generated_at: datetime,
) -> ForecastPeriod:
    start = parse_datetime(period.get("startTime"))
    end = parse_datetime(period.get("endTime"))
    if start is None or end is None:
        raise WeatherAPIError("NWS forecast period did not include startTime/endTime")

    return ForecastPeriod(
        series_ticker=mapping.series_ticker,
        station_id=mapping.nws_station_id,
        source="nws",
        forecast_start=start,
        forecast_end=end,
        generated_at=generated_at,
        is_daytime=period.get("isDaytime"),
        temperature_f=_normalize_forecast_temperature(period.get("temperature"), period.get("temperatureUnit")),
        probability_precip_pct=_value(period.get("probabilityOfPrecipitation")),
        relative_humidity_pct=_value(period.get("relativeHumidity")),
        wind_speed_mph=_parse_wind_speed_mph(period.get("windSpeed")),
        wind_direction=period.get("windDirection"),
        short_forecast=period.get("shortForecast"),
        detailed_forecast=period.get("detailedForecast"),
        raw_payload=period,
    )


class NWSClient:
    def __init__(self, config: WeatherConfig, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.config = config
        self.client = httpx.AsyncClient(
            base_url=config.nws_api_url,
            timeout=config.request_timeout_seconds,
            headers={
                "Accept": "application/geo+json",
                "User-Agent": config.user_agent,
            },
            follow_redirects=True,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self.client.aclose()

    async def latest_observation(self, station_id: str) -> WeatherObservation:
        payload = await self._request("GET", f"/stations/{station_id}/observations/latest")
        return normalize_nws_observation(station_id, payload)

    async def observations(
        self,
        station_id: str,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> list[WeatherObservation]:
        params: dict[str, str] = {}
        if start is not None:
            params["start"] = start.astimezone(UTC).isoformat()
        if end is not None:
            params["end"] = end.astimezone(UTC).isoformat()
        payload = await self._request("GET", f"/stations/{station_id}/observations", params=params)
        return [normalize_nws_observation(station_id, item) for item in payload.get("features", [])]

    async def hourly_forecast(self, mapping: WeatherSeriesConfig) -> list[ForecastPeriod]:
        if mapping.latitude is None or mapping.longitude is None:
            return []
        point = await self._request("GET", f"/points/{mapping.latitude},{mapping.longitude}")
        forecast_url = point.get("properties", {}).get("forecastHourly")
        if not forecast_url:
            return []
        generated_at = datetime.now(UTC)
        payload = await self._request("GET", forecast_url)
        periods = payload.get("properties", {}).get("periods", [])
        return [normalize_nws_forecast_period(mapping, period, generated_at=generated_at) for period in periods]

    async def _request(
        self,
        method: str,
        path_or_url: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        backoff = 0.5
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                response = await self.client.request(method, path_or_url, params=params)
                if response.status_code == 429:
                    raise WeatherAPIError("NWS 429 Too Many Requests")
                response.raise_for_status()
                return response.json()
            except (httpx.HTTPError, WeatherAPIError) as exc:
                last_error = exc
                if attempt >= self.config.max_retries:
                    break
                LOGGER.warning("NWS request failed path=%s attempt=%s error=%s", path_or_url, attempt + 1, exc)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 8.0)
        raise WeatherAPIError(f"NWS request failed for {method} {path_or_url}: {last_error}") from last_error


class NOAAClimateClient:
    def __init__(self, config: WeatherConfig, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.config = config
        headers = {"User-Agent": config.user_agent}
        if config.noaa_token:
            headers["token"] = config.noaa_token
        self.client = httpx.AsyncClient(
            base_url=config.noaa_api_url,
            timeout=config.request_timeout_seconds,
            headers=headers,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self.client.aclose()

    async def daily_climate(
        self,
        mapping: WeatherSeriesConfig,
        *,
        start: date,
        end: date,
        datatypes: tuple[str, ...] = ("TMAX", "TMIN", "PRCP", "SNOW"),
        units: str = "standard",
    ) -> list[DailyClimateRecord]:
        if not self.config.noaa_token:
            raise WeatherAPIError("NOAA CDO requests require NOAA_CDO_TOKEN or weather.noaa_token")
        rows = []
        for chunk_start, chunk_end in date_chunks(start, end):
            rows.extend(
                await self._paginate(
                    "/data",
                    params={
                        "datasetid": mapping.noaa_dataset_id,
                        "stationid": mapping.noaa_station_id,
                        "startdate": chunk_start.isoformat(),
                        "enddate": chunk_end.isoformat(),
                        "datatypeid": list(datatypes),
                        "units": units,
                        "limit": 1000,
                    },
                )
            )
        return normalize_noaa_daily_records(
            rows,
            station_id=mapping.noaa_station_id,
            dataset_id=mapping.noaa_dataset_id,
            timezone=mapping.timezone,
            units=units,
        )

    async def _paginate(self, path: str, *, params: dict[str, Any]) -> list[dict[str, Any]]:
        offset = 1
        collected: list[dict[str, Any]] = []
        while True:
            page_params = dict(params)
            page_params["offset"] = offset
            payload = await self._request("GET", path, params=page_params)
            results = payload.get("results", [])
            collected.extend(results)
            metadata = payload.get("metadata", {}).get("resultset", {})
            count = int(metadata.get("count") or len(collected))
            limit = int(metadata.get("limit") or params.get("limit") or 1000)
            if len(collected) >= count or not results:
                break
            offset += limit
        return collected

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        backoff = 0.5
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                response = await self.client.request(method, path, params=params)
                if response.status_code == 429:
                    raise WeatherAPIError("NOAA CDO 429 Too Many Requests")
                response.raise_for_status()
                return response.json()
            except (httpx.HTTPError, WeatherAPIError) as exc:
                last_error = exc
                if attempt >= self.config.max_retries:
                    break
                LOGGER.warning("NOAA request failed path=%s attempt=%s error=%s", path, attempt + 1, exc)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 8.0)
        detail = ""
        if isinstance(last_error, httpx.HTTPStatusError):
            detail = f" body={last_error.response.text[:500]}"
        raise WeatherAPIError(f"NOAA request failed for {method} {path}: {last_error}{detail}") from last_error


def date_chunks(start: date, end: date, *, max_days: int = 350) -> list[tuple[date, date]]:
    if end < start:
        return []
    chunks = []
    current = start
    while current <= end:
        chunk_end = min(current + timedelta(days=max_days), end)
        chunks.append((current, chunk_end))
        current = chunk_end + timedelta(days=1)
    return chunks


def _value(payload: Any) -> Decimal | None:
    if isinstance(payload, dict):
        payload = payload.get("value")
    return _to_decimal(payload)


def _normalize_nws_temperature(payload: Any) -> Decimal | None:
    value = _value(payload)
    if value is None:
        return None
    unit_code = payload.get("unitCode") if isinstance(payload, dict) else ""
    if str(unit_code).endswith("degF"):
        return value.quantize(TENTH, rounding=ROUND_HALF_UP)
    return celsius_to_fahrenheit(value)


def _normalize_forecast_temperature(value: Any, unit: str | None) -> Decimal | None:
    decimal_value = _to_decimal(value)
    if decimal_value is None:
        return None
    if unit == "C":
        return celsius_to_fahrenheit(decimal_value)
    return decimal_value.quantize(TENTH, rounding=ROUND_HALF_UP)


def _normalize_nws_speed(payload: Any) -> Decimal | None:
    value = _value(payload)
    if value is None:
        return None
    unit_code = payload.get("unitCode") if isinstance(payload, dict) else ""
    if str(unit_code).lower().endswith("mph"):
        return value.quantize(HUNDREDTH, rounding=ROUND_HALF_UP)
    return meters_per_second_to_mph(value)


def _normalize_temperature(value: Any, units: str) -> Decimal | None:
    decimal_value = _to_decimal(value)
    if decimal_value is None:
        return None
    if units == "metric":
        return celsius_to_fahrenheit(decimal_value)
    return decimal_value.quantize(TENTH, rounding=ROUND_HALF_UP)


def _normalize_precip(value: Any, units: str) -> Decimal | None:
    decimal_value = _to_decimal(value)
    if decimal_value is None:
        return None
    if units == "metric":
        return (decimal_value / Decimal("25.4")).quantize(HUNDREDTH, rounding=ROUND_HALF_UP)
    return decimal_value.quantize(HUNDREDTH, rounding=ROUND_HALF_UP)


def _parse_wind_speed_mph(value: Any) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, (int, float, Decimal)):
        return _to_decimal(value)
    numbers = [Decimal(match) for match in re.findall(r"\d+(?:\.\d+)?", str(value))]
    if not numbers:
        return None
    return max(numbers).quantize(HUNDREDTH, rounding=ROUND_HALF_UP)


def _to_decimal(value: Any) -> Decimal | None:
    if value is None or value == "":
        return None
    return Decimal(str(value))
