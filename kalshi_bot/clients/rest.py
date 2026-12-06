from __future__ import annotations

import asyncio
import logging
from typing import Any
from urllib.parse import urlencode, urlparse

import httpx

from ..config import AppConfig
from ..utils import now_ts_ms
from .auth import AuthContext, RequestSigner
from .rate_limit import TokenBucket

LOGGER = logging.getLogger(__name__)


class KalshiAPIError(RuntimeError):
    pass


class KalshiRestClient:
    def __init__(self, config: AppConfig, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.config = config
        self.auth = None
        self.signer: RequestSigner | None = None
        if config.kalshi.api_key_id and config.kalshi.private_key_path:
            self.auth = AuthContext(
                api_key_id=config.kalshi.api_key_id,
                private_key_path=config.kalshi.private_key_path,
            )
            self.signer = RequestSigner(self.auth)
        self.client = httpx.AsyncClient(
            base_url=config.kalshi.api_url,
            timeout=config.kalshi.request_timeout_seconds,
            transport=transport,
        )
        self.read_bucket = TokenBucket(config.kalshi.read_tokens_per_second, config.kalshi.read_tokens_per_second)
        self.write_bucket = TokenBucket(config.kalshi.write_tokens_per_second, config.kalshi.write_tokens_per_second)

    async def aclose(self) -> None:
        await self.client.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        auth_required: bool = False,
        bucket: str = "read",
        cost: int = 10,
    ) -> dict[str, Any]:
        limiter = self.write_bucket if bucket == "write" else self.read_bucket
        await limiter.acquire(cost)
        headers: dict[str, str] = {}
        if auth_required:
            if self.signer is None:
                raise KalshiAPIError("Authenticated request requires Kalshi credentials")
            timestamp_ms = now_ts_ms()
            signing_path = self._signing_path(path)
            if params:
                signing_path = f"{signing_path}?{urlencode(sorted(params.items()))}"
            headers.update(self.signer.build_headers(timestamp_ms, method, signing_path))
        if json_body is not None:
            headers["Content-Type"] = "application/json"

        backoff = 0.5
        last_error: Exception | None = None
        for attempt in range(self.config.kalshi.max_retries + 1):
            try:
                response = await self.client.request(method, path, params=params, json=json_body, headers=headers)
                if response.status_code == 429:
                    raise KalshiAPIError("429 Too Many Requests")
                response.raise_for_status()
                return response.json()
            except (httpx.HTTPError, KalshiAPIError) as exc:
                last_error = exc
                if attempt >= self.config.kalshi.max_retries:
                    break
                LOGGER.warning("Kalshi request failed path=%s attempt=%s error=%s", path, attempt + 1, exc)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 8.0)
        raise KalshiAPIError(f"Request failed for {method} {path}: {last_error}") from last_error

    def _signing_path(self, endpoint_path: str) -> str:
        base_path = urlparse(str(self.client.base_url)).path.rstrip("/")
        clean_endpoint = endpoint_path.split("?")[0]
        if not clean_endpoint.startswith("/"):
            clean_endpoint = f"/{clean_endpoint}"
        return f"{base_path}{clean_endpoint}"

    async def _paginate(
        self,
        path: str,
        items_key: str,
        *,
        params: dict[str, Any] | None = None,
        auth_required: bool = False,
        bucket: str = "read",
    ) -> list[dict[str, Any]]:
        cursor = ""
        collected: list[dict[str, Any]] = []
        base_params = dict(params or {})
        while True:
            page_params = dict(base_params)
            if cursor:
                page_params["cursor"] = cursor
            payload = await self._request("GET", path, params=page_params, auth_required=auth_required, bucket=bucket)
            collected.extend(payload.get(items_key, []))
            cursor = payload.get("cursor") or ""
            if not cursor:
                break
        return collected

    async def get_account_limits(self) -> dict[str, Any]:
        return await self._request("GET", "/account/limits", auth_required=True)

    async def get_balance(self) -> dict[str, Any]:
        return await self._request("GET", "/portfolio/balance", params={"subaccount": self.config.kalshi.subaccount}, auth_required=True)

    async def get_historical_cutoff(self) -> dict[str, Any]:
        return await self._request("GET", "/historical/cutoff")

    async def get_markets(self, **params: Any) -> list[dict[str, Any]]:
        return await self._paginate("/markets", "markets", params=params)

    async def get_market(self, ticker: str) -> dict[str, Any]:
        return await self._request("GET", f"/markets/{ticker}")

    async def get_historical_markets(self, **params: Any) -> list[dict[str, Any]]:
        return await self._paginate("/historical/markets", "markets", params=params)

    async def get_market_orderbook(self, ticker: str) -> dict[str, Any]:
        return await self._request("GET", f"/markets/{ticker}/orderbook")

    async def get_market_candlesticks(
        self,
        series_ticker: str,
        ticker: str,
        start_ts: int,
        end_ts: int,
        interval_minutes: int,
    ) -> dict[str, Any]:
        return await self._request(
            "GET",
            f"/series/{series_ticker}/markets/{ticker}/candlesticks",
            params={
                "start_ts": start_ts,
                "end_ts": end_ts,
                "period_interval": interval_minutes,
                "include_latest_before_start": "true",
            },
        )

    async def get_historical_market_candlesticks(
        self,
        ticker: str,
        start_ts: int,
        end_ts: int,
        interval_minutes: int,
    ) -> dict[str, Any]:
        return await self._request(
            "GET",
            f"/historical/markets/{ticker}/candlesticks",
            params={"start_ts": start_ts, "end_ts": end_ts, "period_interval": interval_minutes},
        )

    async def get_trades(self, **params: Any) -> list[dict[str, Any]]:
        return await self._paginate("/markets/trades", "trades", params=params)

    async def get_historical_trades(self, **params: Any) -> list[dict[str, Any]]:
        return await self._paginate("/historical/trades", "trades", params=params)

    async def get_positions(self, **params: Any) -> list[dict[str, Any]]:
        merged = {"subaccount": self.config.kalshi.subaccount, **params}
        payload = await self._request("GET", "/portfolio/positions", params=merged, auth_required=True)
        return payload.get("market_positions", [])

    async def get_orders(self, **params: Any) -> list[dict[str, Any]]:
        merged = {"subaccount": self.config.kalshi.subaccount, **params}
        return await self._paginate("/portfolio/orders", "orders", params=merged, auth_required=True)

    async def get_historical_orders(self, **params: Any) -> list[dict[str, Any]]:
        merged = {"subaccount": self.config.kalshi.subaccount, **params}
        return await self._paginate("/historical/orders", "orders", params=merged, auth_required=True)

    async def get_fills(self, **params: Any) -> list[dict[str, Any]]:
        merged = {"subaccount": self.config.kalshi.subaccount, **params}
        return await self._paginate("/portfolio/fills", "fills", params=merged, auth_required=True)

    async def get_historical_fills(self, **params: Any) -> list[dict[str, Any]]:
        merged = {"subaccount": self.config.kalshi.subaccount, **params}
        return await self._paginate("/historical/fills", "fills", params=merged, auth_required=True)

    async def create_order(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/portfolio/orders",
            json_body=payload,
            auth_required=True,
            bucket="write",
        )

    async def amend_order(self, order_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._request(
            "POST",
            f"/portfolio/orders/{order_id}/amend",
            json_body=payload,
            auth_required=True,
            bucket="write",
        )

    async def cancel_order(self, order_id: str) -> dict[str, Any]:
        return await self._request(
            "DELETE",
            f"/portfolio/orders/{order_id}",
            params={"subaccount": self.config.kalshi.subaccount},
            auth_required=True,
            bucket="write",
            cost=2,
        )
