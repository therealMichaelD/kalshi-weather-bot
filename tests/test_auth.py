from __future__ import annotations

import base64
from pathlib import Path

import httpx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from kalshi_bot.config import AppConfig
from kalshi_bot.clients.auth import AuthContext, RequestSigner
from kalshi_bot.clients.rest import KalshiRestClient


def test_request_signer_round_trip(tmp_path: Path) -> None:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption(),
    )
    key_path = tmp_path / "kalshi.key"
    key_path.write_bytes(pem)

    signer = RequestSigner(AuthContext(api_key_id="demo-key", private_key_path=key_path))
    signature = signer.sign("1700000000000", "GET", "/trade-api/v2/portfolio/balance?subaccount=0")

    public_key = private_key.public_key()
    public_key.verify(
        base64.b64decode(signature),
        RequestSigner.build_message("1700000000000", "GET", "/trade-api/v2/portfolio/balance?subaccount=0"),
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
        hashes.SHA256(),
    )


def test_rest_client_signs_full_trade_api_path(tmp_path: Path) -> None:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption(),
    )
    key_path = tmp_path / "kalshi.key"
    key_path.write_bytes(pem)

    captured_headers: dict[str, str] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(request.headers)
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(handler)
    config = AppConfig.model_validate(
        {
            "kalshi": {
                "environment": "demo",
                "api_key_id": "demo-key-id",
                "private_key_path": str(key_path),
            },
            "universe": {"series_ticker": "KXHIGHNY"},
        }
    )
    client = KalshiRestClient(config, transport=transport)

    import asyncio

    asyncio.run(client.get_account_limits())
    asyncio.run(client.aclose())

    normalized = {key.lower(): value for key, value in captured_headers.items()}
    timestamp = normalized["kalshi-access-timestamp"]
    signature = normalized["kalshi-access-signature"]
    private_key.public_key().verify(
        base64.b64decode(signature),
        RequestSigner.build_message(timestamp, "GET", "/trade-api/v2/account/limits"),
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
        hashes.SHA256(),
    )
