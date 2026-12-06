from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa


@dataclass(slots=True)
class AuthContext:
    api_key_id: str
    private_key_path: Path


class RequestSigner:
    def __init__(self, context: AuthContext) -> None:
        self.context = context
        with context.private_key_path.open("rb") as handle:
            self._private_key = serialization.load_pem_private_key(handle.read(), password=None)
        if not isinstance(self._private_key, rsa.RSAPrivateKey):
            raise TypeError("Kalshi signing requires an RSA private key")

    @staticmethod
    def build_message(timestamp_ms: str | int, method: str, path: str) -> bytes:
        timestamp = str(timestamp_ms)
        canonical_path = path.split("?")[0]
        return f"{timestamp}{method.upper()}{canonical_path}".encode("utf-8")

    def sign(self, timestamp_ms: str | int, method: str, path: str) -> str:
        message = self.build_message(timestamp_ms, method, path)
        signature = self._private_key.sign(
            message,
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
            hashes.SHA256(),
        )
        return base64.b64encode(signature).decode("utf-8")

    def build_headers(self, timestamp_ms: str | int, method: str, path: str) -> dict[str, str]:
        return {
            "KALSHI-ACCESS-KEY": self.context.api_key_id,
            "KALSHI-ACCESS-SIGNATURE": self.sign(timestamp_ms, method, path),
            "KALSHI-ACCESS-TIMESTAMP": str(timestamp_ms),
        }
