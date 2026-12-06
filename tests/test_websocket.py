from __future__ import annotations

from kalshi_bot.clients.websocket import KalshiWebSocketClient, WSSubscription


def test_subscribe_message_for_multiple_markets() -> None:
    message = KalshiWebSocketClient.build_subscribe_message(
        1,
        WSSubscription(channels=["ticker", "trade"], market_tickers=["A", "B"]),
    )
    assert message["id"] == 1
    assert message["params"]["channels"] == ["ticker", "trade"]
    assert message["params"]["market_tickers"] == ["A", "B"]
