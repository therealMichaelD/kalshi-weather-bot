from __future__ import annotations

from decimal import Decimal

from kalshi_bot.clients.websocket import OrderBookBook


def test_orderbook_snapshot_and_delta() -> None:
    book = OrderBookBook("KXHIGHNY-TEST")
    top = book.apply_snapshot(
        {
            "yes_dollars_fp": [["0.2000", "10.00"], ["0.2500", "5.00"]],
            "no_dollars_fp": [["0.6000", "8.00"]],
        },
        seq=1,
    )
    assert top.best_yes_bid == Decimal("0.2500")
    assert top.best_yes_ask == Decimal("0.4000")

    top = book.apply_delta(
        {
            "market_ticker": "KXHIGHNY-TEST",
            "price_dollars": "0.2600",
            "delta_fp": "3.00",
            "side": "yes",
            "ts": "2026-04-23T20:00:00Z",
        },
        seq=2,
    )
    assert top.best_yes_bid == Decimal("0.2600")
    assert top.best_no_ask == Decimal("0.7400")
