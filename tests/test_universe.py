from __future__ import annotations

from datetime import UTC, datetime, timedelta

from kalshi_bot.config import AppConfig
from kalshi_bot.data.universe import UniverseSelector


def test_universe_treats_active_markets_as_tradable() -> None:
    config = AppConfig.model_validate(
        {
            "kalshi": {"environment": "demo"},
            "universe": {
                "series_ticker": "KXHIGHNY",
                "min_volume_fp": "0",
                "min_open_interest_fp": "0",
                "max_spread_cents": 100,
            },
        }
    )
    close_time = (datetime.now(UTC) + timedelta(hours=2)).isoformat()

    selected = UniverseSelector(config).filter_markets(
        [
            {
                "ticker": "KXHIGHNY-26APR23-T68",
                "series_ticker": "KXHIGHNY",
                "status": "active",
                "close_time": close_time,
                "yes_bid_dollars": "0.55",
                "yes_ask_dollars": "0.69",
                "volume_fp": "1.00",
                "open_interest_fp": "1.00",
                "tick_size": "0.01",
            }
        ]
    )

    assert [market.ticker for market in selected] == ["KXHIGHNY-26APR23-T68"]
