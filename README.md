# Kalshi weather-market pricing and risk system

A Python research and paper-trading system for [Kalshi](https://kalshi.com)'s daily high-temperature markets, built around New York City (series `KXHIGHNY`, settled on the Central Park reading). It pulls Kalshi order books and settlements, joins them with National Weather Service forecasts and NOAA climate records, prices each contract with a calibrated probability model, and paper-trades the contracts where the edge survives fees, spread and slippage.

Built March to April 2026.

## Results

- Covered **3,085** NYC daily-temperature contracts and validated settlement for **2,598** of them against NOAA/NWS records
- **0.146 Brier score** over **2,214** walk-forward predictions, and **30% lower** holdout error
- Paper execution only: live order placement is off unless `allow_live_orders` is set, and production mode refuses to start without it

## How it works

```
Kalshi REST + WebSocket ──┐
NWS forecasts + obs ──────┼──> SQLite store ──> dataset ──> fair-value model ──> ladder ranking ──> paper trading
NOAA climate records ─────┘        │                              │                   │                │
                                   └── settlement validation ─────┴── walk-forward ───┴── risk limits ──┴── reports
```

1. **Data collection** (`clients/`, `data/`, `weather/`): async clients for the Kalshi REST and WebSocket APIs with signed requests and token-bucket rate limits, plus NWS and NOAA clients. Everything lands in a local SQLite store.
2. **Settlement validation** (`weather/validation.py`, `weather/settlement.py`): checks each contract's Kalshi result against the official climate record, so the model only trains on contracts whose outcome is confirmed.
3. **Fair value** (`weather/fair_value.py`): a climatology baseline and an NWS-forecast model, with histogram calibration, a time-based out-of-sample split, walk-forward evaluation, Brier score and reliability bins. Features are built only from data available before each decision, to avoid look-ahead leakage.
4. **Ranking and decisions** (`weather/ladder_ranking.py`, `weather/decision_audit.py`): ranks each day's ladder of temperature contracts by net edge after fees, spread and slippage, and records why each one was or wasn't traded.
5. **Paper trading and risk** (`weather/paper_trading.py`, `risk/manager.py`): simulated fills with per-order, per-market, total-notional and daily-loss limits, plus a file-based kill switch.
6. **Operations** (`monitoring/`, `supervision.py`, `weather/readiness.py`): collection-health checks, alerts, raw event logs with retention, and a readiness report that gates any move beyond paper trading.

## Run it

Requires Python 3.13 or newer.

```bash
pip install -r requirements.txt
cp config.example.toml config.toml

python -m kalshi_bot.cli doctor --config config.toml                # check config and credentials
python -m kalshi_bot.cli weather --help                             # data, model and paper-trading commands
python -m kalshi_bot.cli weather paper-trade-weather --help
```

Public market data works without credentials. For authenticated endpoints, set `KALSHI_API_KEY_ID` and `KALSHI_PRIVATE_KEY_PATH` in your environment. NOAA climate data needs a free `NOAA_CDO_TOKEN`. No keys are stored in this repo.

## Tests

The suite has 89 tests covering request signing, order books, risk limits, backtests, the weather dataset and fair-value model, paper trading and the readiness gates. None of them call the live exchange.

```bash
pip install -e ".[dev]"
pytest
```

## Layout

| Path | What it holds |
|---|---|
| `kalshi_bot/cli.py` | Typer CLI: `doctor`, `backfill`, `backtest`, `run`, `report`, `preflight`, and the `weather` command group |
| `kalshi_bot/clients/` | Kalshi REST and WebSocket clients, request signing, rate limiting, NWS and NOAA clients |
| `kalshi_bot/weather/` | Settlement validation, dataset building, fair-value models, ranking, paper trading, reports |
| `kalshi_bot/risk/`, `kalshi_bot/execution/` | Risk limits and the order engine |
| `kalshi_bot/storage/` | SQLite persistence |
| `kalshi_bot/monitoring/` | Logging and metrics |
| `tests/` | 89 pytest tests with a recorded exchange-session fixture |

This is a personal research project, not investment advice.
