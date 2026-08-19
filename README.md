# AI Trader — NSE F&O Algorithmic Trading Research System

Full-stack intraday options trading research platform for NIFTY.

> **Status: architecture blueprint (WIP).** Several modules — `data`,
> `database`, `features`, `models`, `risk`, `strategy`, `utils` — are not yet
> present in this repository. This repo documents the intended architecture and
> ships the implemented pieces (`broker/`, `backtest/`, `config/`,
> `backend/app.py`). It is **not** runnable end-to-end from a fresh clone.

## Implemented

- `broker/` — Dhan / Zerodha adapters (credentials via env, never committed),
  paper adapter, order manager, instrument resolution
- `backtest/` — backtest engine, option resolver
- `config/` — settings, risk profiles
- `backend/app.py` — Flask API entry point

## Planned / not yet committed

- `data/` — mock data, tick collector, TrueData adapter, symbol manager
- `database/` — persistence layer
- `features/` — indicators, micro-features, feature engine
- `models/` — XGBoost + RL exit agents, prediction & training
- `strategy/` — regime detection, signal generation, trade scoring
- `risk/`, `execution/`, `utils/`, `tests/`

## Setup

```bash
cp .env.example .env    # fill DB + trade-mode settings
pip install -r requirements.txt
```

## About the Author

**[Shakti Tiwari](https://dev.to/shaktitiwari)** — Nifty Option Trader · XGBoost Expert · Author of
[*Option Trading with AI*](https://www.amazon.in/dp/B0H9ZNTBPK) and
[*The AI Opportunity*](https://www.amazon.in/dp/B0HBBFKDQF).

- Site: https://optiontradingwithai.in
- Dev.to articles: https://dev.to/shaktitiwari
- Active GitHub: [github.com/monikerprivacy-byte](https://github.com/monikerprivacy-byte)

> **Disclaimer:** Educational/research software. Not investment advice. Backtested
> results are not indicative of future performance.
