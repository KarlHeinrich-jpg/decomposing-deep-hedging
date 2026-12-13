# ThetaData SPX option EOD data (2023-06 → 2026-12)

## Source

- Provider: ThetaData (<https://www.thetadata.net/>), **free tier**.
- Account: the user's free account (no credit card).
- Local Theta Terminal v3, API on `127.0.0.1:25503`.
- Coverage: **2023-06-01 → 2026-12-01**, trading days, one EOD snapshot per day.
- Root: `SPX` (AM-settled monthly) and `SPXW` (PM-settled weekly/monthly).
- Each request uses `expiration=*` and `max_dte=60`, so the file contains all
  expirations within 60 days, all strikes.
- Free-tier fields: OHLC, volume, count, NBBO bid/ask (no vendor Greeks; we
  compute Black--Scholes Greeks from the mid quote; SPX options are European).

## Files

- Raw: `data/raw/thetadata_spx/SPX_YYYY-MM-DD.csv`, `SPXW_YYYY-MM-DD.csv`.
- Columns: `symbol, expiration, strike, right, created, last_trade, open, high,
  low, close, volume, count, bid_size, bid_exchange, bid, bid_condition,
  ask_size, ask_exchange, ask, ask_condition`.
- Compact ATM panel: `data/processed/spx_thetadata/spx_atm_<year>.parquet`,
  filtered to `0 <= DTE <= 100` and `0.85 <= K/S <= 1.15`.

## Quality checks

- ATM delta from the recomputed IV is about 0.51 (as expected for a 31-day ATM
  call).
- ATM IV is close to the VIX: 2023-06-02 IV 12.95% vs VIX 14.6;
  2023-11-14 IV 13.58% vs VIX 14.16.
- The 2024-08-05 volatility spike and the 2025-04 tariff shock are inside the
  sample.

## Processing scripts

| Script | Purpose |
|---|---|
| `scripts/download_thetadata_spx.py` | Download SPX/SPXW EOD chains (free tier). |
| `scripts/build_spx_atm_panel.py` | Build the compact ATM panel (DTE 0–100, K/S 0.85–1.15). |
| `experiments/real_spx_thetadata.py` | 30-day ATM call episodes, zero-shot and fine-tuned MLP/diffusion, 2025–2026 out-of-sample, month-block bootstrap. |

The SPX P&L is computed **mark-to-market**: the short call is closed at the EOD
mid on the last day of the 20-trading-day episode. This avoids the AM-settlement
basis of the monthly SPX contract and matches the daily hedging frequency.

## Licensing

ThetaData's terms apply. The raw files are stored locally for research and are
not redistributed. For a journal submission, cite the provider and follow its
redistribution policy.
