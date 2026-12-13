# ThetaData free tier — SPX option EOD, 2023-06 → 2026-12

There is no free, no-account source for a long SPX option-chain history. The
closest legitimate free source is ThetaData's free tier:

* SPX and SPXW **EOD option chains** from **2023-06-01** onward;
* one-day delay, **no Greeks** (we compute Black--Scholes Greeks from the
  EOD quotes; SPX options are European);
* free account, **no credit card**;
* local Theta Terminal required (v3 API on `127.0.0.1:25503`);
* rate limit about 20--30 requests/minute.

## Setup

1. Create a free account: <https://www.thetadata.net/subscriptions> (choose the
   Free plan).
2. Download and install the **Theta Terminal**: <https://www.thetadata.net/>
   (the terminal is a small Java application).
3. Start the terminal and log in; wait until it reports that the server is
   ready on port 25503.
4. Check the connection:

```bash
python scripts/download_thetadata_spx.py --probe
```

5. Download the SPX chains (one request per trading day, whole chain per day):

```bash
python scripts/download_thetadata_spx.py --symbol SPX  --start 2023-06-01 --end 2026-12-01
python scripts/download_thetadata_spx.py --symbol SPXW --start 2023-06-01 --end 2026-12-01
```

Output: `data/raw/thetadata_spx/SPX_YYYY-MM-DD.csv` and
`SPXW_YYYY-MM-DD.csv`. At ~30 requests/minute, each symbol takes about
45--60 minutes for the full window.

## Why this is useful

The 2023-06 → 2026-12 window contains the 2024-08 volatility spike, the
2025-04 tariff shock, and the 2026 volatility episodes. It is a genuine
out-of-sample SPX test on European index options, unlike the SPY ETF chains
used for 2010-2023.

## Next step after the download

The processing pipeline can reuse the existing scripts:

1. compute IV and Black--Scholes Greeks from the EOD bid/ask (SPX is European);
2. build monthly or daily 30-day ATM call episodes;
3. evaluate the simulation-trained MLP/diffusion policies zero-shot and after
   fine-tuning on 2023-2024;
4. test on 2025-2026.

Once the CSVs exist, run the processing pipeline described in the paper; the expected
result is the same CVaR/turnover table as in the paper, but on true SPX data.
