# Data package — Random-process × Stacking × DDRL dynamic hedging

Downloaded: 2026-12-07. All series are clipped at **2026-12-01** as requested.
Raw files: `data/raw/` · Processed files: `data/processed/` · Full file list: [`data_inventory.md`](data_inventory.md)

> **Public repository note.** This document describes the full local data package used during development. The public GitHub repository includes only the small public series and processed panels listed in the root `README.md`. Raw vendor option chains (`raw/kaggle_spy_options`, `raw/kaggle_intraday`, `raw/thetadata_spx`, `raw/optiondata_repo`, `raw/kaggle_spx_2026`) and the large processed chains are not redistributed because of licensing and size; the download and processing scripts are included.

---

## 1. What is in the package

| Block | File(s) | Coverage | Rows / contracts |
|---|---|---|---|
| S&P 500 spot | `raw/cboe/spx_daily.csv` | **1975-01-02 → 2026-12-01** | 13,088 days |
| VIX complex | `raw/cboe/{vix,vix9d,vix3m,vix6m,vvix,skew,vxn,rvx}_daily.csv` | VIX 1990→, VIX3M/6M 2008/09→, VIX9D 2011→, VVIX 2006→, SKEW 1990→ | 4k–9.3k rows each |
| US Treasury curves | `raw/treasury/ust_{nominal,real}_curve_daily.csv` | nominal **1990-01-02 → 2026-12-01**; real 2003→ | 9,235 / 5,982 days |
| Policy rates | `raw/treasury/{sofr,effr}_daily.csv` | SOFR 2018-04→; EFFR 2000-07→ | 2,164 / 6,637 days |
| Dividend yield | `raw/shiller/shiller_monthly.csv` | 1871-01 → **2023-09** (source file last update) | 1,833 months |
| SPY spot + OHLC | `raw/nasdaq/spy_daily.csv` | 2016-12-05 → 2026-12-01 | 2,511 days |
| **SPY option chains** | `raw/kaggle_spy_options/spy_eod_<year>.parquet` | **2010-01 → 2023-12** | 13.4M contracts after cleaning |
| **SPX option chains** | `raw/optiondata_repo/` → `processed/spx_option_chain/spx_chain_<year>.parquet` | **2024-06-03 → 2025-03-13** | 3.84M contracts, 54 expiries/day |
| **SPX EOD chains (ThetaData)** | `raw/thetadata_spx/` → `processed/spx_thetadata/spx_atm_<year>.parquet` | **2023-06-01 → 2026-12-01** | 879 days; 1.0M ATM contracts (full chain raw, filtered ATM panel) |
| **SPX snapshot** | `raw/kaggle_spx_2026/` → `processed/spx_option_chain/spx_chain_2026.parquet` | **2026-11-24** (closest to 2026-12-01) | 6,136 contracts, 17 expiries |
| Intraday RV | `raw/kaggle_intraday/intraday_market.zip` → `processed/rv_intraday_spy.csv` | **2020-01-27 → 2026-12-04** | 1,744 trading days, 5-min RV/BV/jumps |
| Option surface features | `processed/option_features_daily.parquet` | 2010-01-04 → 2026-11-24 | 3,669 days × 14 features |
| Option volume/skew features | `raw/option_features/spx_options_features_public.csv` | 2017-06-01 → 2025-10-31 | 2,118 days |
| **Unified daily panel** | `processed/daily_panel.parquet` | **1975-01-02 → 2026-12-01** | 13,088 × 111 |
| **Model sample (2018+)** | `processed/daily_panel_model_start2018.csv` | 2018-01-02 → 2026-12-01 | 2,241 × 112 incl. `split` |

Split column: `train` 2018–2022, `valid` 2023, `test` 2024-01-01 → 2026-12-01.

---

## 2. Sources, access method and licences

| Source | What | Access | Licence note |
|---|---|---|---|
| Cboe CDN (`cdn.cboe.com/api/global/us_indices/daily_prices/`) | SPX, VIX complex, SKEW, VXN, RVX daily history | direct CSV, no key | Cboe website terms; free for research with attribution |
| US Treasury (`home.treasury.gov`) | daily par yield curves (nominal/real) | yearly CSV, no key | public domain |
| NY Fed (`markets.newyorkfed.org`) | SOFR, EFFR | JSON API, no key | public |
| Yale/Shiller (`econ.yale.edu/~shiller/data/ie_data.xls`) | monthly S&P 500 dividend yield | direct XLS | academic use, cite Shiller |
| Nasdaq (`api.nasdaq.com`) | SPY daily OHLCV | JSON API, no key | Nasdaq terms; research use |
| GitHub `gar-c/OptionData` | Cboe SPX/SPXW end-of-day snapshots (bid/ask/IV/Greeks per contract) | git clone, MIT | MIT repo; underlying Cboe quotes subject to Cboe terms |
| Kaggle `dudesurfin/spy-options-eod-volatility-surface-2010-2023` | SPY EOD chains 2010–2023 (wide Yahoo-style format) | public download, MIT | Yahoo-derived; vendor terms may still apply |
| Kaggle `brtnsmth/intraday-market-data` | 3-second snapshots of SPY/ES/VIX etc., weekly files 2020-02→2026-12 | public download, **CC0** | public domain per uploader |
| Kaggle `rhojha/...spx-options-data-24-november-2026` | SPX chain snapshot 2026-11-24 (Yahoo) | public download, MIT | Yahoo-derived |
| Kaggle `kamham/...spx-options-20172025` + GitHub `khamidieh/...` | daily SPX option-derived features (volume, OI, straddle, skew) | public, MIT | cite original |

**Important for publication:** the SPY/SPX chain files above are free redistribution of vendor quotes (Yahoo/Cboe). For a journal submission, the refereed results should be reproduced with a licensed source (OptionMetrics IvyDB via WRDS, Cboe DataShop/LiveVol, or ThetaData) — the pipeline is source-agnostic and the loader scripts are in `scripts/`.

---

## 3. Quality checks performed

| Check | Result |
|---|---|
| SPY chain spot vs Nasdaq SPY close | median abs error **0.015%**, p95 **0.06%** (2018, 2020, 2023) |
| SPY ATM 20–45d IV vs VIX | correlation **0.973 / 0.990 / 0.981** (2018 / 2020 / 2023) |
| SPY IV level bias vs VIX | −3.5 / −5.1 / −2.2 vol pts — **use VIX for the level, surface data for skew/term structure** |
| SPX (Cboe) ATM IV vs VIX | correlation **0.982** across 2024-06→2026-11 |
| Daily 5-min RV vs VIX² | correlation 0.76; top days 2020-03-16 (VIX 82.7), 2020-03-12, 2020-03-23, 2025-04-07 — sensible |
| Variance risk premium `VIX² − RV` | mean **+2.3%** variance, 25–75%: +1.3%…+3.1% — positive premium as expected |
| Option quote filters | bid > 0, ask ≥ bid, IV ∈ (0.5%, 500%), 1 ≤ DTE ≤ 400, 0.65 ≤ K/S ≤ 1.35 |

Rejected after validation (kept out of `processed/`):

- Kaggle *“S&P 500 daily options data 2010–2023”* — actually only 2010-01→2013-12; underlying spot off by **4.4% median**, ATM IV vs VIX correlation **0.46**.
- Kaggle *“Cboe S&P 500 IV surface 2000–2026”* — spot column inconsistent with SPX, ATM IV vs VIX correlation **0.54**.
- DoltHub `post-no-preference/options` — option_chain table returned 0 rows / timeouts.
- Stooq / Yahoo direct — bot challenges / IP rate limiting (worked around with primary sources above).

---

## 4. Known gaps (and how to close them)

1. **SPX chains 2014-01 → 2023-05 are not in the free package.** We use SPY chains 2010–2023 as the hedging-instrument proxy (same underlying, American-style, 1/10 notional), plus true SPX chains for 2024-06→2025-03, the 2026-11-24 snapshot, and the ThetaData SPX/SPXW EOD sample from 2023-06→2026-12.
   - Fill with **OptionMetrics IvyDB** (WRDS) using `scripts/download_optionmetrics_wrds.py`.
   - Or request access to the gated Hugging Face dataset `Hardy0102/quant-research-dataset` (SPX options 2015–2025, 34.3M rows, OptionMetrics-derived). Access is approved by hand and requires accepting the vendor licence.
   - ThetaData free tier gives SPX EOD options from **2023-06** (no Greeks; compute them yourself).
2. **The ThetaData free tier covers 2023-06 → 2026-12** (EOD, no vendor Greeks; IV/Greeks recomputed from the mid quote). The 2018–2022 period still requires OptionMetrics/WRDS or a paid vendor.
3. **Dividend yield after 2023-09** is held at the last Shiller value. Within 2024-06→2025-03 the chain-implied carry is available (column `q` in the raw snapshots) but noisy; for the paper, take the zero curve and dividend yield from OptionMetrics.
4. **Intraday RV starts 2020-01.** For 2018–2019 the panel uses Garman–Klass / close-to-close proxies (`rv_gk_ann_22`, `rv_cc_ann_22`). `rv_best_ann` stitches the two.
5. **No true SPX 1-minute data.** RV is built from 3-second **SPY** snapshots (5-min grid). Adjust for the SPY/SPX basis if needed; RV is scale-invariant to first order.

---

## 5. Directory layout

```
data/
  raw/
    cboe/                  # SPX + volatility indices
    treasury/              # UST curves, SOFR, EFFR
    shiller/               # monthly dividend yield
    nasdaq/                # SPY daily OHLCV
    optiondata_repo/       # 10,200 Cboe SPX snapshot parquet parts (2024-06→2025-03)
    kaggle_spy_options/    # SPY EOD chains 2010-2023 (yearly parquet, wide)
    kaggle_spx_2026/       # SPX snapshot 2026-11-24 (xlsx)
    kaggle_intraday/       # 3-sec snapshots, weekly CSVs zipped (2020-02→2026-12)
    option_features/       # public SPX option-derived daily features
  processed/
    daily_panel.parquet    # 1975→2026, 111 columns
    daily_panel_model_start2018.csv
    option_features_daily.parquet
    rv_intraday_spy.csv
    spx_option_chain/      # tidy SPX chains (2024, 2025, 2026)
    spy_option_chain/      # tidy SPY chains (2010-2023)
docs/
  DATA_README.md
  data_inventory.md
scripts/
  download_market_data.py       # Cboe + Treasury + NY Fed + Nasdaq + Shiller + features
  build_option_dataset.py       # raw Cboe SPX parts -> tidy SPX chains
  build_daily_panel.py          # merge everything -> daily_panel
  process_spy_options.py        # wide Kaggle SPY -> tidy long chains
  process_spx_snapshot_2026.py  # 2026-11-24 snapshot -> tidy chain
  build_option_features.py      # ATM term structure / skew / butterfly per day
  build_rv_intraday.py          # 3-sec snapshots -> 5-min RV/BV/jumps
  make_inventory.py             # regenerate docs/data_inventory.md
  download_optionmetrics_wrds.py# licensed extension (template)
```

---

## 6. Reproduction order

```bash
python scripts/download_market_data.py        # daily macro / vol / rates
python scripts/build_option_dataset.py        # Cboe SPX snaps -> tidy chains
python scripts/process_spy_options.py         # Kaggle SPY -> tidy chains
python scripts/process_spx_snapshot_2026.py   # 2026-11-24 snapshot
python scripts/build_option_features.py       # surface features
python scripts/build_rv_intraday.py           # 5-min RV from 3-sec snapshots
python scripts/build_daily_panel.py           # unified panel (1975-2026)
python scripts/make_inventory.py              # inventory docs
```

Data volumes: ~3.5 GB on disk (raw + processed). Runtime: ~12 minutes end-to-end on an M-series laptop.

---

## 7. Key columns in `daily_panel.parquet`

| Column | Meaning |
|---|---|
| `spx_close`, `spy_*` | S&P 500 index close; SPY OHLCV |
| `vix_close`, `vix9d_close`, `vix3m_close`, `vix6m_close` | implied-vol term structure |
| `vvix_close`, `skew_close` | vol-of-vol and tail-risk index |
| `vix_slope_3m`, `vix_curvature` | term-structure slope/curvature |
| `ust_1m … ust_30y`, `real_ust_5y/10y`, `be_5y/10y` | nominal/real curve, breakevens |
| `sofr_pct`, `effr_pct` | policy/funding rates |
| `spx_div_yield` | interpolated monthly dividend yield |
| `ret_spx`, `rv2` | daily return and squared return |
| `gk_var`, `park_var`, `rs_var`, `yz_var` | range-based variance estimators |
| `rv_cc_ann_{5,22,66,252}`, `rv_gk_ann_*` | annualised rolling variance |
| `rv5_ann`, `bv5_ann`, `jump_ann`, `rsv_pos_ann`, `rsv_neg_ann` | intraday 5-min RV, bipower, jump, semi-variances (2020+) |
| `rv_best_ann` | stitched best available RV |
| `vrp_30d`, `vrp_best` | variance risk premium |
| `opt_atm_iv_{7,30,60,90,180,365}` | ATM implied-vol term structure from chains |
| `opt_skew_30`, `opt_butterfly_30`, `opt_atm_put_call_gap` | 30-day skew/butterfly/put-call IV gap |
| `opt_iv_term_slope_30_90` | 30d→90d IV slope |
| `optfeat_*` | public SPX option volume/OI/straddle/skew features |
| `chain_atm_iv`, `chain_median_rel_spread` | Cboe SPX chain liquidity/summary (2024-06+) |
| `opt_source` | `SPY` or `SPX` chain used for the surface features |
| `split` | train / valid / test (model CSV only) |

---

## 8. Extension with licensed data (recommended before submission)

```bash
pip install wrds
python scripts/download_optionmetrics_wrds.py --start 2018-01-01 --end 2026-06-30
```

The script pulls `optionm.opprcd<year>` for SPX/SPXW, renames to the same schema as
`processed/spx_option_chain/`, and can be swapped into `build_daily_panel.py`.

Gated Hugging Face alternative (no WRDS needed, but access must be approved):

```python
from huggingface_hub import snapshot_download
snapshot_download("Hardy0102/quant-research-dataset", repo_type="dataset",
                  allow_patterns=["us/options/spx_option_prices/**"])
```

ThetaData (free EOD from 2023-06, paid intraday back to 2012/2016/2020):
<https://www.thetadata.net/subscriptions>

Cboe DataShop / LiveVol (paid, full OPRA history):
<https://datashop.cboe.com/>

FirstRateData (paid, SPX chains from 2013; free one-day sample verified):
<https://firstratedata.com/>
