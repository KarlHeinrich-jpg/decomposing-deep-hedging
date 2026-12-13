# Data inventory

> **Public repository note.** This inventory covers the full local data package. The public GitHub repository includes only the subset listed in the root `README.md`; entries for raw vendor option chains and the large processed chains are not part of the public repository.

| file | size (MB) | rows | coverage |
|---|---:|---:|---|
| `data/processed/daily_panel.csv.gz` | 3.37 |  |  |
| `data/processed/daily_panel.parquet` | 3.48 | 13088 | 1975-01-02 → 2026-12-01 |
| `data/processed/daily_panel_model_start2018.csv` | 2.99 | 2241 | 2018-01-02 → 2026-12-01 |
| `data/processed/option_features_daily.parquet` | 0.37 | 3669 | 2010-01-04 → 2026-11-24 |
| `data/processed/rv_intraday_spy.csv` | 0.23 | 1744 | 2020-01-27 → 2026-12-04 |
| `data/processed/spx_option_chain/daily_chain_summary.csv` | 0.02 | 168 | 2024-06-03 → 2025-03-13 |
| `data/processed/spx_option_chain/spx_chain_2024.parquet` | 128.2 | 2750056 | 2024-06-03 → 2024-12-31 |
| `data/processed/spx_option_chain/spx_chain_2025.parquet` | 51.13 | 1086496 | 2025-01-02 → 2025-03-13 |
| `data/processed/spx_option_chain/spx_chain_2026.parquet` | 0.46 | 6136 | 2026-11-24 → 2026-11-24 |
| `data/processed/spy_option_chain/spy_chain_2010.parquet` | 9.09 | 321067 | 2010-01-04 → 2010-12-31 |
| `data/processed/spy_option_chain/spy_chain_2011.parquet` | 10.86 | 376302 | 2011-01-03 → 2011-12-30 |
| `data/processed/spy_option_chain/spy_chain_2012.parquet` | 12.27 | 435698 | 2012-01-03 → 2012-12-31 |
| `data/processed/spy_option_chain/spy_chain_2013.parquet` | 13.4 | 485791 | 2013-01-02 → 2013-12-31 |
| `data/processed/spy_option_chain/spy_chain_2014.parquet` | 15.77 | 563523 | 2014-01-03 → 2014-12-31 |
| `data/processed/spy_option_chain/spy_chain_2015.parquet` | 18.42 | 634760 | 2015-01-02 → 2015-12-31 |
| `data/processed/spy_option_chain/spy_chain_2016.parquet` | 19.98 | 711448 | 2016-01-04 → 2016-12-30 |
| `data/processed/spy_option_chain/spy_chain_2017.parquet` | 23.33 | 809623 | 2017-01-03 → 2017-12-29 |
| `data/processed/spy_option_chain/spy_chain_2018.parquet` | 32.42 | 1064732 | 2018-01-02 → 2018-12-31 |
| `data/processed/spy_option_chain/spy_chain_2019.parquet` | 34.28 | 1106760 | 2019-01-02 → 2019-12-31 |
| `data/processed/spy_option_chain/spy_chain_2020.parquet` | 55.19 | 1669327 | 2020-01-02 → 2020-12-31 |
| `data/processed/spy_option_chain/spy_chain_2021.parquet` | 63.42 | 1895314 | 2021-01-04 → 2021-12-31 |
| `data/processed/spy_option_chain/spy_chain_2022.parquet` | 55.39 | 1681082 | 2022-01-03 → 2022-12-30 |
| `data/processed/spy_option_chain/spy_chain_2023.parquet` | 42.17 | 1326619 | 2023-01-03 → 2023-12-29 |
| `data/processed/spy_option_chain/spy_chain_summary.csv` | 0.0 | 14 |  |
| `data/raw/cboe/rvx_daily.csv` | 0.15 | 4324 | 2009-09-16 → 2026-12-01 |
| `data/raw/cboe/skew_daily.csv` | 0.17 | 9281 | 1990-01-02 → 2026-12-01 |
| `data/raw/cboe/spx_daily.csv` | 0.24 | 13088 | 1975-01-02 → 2026-12-01 |
| `data/raw/cboe/vix3m_daily.csv` | 0.15 | 4327 | 2009-09-18 → 2026-12-01 |
| `data/raw/cboe/vix6m_daily.csv` | 0.16 | 4759 | 2008-01-02 → 2026-12-01 |
| `data/raw/cboe/vix9d_daily.csv` | 0.14 | 4001 | 2011-01-04 → 2026-12-01 |
| `data/raw/cboe/vix_daily.csv` | 0.32 | 9328 | 1990-01-02 → 2026-12-01 |
| `data/raw/cboe/vvix_daily.csv` | 0.09 | 5158 | 2006-03-06 → 2026-12-01 |
| `data/raw/cboe/vxn_daily.csv` | 0.15 | 4333 | 2009-09-14 → 2026-12-01 |
| `data/raw/kaggle_intraday/intraday_market.zip` | 821.52 |  |  |
| `data/raw/kaggle_spx_2026/SPX_Call_Long_24112026_YF.xlsx` | 0.27 |  |  |
| `data/raw/kaggle_spx_2026/SPX_Call_Medium_24112026_YF.xlsx` | 0.09 |  |  |
| `data/raw/kaggle_spx_2026/SPX_Call_Short_24112026_YF.xlsx` | 0.15 |  |  |
| `data/raw/kaggle_spx_2026/SPX_Put_Long_24112026_YF.xlsx` | 0.32 |  |  |
| `data/raw/kaggle_spx_2026/SPX_Put_Medium_24112026_YF.xlsx` | 0.11 |  |  |
| `data/raw/kaggle_spx_2026/SPX_Put_Short_24112026_YF.xlsx` | 0.15 |  |  |
| `data/raw/kaggle_spx_2026/SPX_Yahoo_Finance_Six_File_Research_Summary_2026-11-24.xlsx` | 0.02 |  |  |
| `data/raw/kaggle_spy_options/spy_eod_2010.parquet` | 16.01 | 262978 |  |
| `data/raw/kaggle_spy_options/spy_eod_2011.parquet` | 17.83 | 285265 |  |
| `data/raw/kaggle_spy_options/spy_eod_2012.parquet` | 20.31 | 340926 |  |
| `data/raw/kaggle_spy_options/spy_eod_2013.parquet` | 21.03 | 361258 |  |
| `data/raw/kaggle_spy_options/spy_eod_2014.parquet` | 25.32 | 421454 |  |
| `data/raw/kaggle_spy_options/spy_eod_2015.parquet` | 29.5 | 492643 |  |
| `data/raw/kaggle_spy_options/spy_eod_2016.parquet` | 32.09 | 544085 |  |
| `data/raw/kaggle_spy_options/spy_eod_2017.parquet` | 35.97 | 609530 |  |
| `data/raw/kaggle_spy_options/spy_eod_2018.parquet` | 46.02 | 755129 |  |
| `data/raw/kaggle_spy_options/spy_eod_2019.parquet` | 53.78 | 834075 |  |
| `data/raw/kaggle_spy_options/spy_eod_2020.parquet` | 76.78 | 1164401 |  |
| `data/raw/kaggle_spy_options/spy_eod_2021.parquet` | 85.63 | 1277698 |  |
| `data/raw/kaggle_spy_options/spy_eod_2022.parquet` | 75.41 | 1146980 |  |
| `data/raw/kaggle_spy_options/spy_eod_2023.parquet` | 60.59 | 972162 |  |
| `data/raw/manifest_market_data.json` | 0.0 |  |  |
| `data/raw/nasdaq/spy_daily.csv` | 0.13 | 2511 | 2016-12-05 → 2026-12-01 |
| `data/raw/option_features/spx_options_features_public.csv` | 0.42 | 2118 | 2017-06-01 → 2025-10-31 |
| `data/raw/shiller/ie_data.xls` | 1.63 |  |  |
| `data/raw/shiller/shiller_monthly.csv` | 0.08 | 1833 | 1871-01-15 → 2023-09-15 |
| `data/raw/treasury/effr_daily.csv` | 0.12 | 6637 | 2000-07-03 → 2026-12-01 |
| `data/raw/treasury/sofr_daily.csv` | 0.04 | 2164 | 2018-04-02 → 2026-12-01 |
| `data/raw/treasury/ust_nominal_curve_daily.csv` | 0.62 | 9235 | 1990-01-02 → 2026-12-01 |
| `data/raw/treasury/ust_real_curve_daily.csv` | 0.21 | 5982 | 2003-01-02 → 2026-12-01 |
| `data/raw/optiondata_repo/ (Cboe SPX snapshots, 10,200 parquet parts)` | 1702.17 | 7.6M contracts | 2024-06-03 → 2025-03-13 |
