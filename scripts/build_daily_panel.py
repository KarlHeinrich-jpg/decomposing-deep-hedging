#!/usr/bin/env python3
"""
Build the unified daily panel used by the Stacking / DDRL models.

Sources (all in data/raw):
  cboe/           SPX and volatility-index histories (1975+ / 1990+)
  treasury/       US Treasury nominal & real par curves, SOFR, EFFR
  shiller/        monthly S&P 500 dividend yield (1871+)
  nasdaq/         SPY daily OHLCV (2016-12+)
  option_features/ daily SPX option-derived features (2017-06+)
  processed/spx_option_chain/daily_chain_summary.csv (2024-06+)

Output:
  data/processed/daily_panel.parquet / .csv.gz   (full history)
  data/processed/daily_panel_model_start2018.csv (2018-01-01 .. 2026-12-01)
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

END = pd.Timestamp("2026-12-01")
MODEL_START = pd.Timestamp("2018-01-01")


def read_cboe(key: str) -> pd.DataFrame:
    df = pd.read_csv(RAW / "cboe" / f"{key}_daily.csv", parse_dates=["date"])
    value_cols = [c for c in df.columns if c not in ("date", "open", "high", "low")]
    if "close" in df.columns:
        value_cols = ["close"]
    col = value_cols[-1]
    return df[["date", col]].rename(columns={col: key})


def main():
    # --- base calendar: SPX ---
    panel = read_cboe("spx").rename(columns={"spx": "spx_close"})
    for key in ["vix", "vix9d", "vix3m", "vix6m", "vvix", "skew", "vxn", "rvx"]:
        panel = panel.merge(read_cboe(key).rename(columns={key: f"{key}_close"}), on="date", how="left")

    # --- Treasury curve ---
    nom = pd.read_csv(RAW / "treasury" / "ust_nominal_curve_daily.csv", parse_dates=["date"])
    ren = {
        "1_mo": "ust_1m", "2_mo": "ust_2m", "3_mo": "ust_3m", "4_mo": "ust_4m",
        "6_mo": "ust_6m", "15_month": "ust_1_5m", "1_yr": "ust_1y", "2_yr": "ust_2y",
        "3_yr": "ust_3y", "5_yr": "ust_5y", "7_yr": "ust_7y", "10_yr": "ust_10y",
        "20_yr": "ust_20y", "30_yr": "ust_30y",
    }
    nom = nom.rename(columns={k: v for k, v in ren.items() if k in nom.columns})
    panel = panel.merge(nom, on="date", how="left")

    real = pd.read_csv(RAW / "treasury" / "ust_real_curve_daily.csv", parse_dates=["date"])
    real = real.rename(columns={k: f"real_{v}" for k, v in ren.items() if k in real.columns})
    panel = panel.merge(real, on="date", how="left")

    for name in ["sofr", "effr"]:
        df = pd.read_csv(RAW / "treasury" / f"{name}_daily.csv", parse_dates=["date"])
        panel = panel.merge(df.rename(columns={"rate_pct": f"{name}_pct"})[["date", f"{name}_pct"]],
                            on="date", how="left")

    # breakeven inflation (approx, nominal - real)
    if {"ust_5y", "real_ust_5y"}.issubset(panel.columns):
        panel["be_5y"] = panel["ust_5y"] - panel["real_ust_5y"]
    if {"ust_10y", "real_ust_10y"}.issubset(panel.columns):
        panel["be_10y"] = panel["ust_10y"] - panel["real_ust_10y"]

    # --- Shiller monthly dividend yield -> daily ---
    sh = pd.read_csv(RAW / "shiller" / "shiller_monthly.csv", parse_dates=["date"])
    sh = sh.set_index("date")["div_yield"].rename("spx_div_yield")
    sh_daily = sh.reindex(panel["date"]).interpolate(method="linear", limit_area="inside")
    sh_daily = sh_daily.ffill()
    panel["spx_div_yield"] = sh_daily.to_numpy()

    # --- SPY OHLC ---
    spy = pd.read_csv(RAW / "nasdaq" / "spy_daily.csv", parse_dates=["date"])
    spy = spy.rename(columns={c: f"spy_{c}" for c in ["open", "high", "low", "close", "volume"]})
    panel = panel.merge(spy, on="date", how="left")

    # --- option-derived daily features ---
    feat_path = RAW / "option_features" / "spx_options_features_public.csv"
    if feat_path.exists():
        feat = pd.read_csv(feat_path, parse_dates=["date"])
        drop = [c for c in feat.columns if c in ("day_name",)]
        feat = feat.drop(columns=drop)
        feat = feat.rename(columns={c: f"optfeat_{c}" for c in feat.columns if c != "date"})
        panel = panel.merge(feat, on="date", how="left")

    # --- daily option-chain summary (2024-06+) ---
    chain_path = OUT / "spx_option_chain" / "daily_chain_summary.csv"
    if chain_path.exists():
        ch = pd.read_csv(chain_path, parse_dates=["date"])
        ch = ch.rename(columns={
            "n_contracts": "chain_n_contracts", "n_expiries": "chain_n_expiries",
            "atm_iv_20_45d": "chain_atm_iv", "median_rel_spread": "chain_median_rel_spread",
        })
        keep = ["date", "chain_n_contracts", "chain_n_expiries", "chain_atm_iv", "chain_median_rel_spread"]
        panel = panel.merge(ch[keep], on="date", how="left")

    # --- option surface features from the chain panels (2010+) ---
    surf_path = OUT / "option_features_daily.parquet"
    if surf_path.exists():
        sf = pd.read_parquet(surf_path)
        sf = sf.rename(columns={c: f"opt_{c}" for c in sf.columns if c != "date"})
        panel = panel.merge(sf, on="date", how="left")

    # --- intraday 5-min realised variance (2020-02+) ---
    rv_path = OUT / "rv_intraday_spy.csv"
    if rv_path.exists():
        rv = pd.read_csv(rv_path, parse_dates=["date"])
        for src, dst in [("rv5", "rv5_ann"), ("bv5", "bv5_ann"), ("jump_var", "jump_ann"),
                         ("rsv_pos", "rsv_pos_ann"), ("rsv_neg", "rsv_neg_ann")]:
            rv[dst] = 252.0 * rv[src]
        rv["rv5_sqrt_ann"] = np.sqrt(rv["rv5_ann"])
        panel = panel.merge(
            rv[["date", "rv5_ann", "bv5_ann", "jump_ann", "rsv_pos_ann", "rsv_neg_ann",
                "rv5_sqrt_ann", "n_5min"]],
            on="date", how="left",
        )

    # ------------------------------------------------------------------
    # Derived features
    # ------------------------------------------------------------------
    panel = panel.sort_values("date").reset_index(drop=True)
    lr = np.log(panel["spx_close"]).diff()
    panel["ret_spx"] = lr
    panel["rv2"] = lr ** 2

    # SPY intraday range estimators (available 2016-12+)
    o, h, l, c = (panel[f"spy_{x}"] for x in ["open", "high", "low", "close"])
    ok = (o > 0) & (h > 0) & (l > 0) & (c > 0) & (h >= l)
    hl = np.log(h / l)
    co = np.log(c / o)
    panel["gk_var"] = np.where(
        ok, 0.5 * hl ** 2 - (2 * np.log(2) - 1) * co ** 2, np.nan
    )
    panel["park_var"] = np.where(ok, hl ** 2 / (4 * np.log(2)), np.nan)
    panel["rs_var"] = np.where(
        ok,
        np.log(h / c) * np.log(h / o) + np.log(l / c) * np.log(l / o),
        np.nan,
    )
    # Yang-Zhang style overnight + close-to-close combination (approx, no open jump adjust)
    oc = np.log(o / c.shift(1))
    panel["yz_var"] = np.where(
        ok,
        (oc ** 2) + 0.5 * co ** 2 + 0.5 * panel["rs_var"],
        np.nan,
    )

    # annualised realized variance (variance units)
    for w in [5, 22, 66, 252]:
        panel[f"rv_cc_ann_{w}"] = 252.0 * panel["rv2"].rolling(w, min_periods=max(2, w // 2)).mean()
        panel[f"rv_gk_ann_{w}"] = 252.0 * panel["gk_var"].rolling(w, min_periods=max(2, w // 2)).mean()

    # cross-sectional / term-structure features
    panel["vix_slope_9d"] = panel["vix9d_close"] / panel["vix_close"] - 1.0
    panel["vix_slope_3m"] = panel["vix3m_close"] / panel["vix_close"] - 1.0
    panel["vix_slope_6m"] = panel["vix6m_close"] / panel["vix_close"] - 1.0
    panel["vix_curvature"] = (panel["vix9d_close"] - 2 * panel["vix_close"] + panel["vix3m_close"]) / panel["vix_close"]
    panel["vix_ret_5"] = panel["vix_close"].pct_change(5, fill_method=None)
    panel["skew_change_5"] = panel["skew_close"].diff(5)

    # variance risk premium: implied variance (30d) minus realised variance
    rv_ref = panel["rv_cc_ann_22"].where(panel["rv_gk_ann_22"].isna(), panel["rv_gk_ann_22"])
    panel["vrp_30d"] = (panel["vix_close"] / 100.0) ** 2 - rv_ref

    # best available realised variance: intraday 5-min > daily OHLC > close-to-close
    panel["rv_best_ann"] = panel["rv5_ann"]
    panel["rv_best_ann"] = panel["rv_best_ann"].fillna(panel["rv_gk_ann_22"])
    panel["rv_best_ann"] = panel["rv_best_ann"].fillna(panel["rv_cc_ann_22"])
    panel["vrp_best"] = (panel["vix_close"] / 100.0) ** 2 - panel["rv_best_ann"]
    # HAR-style lags of the daily variance
    panel["rv_d1"] = panel["rv5_ann"]
    panel["rv_d5"] = panel["rv5_ann"].rolling(5, min_periods=3).mean()
    panel["rv_d22"] = panel["rv5_ann"].rolling(22, min_periods=11).mean()
    panel["jump_share"] = panel["jump_ann"] / panel["rv5_ann"]

    # drawdown / momentum
    panel["spx_high_252"] = panel["spx_close"].rolling(252, min_periods=60).max()
    panel["spx_drawdown"] = panel["spx_close"] / panel["spx_high_252"] - 1.0
    panel["spx_ret_22"] = panel["spx_close"].pct_change(22)
    panel["spx_ret_252"] = panel["spx_close"].pct_change(252)

    # rolling moments
    panel["ret_skew_22"] = lr.rolling(22, min_periods=15).skew()
    panel["ret_kurt_22"] = lr.rolling(22, min_periods=15).kurt()

    # 30d option-implied variance vs VIX (chain period only)
    panel["chain_iv_gap"] = panel["chain_atm_iv"] - panel["vix_close"] / 100.0

    panel = panel[panel["date"] <= END].reset_index(drop=True)
    panel.to_parquet(OUT / "daily_panel.parquet", index=False, compression="zstd")
    panel.to_csv(OUT / "daily_panel.csv.gz", index=False, compression="gzip")

    model = panel[panel["date"] >= MODEL_START].copy()
    model["split"] = np.select(
        [
            model["date"] <= pd.Timestamp("2022-12-31"),
            model["date"] <= pd.Timestamp("2023-12-31"),
        ],
        ["train", "valid"],
        default="test",
    )
    model.to_csv(OUT / "daily_panel_model_start2018.csv", index=False)
    print(f"daily_panel: {panel.shape}, {panel['date'].min().date()} -> {panel['date'].max().date()}")
    print(f"model sample: {model.shape}, {model['date'].min().date()} -> {model['date'].max().date()}")
    key = ["spx_close", "vix_close", "vix3m_close", "ust_10y", "sofr_pct", "spx_div_yield",
           "rv_cc_ann_22", "rv_gk_ann_22", "vrp_30d", "optfeat_mean_skew", "chain_atm_iv"]
    print("missing rate (2018+):")
    print(model[[c for c in key if c in model.columns]].isna().mean().round(4).to_string())


if __name__ == "__main__":
    main()
