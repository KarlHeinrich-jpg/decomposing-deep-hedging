#!/usr/bin/env python3
"""
Consolidate the raw Cboe SPX/SPXW option-chain snapshots (gar-c/OptionData)
into a tidy, research-ready parquet dataset.

Input : data/raw/optiondata_repo/Options_Data/date=YYYY-MM-DD/part=*/part-0.parquet
Output: data/processed/spx_option_chain/spx_chain_<year>.parquet
        data/processed/spx_option_chain/daily_chain_summary.csv

Cleaning rules:
  - keep quotes with bid > 0, ask >= bid > 0
  - implied vol must be in (0.005, 5.0)
  - recompute Black-76 delta / gamma / vega from the vendor forward (f), t and IV
  - drop duplicate (date, exp, K, option) rows (keep the more liquid one)
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "optiondata_repo" / "Options_Data"
OUT_DIR = ROOT / "data" / "processed" / "spx_option_chain"

KEEP = [
    "exp", "option", "K", "bid", "ask", "mid", "last", "volume", "open_int",
    "iv", "bsiv", "bsdelta", "bstheta", "dollar_gamma", "S", "f", "r", "q",
    "dte", "isAM", "bidaskspread", "implied_variance",
]


def black76(s, f, k, t, r, sigma, cp):
    """Vectorised Black-76 price and greeks with respect to spot."""
    sqt = np.sqrt(np.maximum(t, 1e-8))
    d1 = (np.log(f / k) + 0.5 * sigma ** 2 * t) / (sigma * sqt)
    d2 = d1 - sigma * sqt
    disc = np.exp(-r * t)
    nd1 = norm.pdf(d1)
    is_call = np.asarray(cp) == "c"
    delta = np.where(is_call, disc * norm.cdf(d1), -disc * norm.cdf(-d1))
    gamma = disc * nd1 / (f * sigma * sqt)
    vega = disc * f * nd1 * sqt
    return delta, gamma, vega


def load_one(path: Path, date: pd.Timestamp) -> pd.DataFrame:
    names = set(pq.read_schema(path).names)
    cols = [c for c in KEEP if c in names and c != "mid"]
    if "last" not in names and "last_trade_price" in names:
        cols.append("last_trade_price")
    df = pd.read_parquet(path, columns=cols)
    if df.empty:
        return df
    if "last" not in df.columns:
        df["last"] = df.get("last_trade_price", np.nan)
    for c in KEEP:
        if c not in df.columns:
            df[c] = np.nan
    df["date"] = date
    df["exp"] = pd.to_datetime(df["exp"], errors="coerce")
    df["mid"] = (df["bid"] + df["ask"]) / 2.0
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["iv_use"] = df["bsiv"].where(df["bsiv"].between(0.005, 5.0), df["iv"])
    df["t"] = df["dte"].clip(lower=0.5) / 365.0
    ok = (
        (df["bid"] > 0)
        & (df["ask"] >= df["bid"])
        & df["iv_use"].between(0.005, 5.0)
        & (df["K"] > 0)
        & (df["f"] > 0)
    )
    df = df[ok].copy()
    df["spread"] = df["ask"] - df["bid"]
    df["spread_rel"] = np.where(df["mid"] > 0, df["spread"] / df["mid"], np.nan)
    df["log_moneyness"] = np.log(df["K"] / df["f"])
    df["cp"] = df["option"].astype(str).str.lower().str[0]
    d, g, v = black76(
        df["S"].to_numpy(), df["f"].to_numpy(), df["K"].to_numpy(),
        df["t"].to_numpy(), df["r"].to_numpy(), df["iv_use"].to_numpy(), df["cp"].to_numpy(),
    )
    df["delta"] = d
    df["gamma"] = g
    df["vega"] = v
    df["dollar_gamma_calc"] = g * df["S"] ** 2 / 100.0
    df["is_otm"] = np.where(
        df["cp"] == "c", df["K"] >= df["f"], df["K"] <= df["f"]
    )
    df = df.drop_duplicates(subset=["date", "exp", "K", "option", "isAM"], keep="first")
    cols = [
        "date", "exp", "dte", "t", "isAM", "cp", "K", "bid", "ask", "mid", "last",
        "volume", "open_int", "iv_use", "S", "f", "r", "q", "delta", "gamma", "vega",
        "spread", "spread_rel", "log_moneyness", "dollar_gamma_calc", "is_otm",
    ]
    return df[cols]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    date_dirs = sorted(p for p in RAW_DIR.iterdir() if p.is_dir())
    print(f"{len(date_dirs)} snapshot dates", flush=True)

    years = {}
    summary = []
    t0 = time.time()
    for i, ddir in enumerate(date_dirs, 1):
        date = pd.Timestamp(ddir.name.replace("date=", ""))
        parts = sorted(ddir.glob("part=*/part-0.parquet"))
        frames = [load_one(p, date) for p in parts]
        frames = [f for f in frames if not f.empty]
        if not frames:
            continue
        day = clean(pd.concat(frames, ignore_index=True))
        years.setdefault(date.year, []).append(day)
        atm = day[(day["log_moneyness"].abs() < 0.01) & (day["dte"].between(20, 45))]
        summary.append({
            "date": date,
            "n_contracts": len(day),
            "n_expiries": day["exp"].nunique(),
            "spot": day["S"].iloc[0],
            "fwd": day["f"].iloc[0],
            "rate_median": day["r"].median(),
            "div_yield_median": day["q"].median(),
            "atm_iv_20_45d": atm["iv_use"].median(),
            "median_rel_spread": day["spread_rel"].median(),
        })
        if i % 20 == 0:
            print(f"[{i}/{len(date_dirs)}] {date.date()} rows={len(day)} elapsed={time.time()-t0:.0f}s", flush=True)

    for year, frames in years.items():
        out = pd.concat(frames, ignore_index=True)
        path = OUT_DIR / f"spx_chain_{year}.parquet"
        out.to_parquet(path, index=False, compression="zstd")
        print(f"wrote {path}: {len(out):,} rows, {out['date'].nunique()} dates", flush=True)

    sdf = pd.DataFrame(summary).sort_values("date")
    sdf.to_csv(OUT_DIR / "daily_chain_summary.csv", index=False)
    print(f"wrote daily summary: {len(sdf)} dates")
    print(sdf.tail(3).to_string(index=False))


if __name__ == "__main__":
    main()
