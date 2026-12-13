#!/usr/bin/env python3
"""
Convert the wide Yahoo-style SPY EOD option files (Kaggle, 2010-2023) into a
tidy long panel suitable for hedging research.

Input : data/raw/kaggle_spy_options/spy_eod_<year>.parquet
Output: data/processed/spy_option_chain/spy_chain_<year>.parquet
        data/processed/spy_option_chain/spy_chain_summary.csv

Filters:
  - quote date must be a weekday (Yahoo snapshots occasionally include weekends)
  - 1 <= DTE <= 400, 0.65 <= K/S <= 1.35
  - bid > 0, ask >= bid
  - implied vol kept when 1% < IV < 500%
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "kaggle_spy_options"
OUT = ROOT / "data" / "processed" / "spy_option_chain"
OUT.mkdir(parents=True, exist_ok=True)


def wide_to_long(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [c.strip("[]") for c in df.columns]
    df["QUOTE_DATE"] = pd.to_datetime(df["QUOTE_DATE"], errors="coerce")
    df["EXPIRE_DATE"] = pd.to_datetime(df["EXPIRE_DATE"], errors="coerce")
    df = df[df["QUOTE_DATE"].dt.dayofweek < 5]
    base = df[["QUOTE_DATE", "EXPIRE_DATE", "DTE", "STRIKE", "UNDERLYING_LAST"]].copy()
    base.columns = ["date", "exp", "dte", "K", "S"]

    out = []
    for cp, pre in [("c", "C_"), ("p", "P_")]:
        leg = base.copy()
        leg["cp"] = cp
        leg["bid"] = df[f"{pre}BID"].to_numpy()
        leg["ask"] = df[f"{pre}ASK"].to_numpy()
        leg["last"] = df[f"{pre}LAST"].to_numpy() if f"{pre}LAST" in df else np.nan
        leg["iv"] = df[f"{pre}IV"].to_numpy()
        leg["volume"] = df[f"{pre}VOLUME"].to_numpy() if f"{pre}VOLUME" in df else np.nan
        leg["delta"] = df[f"{pre}DELTA"].to_numpy() if f"{pre}DELTA" in df else np.nan
        leg["gamma"] = df[f"{pre}GAMMA"].to_numpy() if f"{pre}GAMMA" in df else np.nan
        leg["vega"] = df[f"{pre}VEGA"].to_numpy() if f"{pre}VEGA" in df else np.nan
        leg["theta"] = df[f"{pre}THETA"].to_numpy() if f"{pre}THETA" in df else np.nan
        out.append(leg)
    long = pd.concat(out, ignore_index=True)

    long["mid"] = (long["bid"] + long["ask"]) / 2.0
    long["iv"] = long["iv"].where(long["iv"].between(0.01, 5.0))
    long["moneyness"] = long["K"] / long["S"]
    ok = (
        long["dte"].between(1, 400)
        & long["moneyness"].between(0.65, 1.35)
        & (long["bid"] > 0)
        & (long["ask"] >= long["bid"])
        & (long["K"] > 0)
        & (long["S"] > 0)
    )
    long = long[ok].copy()
    long["spread"] = long["ask"] - long["bid"]
    long["spread_rel"] = long["spread"] / long["mid"]
    long = long.drop_duplicates(subset=["date", "exp", "K", "cp"], keep="first")
    cols = ["date", "exp", "dte", "cp", "K", "bid", "ask", "mid", "last", "volume",
            "iv", "delta", "gamma", "vega", "theta", "S", "moneyness", "spread", "spread_rel"]
    return long[cols].sort_values(["date", "exp", "K", "cp"]).reset_index(drop=True)


def main():
    summary = []
    for path in sorted(RAW.glob("spy_eod_*.parquet")):
        year = int(path.stem.split("_")[-1])
        raw = pd.read_parquet(path)
        long = wide_to_long(raw)
        out = OUT / f"spy_chain_{year}.parquet"
        long.to_parquet(out, index=False, compression="zstd")
        summary.append({
            "year": year,
            "rows": len(long),
            "dates": long["date"].nunique(),
            "contracts_per_day": len(long) / max(long["date"].nunique(), 1),
            "iv_share": long["iv"].notna().mean(),
            "median_rel_spread": long["spread_rel"].median(),
        })
        print(f"{year}: {len(long):>9,} rows, {long['date'].nunique():>3} dates -> {out.name}", flush=True)

    sdf = pd.DataFrame(summary)
    sdf.to_csv(OUT / "spy_chain_summary.csv", index=False)
    print(sdf.to_string(index=False))


if __name__ == "__main__":
    main()
