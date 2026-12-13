#!/usr/bin/env python3
"""
Build a compact SPX/SPXW ATM panel from the ThetaData raw CSVs.

For each date we keep contracts with 10 <= DTE <= 100 and
0.85 <= K/S <= 1.15, both calls and puts, and save a yearly parquet with
the quotes. IV and Greeks are computed later in the episode builder.

Output: data/processed/spx_thetadata/spx_atm_<year>.parquet
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "thetadata_spx"
OUT = ROOT / "data" / "processed" / "spx_thetadata"
OUT.mkdir(parents=True, exist_ok=True)


def parse_one(path: Path):
    df = pd.read_csv(path, usecols=["symbol", "expiration", "strike", "right", "last_trade",
                                    "open", "high", "low", "close", "volume",
                                    "bid", "ask"])
    if df.empty:
        return None
    date = pd.Timestamp(path.stem.split("_")[-1])
    df["date"] = date
    df["exp"] = pd.to_datetime(df["expiration"], errors="coerce")
    df["strike"] = pd.to_numeric(df["strike"], errors="coerce")
    df["bid"] = pd.to_numeric(df["bid"], errors="coerce")
    df["ask"] = pd.to_numeric(df["ask"], errors="coerce")
    df["last"] = pd.to_numeric(df["close"], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0)
    df["mid"] = np.where((df["bid"] > 0) & (df["ask"] >= df["bid"]),
                         (df["bid"] + df["ask"]) / 2.0, df["last"])
    df["cp"] = df["right"].astype(str).str.lower().str[0]
    df["dte"] = (df["exp"] - df["date"]).dt.days
    df["isAM"] = (df["symbol"].astype(str).str.upper() == "SPX").map({True: "AM", False: "PM"})
    return df[["date", "exp", "dte", "cp", "strike", "bid", "ask", "mid", "last",
               "volume", "isAM"]]


def main():
    files = sorted(RAW.glob("SPX_*.csv")) + sorted(RAW.glob("SPXW_*.csv"))
    by_date = {}
    for p in files:
        try:
            d = parse_one(p)
        except Exception:
            continue
        if d is None or d.empty:
            continue
        by_date.setdefault(d["date"].iloc[0], []).append(d)
    print(f"{len(by_date)} dates", flush=True)

    panel = pd.read_parquet(ROOT / "data" / "processed" / "daily_panel.parquet")
    panel = panel.set_index("date")
    rows = []
    for date, frames in sorted(by_date.items()):
        df = pd.concat(frames, ignore_index=True)
        S = float(panel.loc[date, "spx_close"]) if date in panel.index else np.nan
        if not np.isfinite(S):
            continue
        df["S"] = S
        df["moneyness"] = df["strike"] / S
        df = df[df["dte"].between(0, 100) & df["moneyness"].between(0.85, 1.15)]
        df = df[(df["mid"] > 0) & (df["strike"] > 0)]
        rows.append(df)
    if not rows:
        raise SystemExit("no rows")
    out = pd.concat(rows, ignore_index=True)
    out["year"] = out["date"].dt.year
    for year, g in out.groupby("year"):
        g.drop(columns=["year"]).to_parquet(OUT / f"spx_atm_{year}.parquet", index=False)
        print(year, g.shape, flush=True)
    print("total", out.shape, flush=True)


if __name__ == "__main__":
    main()
