#!/usr/bin/env python3
"""
Compute daily realized variance measures from the 3-second SPY snapshots in
data/raw/kaggle_intraday/intraday_market.zip (weekly CSVs, 2020-02 .. 2026-12).

For each trading day (regular session 09:30-16:00 ET) we build a 5-minute
price grid and compute:
  rv5      : sum of squared 5-min log returns (daily variance)
  bv5      : bipower variation (pi/2) * sum |r_i||r_{i-1}|
  rsv_pos  : realized semi-variance, positive returns
  rsv_neg  : realized semi-variance, negative returns
  jump_var : max(rv5 - bv5, 0)
  n_5min   : number of 5-min returns
  day_open, day_close : first/last regular-session price

Output: data/processed/rv_intraday_spy.csv
"""

import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = ROOT / "data" / "raw" / "kaggle_intraday" / "intraday_market.zip"
OUT = ROOT / "data" / "processed" / "rv_intraday_spy.csv"


def process_member(zf: zipfile.ZipFile, name: str):
    with zf.open(name) as fh:
        raw = fh.read()
    text = raw.decode("utf-8-sig", errors="ignore")
    first_line = text.split("\n", 1)[0]
    if "TimeStamp" in first_line:
        sep = "\t" if "\t" in first_line else ","
        df = pd.read_csv(
            io.StringIO(text), sep=sep, usecols=["TimeStamp", "SPY"],
            parse_dates=["TimeStamp"], on_bad_lines="skip",
        )
    else:
        # headerless weekly files: ID, TimeStamp, /ES, /NQ, /RTY, SPY, ...
        df = pd.read_csv(
            io.StringIO(text), header=None, usecols=[1, 5],
            names=["TimeStamp", "SPY"], parse_dates=["TimeStamp"],
            on_bad_lines="skip",
        )
    df["SPY"] = pd.to_numeric(df["SPY"], errors="coerce")
    df = df.dropna(subset=["SPY"])
    df = df[(df["SPY"] > 0) & (df["TimeStamp"].dt.dayofweek < 5)]
    t = df["TimeStamp"].dt.time
    df = df[(t >= pd.Timestamp("09:30").time()) & (t < pd.Timestamp("16:00").time())]
    if df.empty:
        return []
    df = df.set_index("TimeStamp").sort_index()
    rows = []
    for date, day in df.groupby(df.index.date):
        px = day["SPY"].resample("5min").last().dropna()
        if len(px) < 30:
            continue
        r = np.log(px).diff().dropna()
        if len(r) < 20:
            continue
        rv = float(np.sum(r ** 2))
        bv = float((np.pi / 2) * np.sum(np.abs(r.to_numpy()[1:]) * np.abs(r.to_numpy()[:-1])))
        rows.append({
            "date": pd.Timestamp(date),
            "rv5": rv,
            "bv5": bv,
            "rsv_pos": float(np.sum(r[r > 0] ** 2)),
            "rsv_neg": float(np.sum(r[r < 0] ** 2)),
            "jump_var": max(rv - bv, 0.0),
            "n_5min": int(len(r)),
            "day_open": float(px.iloc[0]),
            "day_close": float(px.iloc[-1]),
        })
    return rows


def main():
    zip_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ZIP_PATH
    rows = []
    with zipfile.ZipFile(zip_path) as zf:
        members = sorted(n for n in zf.namelist() if n.lower().endswith(".csv") and "example" not in n.lower())
        print(f"{len(members)} weekly files", flush=True)
        for i, name in enumerate(members, 1):
            try:
                rows.extend(process_member(zf, name))
            except Exception as exc:  # noqa: BLE001
                print(f"SKIP {name}: {type(exc).__name__}: {exc}", flush=True)
            if i % 25 == 0:
                print(f"[{i}/{len(members)}] {name}", flush=True)
    out = pd.DataFrame(rows).drop_duplicates(subset=["date"]).sort_values("date")
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT}: {len(out)} days, {out['date'].min().date()} -> {out['date'].max().date()}")
    print(out.tail(3).to_string(index=False))


if __name__ == "__main__":
    main()
