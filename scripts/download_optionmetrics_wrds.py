#!/usr/bin/env python3
"""
Template: download SPX / SPXW option prices from WRDS OptionMetrics.

This is the licensed route recommended for the final paper. It requires:
  * a WRDS account with OptionMetrics access,
  * `pip install wrds`,
  * credentials configured (running `python -c "import wrds; wrds.Connection()"` once
    stores them in ~/.pgpass).

Usage:
    python scripts/download_optionmetrics_wrds.py --start 2018-01-01 --end 2026-06-30

Output:
    data/raw/wrds_optionmetrics/spx_opprcd_<year>.parquet
    columns: date, secid, ticker, exdate, cp_flag, strike, bid, ask, volume,
             open_interest, iv, delta, gamma, vega, theta

Notes:
  * OptionMetrics stores strikes x1000 (strike_price / 1000).
  * Tables are yearly: optionm.opprcd2018 ... optionm.opprcd2026.
  * The exact column names have been stable for years, but verify with
    `db.describe_table('optionm', 'opprcd2024')` before a long run.
  * The query is chunked by month to keep memory bounded.
"""

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "wrds_optionmetrics"

COLUMNS = [
    "date", "secid", "symbol", "exdate", "cp_flag", "strike_price",
    "best_bid", "best_offer", "volume", "open_interest",
    "impl_volatility", "delta", "gamma", "vega", "theta",
]


def month_ranges(start: pd.Timestamp, end: pd.Timestamp):
    cur = start.normalize().replace(day=1)
    while cur <= end:
        nxt = (cur + pd.offsets.MonthBegin(1)).normalize()
        yield max(cur, start), min(nxt - pd.Timedelta(days=1), end)
        cur = nxt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default="2026-06-30")
    args = ap.parse_args()
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    OUT.mkdir(parents=True, exist_ok=True)

    import wrds  # imported here so the rest of the repo does not require it

    db = wrds.Connection()
    print("connected to WRDS")

    sec = db.raw_sql(
        "SELECT secid, ticker, secname, index_flag "
        "FROM optionm.secnmd WHERE ticker IN ('SPX','SPXW')"
    )
    print(sec.to_string(index=False))
    secids = sorted(sec["secid"].astype(int).unique().tolist())
    if not secids:
        raise SystemExit("No SPX/SPXW secids found in optionm.secnmd")
    id_list = ",".join(map(str, secids))

    for year in range(start.year, end.year + 1):
        table = f"optionm.opprcd{year}"
        frames = []
        for a, b in month_ranges(max(start, pd.Timestamp(f"{year}-01-01")),
                                 min(end, pd.Timestamp(f"{year}-12-31"))):
            q = f"""
                SELECT {', '.join(COLUMNS)}
                FROM {table}
                WHERE secid IN ({id_list})
                  AND date BETWEEN '{a.date()}' AND '{b.date()}'
            """
            df = db.raw_sql(q)
            if not df.empty:
                frames.append(df)
            print(f"  {table} {a.date()}..{b.date()}: {len(df):,} rows", flush=True)
        if not frames:
            continue
        out = pd.concat(frames, ignore_index=True)
        out["strike"] = pd.to_numeric(out["strike_price"], errors="coerce") / 1000.0
        out = out.rename(columns={
            "best_bid": "bid", "best_offer": "ask",
            "impl_volatility": "iv", "cp_flag": "cp",
        })
        out["date"] = pd.to_datetime(out["date"])
        out["exdate"] = pd.to_datetime(out["exdate"])
        keep = ["date", "secid", "symbol", "exdate", "cp", "strike", "bid", "ask",
                "volume", "open_interest", "iv", "delta", "gamma", "vega", "theta"]
        path = OUT / f"spx_opprcd_{year}.parquet"
        out[keep].to_parquet(path, index=False, compression="zstd")
        print(f"wrote {path}: {len(out):,} rows", flush=True)

    db.close()


if __name__ == "__main__":
    main()
