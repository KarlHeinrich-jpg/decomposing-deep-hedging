#!/usr/bin/env python3
"""
Download SPX option EOD chains from ThetaData (free tier).

Free tier: EOD options from 2023-06-01, one-day delay, no Greeks; the
Greeks can be computed from the EOD quotes. Requires:
  1. a free ThetaData account (no credit card),
  2. the Theta Terminal running locally (v3 API on port 25503).

Usage:
  python scripts/download_thetadata_spx.py --start 2023-06-01 --end 2026-12-01
  python scripts/download_thetadata_spx.py --probe   # check the terminal
  python scripts/download_thetadata_spx.py --symbol SPXW --start 2023-06-01 --end 2026-12-01

Each request pulls one trading date with expiration='*' (the whole chain).
The script respects the free-tier rate limit (about 30 requests/minute).

Output:
  data/raw/thetadata_spx/YYYY-MM-DD.csv
"""

import argparse
import subprocess
import time
import urllib.parse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "thetadata_spx"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "http://127.0.0.1:25503/v3"


def probe():
    url = f"{BASE}/option/history/eod"
    params = {"symbol": "SPX", "expiration": "*",
              "start_date": "20241104", "end_date": "20241104", "format": "csv"}
    full = url + "?" + urllib.parse.urlencode(params)
    proc = subprocess.run(["curl", "-s", "--max-time", "60", full], capture_output=True)
    print("curl exit", proc.returncode, "bytes", len(proc.stdout))
    print(proc.stdout[:500])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-06-01")
    ap.add_argument("--end", default="2026-12-01")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--symbol", default="SPX", help="SPX (AM) or SPXW (PM)")
    ap.add_argument("--max-dte", type=int, default=60)
    ap.add_argument("--sleep", type=float, default=2.2)
    args = ap.parse_args()
    if args.probe:
        probe()
        return

    symbol = args.symbol.upper()
    panel = pd.read_parquet(ROOT / "data" / "processed" / "daily_panel.parquet")
    dates = panel[(panel["date"] >= args.start) & (panel["date"] <= args.end)]["date"]
    dates = pd.to_datetime(dates).dt.strftime("%Y-%m-%d").tolist()
    url = f"{BASE}/option/history/eod"
    for i, d in enumerate(dates, 1):
        out = OUT / f"{symbol}_{d}.csv"
        if out.exists() and out.stat().st_size > 0:
            continue
        params = {"symbol": symbol, "expiration": "*",
                  "start_date": d.replace("-", ""), "end_date": d.replace("-", ""),
                  "format": "csv", "max_dte": args.max_dte}
        full = url + "?" + urllib.parse.urlencode(params)
        for attempt in range(4):
            proc = subprocess.run(["curl", "-s", "--max-time", "180", full], capture_output=True)
            body = proc.stdout
            if proc.returncode == 0 and body and not body.lstrip().startswith(b"{"):
                out.write_bytes(body)
                print(f"[{i}/{len(dates)}] {d}: {len(body)/1e6:.1f} MB", flush=True)
                break
            if body.lstrip().startswith(b"{"):
                print(f"{d}: server message {body[:160]!r}", flush=True)
            else:
                print(f"{d}: curl exit {proc.returncode}; retry {attempt+1}", flush=True)
            time.sleep(10 * (attempt + 1))
        time.sleep(args.sleep)
    print("done")


if __name__ == "__main__":
    main()
