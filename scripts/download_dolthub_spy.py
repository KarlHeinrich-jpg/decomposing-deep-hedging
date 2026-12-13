#!/usr/bin/env python3
"""
Download SPY option chains 2024-2026 from DoltHub (no account required).

DoltHub API: post-no-preference/options, table option_chain.
One query per trading date; the table is huge, so range queries time out.
"""

import io
import json
import subprocess
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "dolthub_spy"
OUT.mkdir(parents=True, exist_ok=True)
URL = "https://www.dolthub.com/api/v1alpha1/post-no-preference/options/master"
HEADERS = {"User-Agent": "Mozilla/5.0"}


def fetch_date(date: str, tries: int = 3) -> pd.DataFrame:
    q = f"SELECT * FROM option_chain WHERE date='{date}' AND act_symbol='SPY'"
    for k in range(tries):
        proc = subprocess.run(
            ["curl", "-sL", "--max-time", "90", "--get", "--data-urlencode", f"q={q}", URL],
            capture_output=True,
        )
        if proc.returncode == 0 and proc.stdout:
            try:
                d = json.loads(proc.stdout)
                rows = d.get("rows") or []
                return pd.DataFrame(rows) if rows else pd.DataFrame()
            except Exception:
                pass
        time.sleep(1.5 * (k + 1))
    return pd.DataFrame()


def main():
    panel = pd.read_parquet(ROOT / "data" / "processed" / "daily_panel.parquet")
    dates = panel[(panel["date"] >= "2024-01-01") & (panel["date"] <= "2026-12-01")]["date"]
    dates = pd.to_datetime(dates).dt.strftime("%Y-%m-%d").tolist()
    frames = []
    for i, d in enumerate(dates, 1):
        df = fetch_date(d)
        if not df.empty:
            frames.append(df)
        if i % 50 == 0:
            print(f"[{i}/{len(dates)}] {d}: total rows {sum(len(f) for f in frames)}", flush=True)
            if frames:
                pd.concat(frames, ignore_index=True).to_parquet(OUT / "spy_dolthub_2024_2026.parquet", index=False)
        time.sleep(0.25)
    if frames:
        out = pd.concat(frames, ignore_index=True)
        out.to_parquet(OUT / "spy_dolthub_2024_2026.parquet", index=False)
        print("saved", out.shape, out["date"].nunique(), "dates", flush=True)
    else:
        print("no data downloaded")


if __name__ == "__main__":
    main()
