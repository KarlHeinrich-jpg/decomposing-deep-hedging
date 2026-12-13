#!/usr/bin/env python3
"""
Download free daily market data for the DDRL hedging project.

Sources:
  1. Cboe index history CSVs (SPX, VIX complex, SKEW, VXN, RVX)
  2. FRED (Treasury constant-maturity yields, breakevens, VIX, SP500, SOFR, HY OAS)
  3. Nasdaq API (SPY daily OHLCV)
  4. Shiller ie_data.xls (monthly S&P 500 dividend yield, 1871+)
  5. SPX options derived features (Kaggle-derived public CSV, 2017-2025)

All series are clipped to <= END_DATE (2026-12-01) as requested.
Raw files are written under data/raw/<source>/ and a manifest is produced.
"""

import io
import json
import subprocess
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
END_DATE = pd.Timestamp("2026-12-01")
START_FLOOR = pd.Timestamp("1900-01-01")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    )
}

SESSION = requests.Session()
SESSION.headers.update(HEADERS)


def fetch(url: str, tries: int = 6, sleep: float = 2.0, timeout: int = 120) -> bytes:
    last = None
    for k in range(tries):
        try:
            r = SESSION.get(url, timeout=timeout)
            if r.status_code == 200 and len(r.content) > 0:
                return r.content
            last = f"HTTP {r.status_code}"
        except Exception as exc:  # noqa: BLE001
            last = repr(exc)
        time.sleep(sleep * (k + 1))
    raise RuntimeError(f"failed {url}: {last}")


def fetch_curl(url: str, tries: int = 3, timeout: int = 90) -> bytes:
    """Fallback downloader using the system curl (FRED blocks python-requests)."""
    last = None
    for k in range(tries):
        proc = subprocess.run(
            ["curl", "-sL", "--max-time", str(timeout), "-A", HEADERS["User-Agent"], url],
            capture_output=True,
        )
        if proc.returncode == 0 and len(proc.stdout) > 0:
            return proc.stdout
        last = f"curl exit {proc.returncode}"
        time.sleep(2.0 * (k + 1))
    raise RuntimeError(f"curl failed {url}: {last}")


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def manifest_row(source, name, path, df, date_col="date"):
    dates = pd.to_datetime(df[date_col], errors="coerce")
    return {
        "source": source,
        "name": name,
        "file": str(path.relative_to(ROOT)),
        "rows": int(len(df)),
        "start": str(dates.min().date()) if dates.notna().any() else None,
        "end": str(dates.max().date()) if dates.notna().any() else None,
    }


# ----------------------------------------------------------------------------
# 1. Cboe index histories
# ----------------------------------------------------------------------------
CBOE_FILES = {
    "SPX_History.csv": "spx",
    "VIX_History.csv": "vix",
    "VIX3M_History.csv": "vix3m",
    "VIX6M_History.csv": "vix6m",
    "VIX9D_History.csv": "vix9d",
    "VVIX_History.csv": "vvix",
    "SKEW_History.csv": "skew",
    "VXN_History.csv": "vxn",
    "RVX_History.csv": "rvx",
}


def download_cboe(manifest):
    base = "https://cdn.cboe.com/api/global/us_indices/daily_prices/"
    out_dir = RAW / "cboe"
    for fname, key in CBOE_FILES.items():
        path = out_dir / f"{key}_daily.csv"
        if path.exists():
            df = pd.read_csv(path, parse_dates=["date"])
            manifest.append(manifest_row("cboe", key, path, df))
            print(f"[cboe] {key}: cached {len(df)} rows")
            continue
        content = fetch(base + fname)
        df = pd.read_csv(io.BytesIO(content))
        df.columns = [c.strip().lower() for c in df.columns]
        df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y", errors="coerce")
        df = df.dropna(subset=["date"]).sort_values("date")
        df = df[df["date"] <= END_DATE].reset_index(drop=True)
        save_csv(df, path)
        manifest.append(manifest_row("cboe", key, path, df))
        print(f"[cboe] {key}: {len(df)} rows {df['date'].min().date()} -> {df['date'].max().date()}")


# ----------------------------------------------------------------------------
# 2. US Treasury par yield curves (nominal since 1990, real since 2003)
#    plus NY Fed SOFR / EFFR.  (FRED's CSV endpoint throttles aggressively.)
# ----------------------------------------------------------------------------
def _treasury_year(year: int, curve_type: str, out_dir: Path):
    url = (
        "https://home.treasury.gov/resource-center/data-chart-center/"
        f"interest-rates/daily-treasury-rates.csv/{year}/all"
        f"?type={curve_type}&field_tdr_date_value={year}&page&_format=csv"
    )
    try:
        content = fetch_curl(url, tries=2, timeout=45)
        df = pd.read_csv(io.BytesIO(content))
    except RuntimeError:
        return None
    if df.empty or "Date" not in df.columns:
        return None
    df["date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y", errors="coerce")
    df = df.dropna(subset=["date"]).drop(columns=["Date"])
    df.columns = [c.strip().lower().replace(" ", "_").replace(".", "") for c in df.columns]
    return df


def download_rates(manifest):
    out_dir = RAW / "treasury"
    out_dir.mkdir(parents=True, exist_ok=True)

    for curve_type, tag, first_year in [
        ("daily_treasury_yield_curve", "nominal", 1990),
        ("daily_treasury_real_yield_curve", "real", 2003),
    ]:
        frames = []
        year_files = []
        for year in range(first_year, 2027):
            df = _treasury_year(year, curve_type, out_dir)
            if df is None or df.empty:
                continue
            year_files.append(df)
            frames.append(df)
            time.sleep(0.4)
        if not frames:
            print(f"[treasury] {tag}: no data")
            continue
        panel = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["date"])
        panel = panel.sort_values("date")
        panel = panel[panel["date"] <= END_DATE].reset_index(drop=True)
        panel.to_csv(out_dir / f"ust_{tag}_curve_daily.csv", index=False)
        manifest.append(manifest_row("us_treasury", f"ust_{tag}_curve", out_dir / f"ust_{tag}_curve_daily.csv", panel))
        print(f"[treasury] {tag}: {len(panel)} rows {panel['date'].min().date()} -> {panel['date'].max().date()}")

    # NY Fed policy rates
    nyfed = {
        "sofr": "https://markets.newyorkfed.org/api/rates/secured/sofr/search.json"
                "?startDate=2018-04-02&endDate=2026-12-01",
        "effr": "https://markets.newyorkfed.org/api/rates/unsecured/effr/search.json"
                "?startDate=2000-01-01&endDate=2026-12-01",
    }
    for name, url in nyfed.items():
        payload = json.loads(fetch_curl(url))
        rows = payload.get("refRates", [])
        df = pd.DataFrame(rows)
        if df.empty:
            print(f"[nyfed] {name}: empty")
            continue
        df["date"] = pd.to_datetime(df["effectiveDate"], errors="coerce")
        keep = ["date", "percentRate", "volumeInBillions"]
        for col in keep:
            if col not in df.columns:
                df[col] = pd.NA
        df = df[keep].rename(columns={"percentRate": "rate_pct", "volumeInBillions": "volume_bn"})
        df = df.dropna(subset=["date"]).sort_values("date")
        df = df[df["date"] <= END_DATE].reset_index(drop=True)
        path = out_dir / f"{name}_daily.csv"
        save_csv(df, path)
        manifest.append(manifest_row("ny_fed", name, path, df))
        print(f"[nyfed] {name}: {len(df)} rows {df['date'].min().date()} -> {df['date'].max().date()}")


# ----------------------------------------------------------------------------
# 3. Nasdaq SPY daily OHLCV (10-year window per request; chunk backwards)
# ----------------------------------------------------------------------------
def download_nasdaq_spy(manifest):
    out_dir = RAW / "nasdaq"
    final_path = out_dir / "spy_daily.csv"
    if final_path.exists():
        df = pd.read_csv(final_path, parse_dates=["date"])
        manifest.append(manifest_row("nasdaq", "SPY", final_path, df))
        print(f"[nasdaq] SPY: cached {len(df)} rows")
        return
    frames = []
    # Nasdaq caps each response at ~10 years, so walk backwards in windows.
    end = pd.Timestamp("2026-12-01")
    floor = pd.Timestamp("1993-01-29")  # SPY inception
    while end > floor:
        start = max(end - pd.DateOffset(years=9, months=10), floor)
        url = (
            "https://api.nasdaq.com/api/quote/SPY/historical"
            f"?assetclass=etf&fromdate={start.date()}&todate={end.date()}&limit=99999"
        )
        content = fetch(url)
        payload = json.loads(content)
        data = payload.get("data") or {}
        table = data.get("tradesTable") or {}
        rows = table.get("rows") or []
        if not rows:
            break
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y", errors="coerce")
        frames.append(df)
        oldest = df["date"].min()
        print(f"[nasdaq] window {start.date()}..{end.date()}: {len(df)} rows, oldest {oldest.date()}")
        if oldest <= floor + pd.Timedelta(days=5):
            break
        end = oldest - pd.Timedelta(days=1)
        time.sleep(1.0)

    if not frames:
        raise RuntimeError("Nasdaq returned no SPY rows")
    df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["date"])
    df = df.sort_values("date")
    for c in ["close", "open", "high", "low"]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "").str.replace("$", ""), errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"].astype(str).str.replace(",", ""), errors="coerce")
    df = df[["date", "open", "high", "low", "close", "volume"]]
    df = df[df["date"] <= END_DATE].reset_index(drop=True)
    path = out_dir / "spy_daily.csv"
    save_csv(df, path)
    manifest.append(manifest_row("nasdaq", "SPY", path, df))
    print(f"[nasdaq] SPY final: {len(df)} rows {df['date'].min().date()} -> {df['date'].max().date()}")


# ----------------------------------------------------------------------------
# 4. Shiller monthly S&P 500 data (dividend yield)
# ----------------------------------------------------------------------------
def download_shiller(manifest):
    out_dir = RAW / "shiller"
    path = out_dir / "shiller_monthly.csv"
    if path.exists():
        out = pd.read_csv(path, parse_dates=["date"])
        manifest.append(manifest_row("shiller", "sp500_monthly", path, out))
        print(f"[shiller] cached {len(out)} rows")
        return
    url = "http://www.econ.yale.edu/~shiller/data/ie_data.xls"
    content = fetch(url, timeout=120)
    xls_path = out_dir / "ie_data.xls"
    out_dir.mkdir(parents=True, exist_ok=True)
    xls_path.write_bytes(content)

    df = pd.read_excel(io.BytesIO(content), sheet_name="Data", skiprows=7)
    df = df.rename(columns={df.columns[0]: "date_raw", "P": "price", "D": "dividend"})
    df = df[["date_raw", "price", "dividend"]].copy()
    df["date_raw"] = pd.to_numeric(df["date_raw"], errors="coerce")
    df = df.dropna(subset=["date_raw"])
    # Shiller encodes dates as YYYY.MM (e.g. 2024.01), with 1871.1 meaning October.
    year = df["date_raw"].apply(lambda x: int(x))
    frac = (df["date_raw"] - year).round(2)
    month = (frac * 100).round().astype(int).clip(1, 12)
    df["date"] = pd.to_datetime(dict(year=year, month=month, day=15), errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["dividend"] = pd.to_numeric(df["dividend"], errors="coerce")
    df["div_yield"] = df["dividend"] / df["price"]
    df = df.dropna(subset=["date"]).sort_values("date")
    df = df[df["date"] <= END_DATE]
    out = df[["date", "price", "dividend", "div_yield"]].reset_index(drop=True)
    path = out_dir / "shiller_monthly.csv"
    save_csv(out, path)
    manifest.append(manifest_row("shiller", "sp500_monthly", path, out))
    print(f"[shiller] {len(out)} rows {out['date'].min().date()} -> {out['date'].max().date()}")


# ----------------------------------------------------------------------------
# 5. SPX options derived features (public CSV accompanying Kaggle 2017-2025 set)
# ----------------------------------------------------------------------------
def download_option_features(manifest):
    out_dir = RAW / "option_features"
    path = out_dir / "spx_options_features_public.csv"
    if path.exists():
        df = pd.read_csv(path, parse_dates=["date"])
        manifest.append(manifest_row("github/khamidieh", "spx_options_features", path, df))
        print(f"[features] cached {len(df)} rows")
        return
    url = (
        "https://raw.githubusercontent.com/khamidieh/spx-options-derived-features/"
        "main/data/spx_options_features_data_public.csv"
    )
    content = fetch(url)
    df = pd.read_csv(io.BytesIO(content))
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")
    df = df[df["date"] <= END_DATE].reset_index(drop=True)
    path = out_dir / "spx_options_features_public.csv"
    save_csv(df, path)
    manifest.append(manifest_row("github/khamidieh", "spx_options_features", path, df))
    print(f"[features] {len(df)} rows {df['date'].min().date()} -> {df['date'].max().date()}")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = []
    print("step 1/5: cboe", flush=True)
    download_cboe(manifest)
    print("step 2/5: treasury + policy rates", flush=True)
    download_rates(manifest)
    download_nasdaq_spy(manifest)
    download_shiller(manifest)
    download_option_features(manifest)

    mpath = RAW / "manifest_market_data.json"
    mpath.write_text(json.dumps(manifest, indent=2))
    print(f"\nmanifest written: {mpath}")


if __name__ == "__main__":
    main()
