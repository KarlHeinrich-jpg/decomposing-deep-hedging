#!/usr/bin/env python3
"""
Process the 2026-11-24 SPX option-chain snapshot (Yahoo Finance, Kaggle)
into the same tidy schema as the other option panels.

Input : data/raw/kaggle_spx_2026/SPX_{Call,Put}_{Short,Medium,Long}_24112026_YF.xlsx
Output: data/processed/spx_option_chain/spx_chain_2026.parquet
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "kaggle_spx_2026"
OUT = ROOT / "data" / "processed" / "spx_option_chain"


def implied_vol(price, f, k, t, r, cp):
    """Black-76 IV by bisection."""
    disc = np.exp(-r * t)
    intrinsic = disc * (max(f - k, 0.0) if cp == "c" else max(k - f, 0.0))
    if price <= intrinsic + 1e-8 or t <= 0:
        return np.nan
    lo, hi = 1e-4, 5.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        sqt = mid * np.sqrt(t)
        d1 = (np.log(f / k) + 0.5 * mid ** 2 * t) / sqt
        d2 = d1 - sqt
        if cp == "c":
            val = disc * (f * norm.cdf(d1) - k * norm.cdf(d2))
        else:
            val = disc * (k * norm.cdf(-d2) - f * norm.cdf(-d1))
        if val > price:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def main():
    frames = []
    for f in sorted(RAW.glob("SPX_*_24112026_YF.xlsx")):
        if "Summary" in f.name:
            continue
        frames.append(pd.read_excel(f))
    df = pd.concat(frames, ignore_index=True)

    out = pd.DataFrame({
        "date": pd.Timestamp("2026-11-24"),
        "exp": pd.to_datetime(df["ExpirationDate"]),
        "dte": pd.to_numeric(df["DaysToExpiry"], errors="coerce"),
        "cp": df["OptionType"].astype(str).str.lower().str[0],
        "K": pd.to_numeric(df["strike"], errors="coerce"),
        "bid": pd.to_numeric(df["Bid"], errors="coerce"),
        "ask": pd.to_numeric(df["Ask"], errors="coerce"),
        "last": pd.to_numeric(df["MarketPrice"], errors="coerce"),
        "volume": pd.to_numeric(df["Volume"], errors="coerce"),
        "open_int": pd.to_numeric(df["OpenInterest"], errors="coerce"),
        "S": pd.to_numeric(df["Spot"], errors="coerce"),
    })
    out["mid"] = (out["bid"] + out["ask"]) / 2.0
    out = out[(out["bid"] > 0) & (out["ask"] >= out["bid"]) & (out["K"] > 0)].copy()
    out["t"] = out["dte"].clip(lower=0.5) / 365.0
    out["spread"] = out["ask"] - out["bid"]
    out["spread_rel"] = out["spread"] / out["mid"]

    # forward per expiry from ATM put-call parity (r ~ 1-month T-bill, 4.1%)
    r = 0.041
    forwards = {}
    for exp, g in out.groupby("exp"):
        s = g["S"].iloc[0]
        near = g.iloc[(g["K"] - s).abs().argsort()[:8]]
        ks = near["K"].unique()
        fwd_est = []
        for k in ks:
            c = near[(near["K"] == k) & (near["cp"] == "c")]["mid"]
            p = near[(near["K"] == k) & (near["cp"] == "p")]["mid"]
            if len(c) and len(p):
                t = near["t"].iloc[0]
                fwd_est.append(k + (c.iloc[0] - p.iloc[0]) * np.exp(r * t))
        if fwd_est:
            forwards[exp] = float(np.median(fwd_est))
    out["f"] = out["exp"].map(forwards)
    out = out.dropna(subset=["f"])
    out["r"] = r
    out["iv"] = [
        implied_vol(p, f, k, t, r, cp)
        for p, f, k, t, cp in zip(out["mid"], out["f"], out["K"], out["t"], out["cp"])
    ]
    out["iv_use"] = out["iv"].where(out["iv"].between(0.005, 5.0))
    out = out.dropna(subset=["iv_use"]).copy()

    sqt = out["iv_use"] * np.sqrt(out["t"])
    d1 = (np.log(out["f"] / out["K"]) + 0.5 * out["iv_use"] ** 2 * out["t"]) / sqt
    disc = np.exp(-r * out["t"])
    out["delta"] = np.where(out["cp"] == "c", disc * norm.cdf(d1), -disc * norm.cdf(-d1))
    out["gamma"] = disc * norm.pdf(d1) / (out["f"] * sqt)
    out["vega"] = disc * out["f"] * norm.pdf(d1) * np.sqrt(out["t"])
    out["log_moneyness"] = np.log(out["K"] / out["f"])

    cols = ["date", "exp", "dte", "t", "cp", "K", "bid", "ask", "mid", "last", "volume",
            "open_int", "iv_use", "S", "f", "r", "delta", "gamma", "vega", "spread",
            "spread_rel", "log_moneyness"]
    out = out[cols].rename(columns={"iv_use": "iv"}).sort_values(["exp", "K", "cp"])
    out.to_parquet(OUT / "spx_chain_2026.parquet", index=False, compression="zstd")
    print(f"wrote {len(out):,} contracts, {out['exp'].nunique()} expiries, "
          f"S={out['S'].iloc[0]:.2f}")
    print(out.groupby("exp").agg(n=("K", "size"), dte=("dte", "first")).head(20).to_string())


if __name__ == "__main__":
    main()
