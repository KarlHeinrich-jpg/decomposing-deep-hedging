#!/usr/bin/env python3
"""
Extract daily option-surface features from the tidy option-chain panels.

Inputs:
  data/processed/spy_option_chain/spy_chain_<year>.parquet   (2010-2023, SPY)
  data/processed/spx_option_chain/spx_chain_<year>.parquet   (2024-2025, SPX)

Output:
  data/processed/option_features_daily.parquet
    date, source, n_contracts, n_expiries,
    atm_iv_7/30/60/90/180/365, iv_term_slope_30_90,
    skew_30 (IV95 - IV105), butterfly_30, atm_put_call_gap,
    total_volume, put_volume_share

Method:
  - build an OTM implied-vol curve per expiry (puts below spot, calls above),
    average duplicate strikes, and linearly interpolate in strike;
  - ATM IV at each expiry is IV(K=S), skew uses IV(0.95S) - IV(1.05S);
  - term structure interpolates total variance w = IV^2 * T linearly in T.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
TARGETS = [7, 30, 60, 90, 180, 365]


def day_features(g: pd.DataFrame):
    """g: one date, one source; columns K, cp, iv, S, dte, exp, volume."""
    S = float(g["S"].iloc[0])
    if not np.isfinite(S) or S <= 0:
        return None
    rows = []
    for exp, e in g.groupby("exp"):
        e = e.dropna(subset=["iv"])
        if e.empty:
            continue
        dte = float(e["dte"].iloc[0])
        if dte <= 0:
            continue
        puts = e[(e["cp"] == "p") & (e["K"] <= S)]
        calls = e[(e["cp"] == "c") & (e["K"] >= S)]
        curve = pd.concat([puts[["K", "iv"]], calls[["K", "iv"]]])
        if len(curve) < 3:
            continue
        curve = curve.groupby("K", as_index=False)["iv"].mean().sort_values("K")
        ks, ivs = curve["K"].to_numpy(), curve["iv"].to_numpy()
        if ks.min() > 0.98 * S or ks.max() < 1.02 * S:
            continue
        rows.append({
            "exp": exp,
            "T": dte / 365.0,
            "iv_atm": np.interp(S, ks, ivs),
            "iv95": np.interp(0.95 * S, ks, ivs) if ks.min() <= 0.95 * S else np.nan,
            "iv105": np.interp(1.05 * S, ks, ivs) if ks.max() >= 1.05 * S else np.nan,
            "iv_put_atm": np.interp(S, ks[ks <= S], ivs[ks <= S]) if (ks <= S).sum() >= 2 else np.nan,
            "iv_call_atm": np.interp(S, ks[ks >= S], ivs[ks >= S]) if (ks >= S).sum() >= 2 else np.nan,
        })
    if not rows:
        return None
    ts = pd.DataFrame(rows).sort_values("T")
    out = {
        "n_contracts": len(g),
        "n_expiries": g["exp"].nunique(),
        "total_volume": float(np.nansum(g["volume"].to_numpy())) if "volume" in g else np.nan,
    }
    # term structure via total variance interpolation
    tt, ww = ts["T"].to_numpy(), (ts["iv_atm"] ** 2 * ts["T"]).to_numpy()
    for target in TARGETS:
        Tt = target / 365.0
        if Tt < tt.min() - 5 / 365.0 or Tt > tt.max() + 10 / 365.0:
            out[f"atm_iv_{target}"] = np.nan
        else:
            w = np.interp(Tt, tt, ww)
            out[f"atm_iv_{target}"] = np.sqrt(max(w, 0.0) / Tt)
    out["iv_term_slope_30_90"] = out.get("atm_iv_90", np.nan) - out.get("atm_iv_30", np.nan)

    # 30-day skew / butterfly / put-call gap from the expiry nearest 30d
    nearest = ts.loc[(ts["T"] - 30 / 365.0).abs().idxmin()]
    out["skew_30"] = nearest["iv95"] - nearest["iv105"]
    out["butterfly_30"] = 0.5 * (nearest["iv95"] + nearest["iv105"]) - nearest["iv_atm"]
    out["atm_put_call_gap"] = nearest["iv_put_atm"] - nearest["iv_call_atm"]
    return out


def process_year(path: Path, source: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "iv" not in df.columns and "iv_use" in df.columns:
        df = df.rename(columns={"iv_use": "iv"})
    keep = ["date", "exp", "dte", "cp", "K", "iv", "S", "volume"]
    df = df[[c for c in keep if c in df.columns]]
    out = []
    for date, g in df.groupby("date", sort=True):
        feat = day_features(g)
        if feat is not None:
            feat["date"] = date
            feat["source"] = source
            out.append(feat)
    return pd.DataFrame(out)


def main():
    frames = []
    for path in sorted((PROC / "spy_option_chain").glob("spy_chain_*.parquet")):
        f = process_year(path, "SPY")
        frames.append(f)
        print(f"SPY {path.stem[-4:]}: {len(f)} dates", flush=True)
    for path in sorted((PROC / "spx_option_chain").glob("spx_chain_*.parquet")):
        f = process_year(path, "SPX")
        frames.append(f)
        print(f"SPX {path.stem[-4:]}: {len(f)} dates", flush=True)

    feats = pd.concat(frames, ignore_index=True).sort_values(["date", "source"])
    # when SPY and SPX overlap, prefer SPX rows
    feats = feats.drop_duplicates(subset=["date"], keep="last")
    out = PROC / "option_features_daily.parquet"
    feats.to_parquet(out, index=False, compression="zstd")
    print(f"wrote {out}: {feats.shape}, {feats['date'].min().date()} -> {feats['date'].max().date()}")


if __name__ == "__main__":
    main()
