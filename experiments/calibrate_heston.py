#!/usr/bin/env python3
"""
Calibrate a Heston model to quarterly SPY implied-volatility surfaces (2010-2019)
and estimate the roughness (Hurst) and jump intensity of realised variance.

Outputs:
  experiments/heston_calibration.csv
  experiments/hurst.csv
  paper/tables/tab_calibration.csv
  paper/figures/fig_calibration.pdf
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIG, ROOT, TAB  # noqa: E402

SPY_DIR = ROOT / "data" / "processed" / "spy_option_chain"
PANEL = ROOT / "data" / "processed" / "daily_panel.parquet"


# ---------------------------------------------------------------------------
# Heston pricing via Carr-Madan
# ---------------------------------------------------------------------------
def heston_cf(u, S, T, r, q, v0, kappa, theta, xi, rho):
    u = np.asarray(u, dtype=complex)
    d = np.sqrt((rho * xi * 1j * u - kappa) ** 2 + xi ** 2 * (1j * u + u ** 2))
    g = (kappa - rho * xi * 1j * u + d) / (kappa - rho * xi * 1j * u - d)
    C = (kappa * theta / xi ** 2) * (
        (kappa - rho * xi * 1j * u + d) * T
        - 2 * np.log((1 - g * np.exp(d * T)) / (1 - g))
    )
    D = ((kappa - rho * xi * 1j * u + d) / xi ** 2) * (
        (1 - np.exp(d * T)) / (1 - g * np.exp(d * T))
    )
    return np.exp(1j * u * (np.log(S) + (r - q) * T) + C + D * v0)


def heston_call(S, K, T, r, q, p, n_u=4096, alpha=1.5):
    v0, kappa, theta, xi, rho = p
    u = np.linspace(1e-8, 200.0, n_u)
    phi = heston_cf(u - (alpha + 1) * 1j, S, T, r, q, v0, kappa, theta, xi, rho)
    integ = np.exp(-1j * u * np.log(K)) * phi / (
        alpha ** 2 + alpha - u ** 2 + 1j * u * (2 * alpha + 1)
    )
    w = np.ones(n_u); w[0] = w[-1] = 0.5
    return np.exp(-alpha * np.log(K) - r * T) / np.pi * np.sum(integ.real * w) * (u[1] - u[0])


def bs_call(S, K, T, r, q, sig):
    d1 = (np.log(S / K) + (r - q + 0.5 * sig ** 2) * T) / (sig * np.sqrt(T))
    return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d1 - sig * np.sqrt(T))


def implied_vol(price, S, K, T, r, q):
    intrinsic = max(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0)
    if price <= intrinsic + 1e-8:
        return np.nan
    lo, hi = 1e-3, 3.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if bs_call(S, K, T, r, q, mid) > price:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def model_ivs(p, S, Ks, Ts, r, q):
    out = []
    for K, T in zip(Ks, Ts):
        c = heston_call(S, K, T, r, q, p)
        out.append(implied_vol(c, S, K, T, r, q))
    return np.array(out)


# ---------------------------------------------------------------------------
# Surface construction
# ---------------------------------------------------------------------------
def build_surface(df, date):
    d = df[df["date"] == date]
    if d.empty:
        return None
    S = float(d["S"].iloc[0])
    target_dte = [30, 60, 90, 180]
    target_mny = [0.90, 0.95, 1.00, 1.05, 1.10]
    rows = []
    for dte_t in target_dte:
        cand = d[(d["dte"] - dte_t).abs() <= max(10, 0.3 * dte_t)]
        if cand.empty:
            continue
        exp = cand.iloc[(cand["dte"] - dte_t).abs().argmin()]["exp"]
        e = d[d["exp"] == exp].dropna(subset=["iv"])
        e = e[e["iv"].between(0.01, 3.0)]
        if e.empty:
            continue
        puts = e[(e["cp"] == "p") & (e["K"] <= S)]
        calls = e[(e["cp"] == "c") & (e["K"] >= S)]
        curve = pd.concat([puts[["K", "iv"]], calls[["K", "iv"]]])
        if len(curve) < 4:
            continue
        curve = curve.groupby("K", as_index=False)["iv"].mean().sort_values("K")
        ks, ivs = curve["K"].to_numpy(), curve["iv"].to_numpy()
        if ks.min() > 0.89 * S or ks.max() < 1.11 * S:
            continue
        for m in target_mny:
            rows.append({
                "date": date, "dte": float(e["dte"].iloc[0]),
                "K": m * S, "moneyness": m, "iv": float(np.interp(m * S, ks, ivs)),
            })
    if len(rows) < 12:
        return None
    return pd.DataFrame(rows), S


def fit_date(surface, S, r, q):
    Ks = surface["K"].to_numpy()
    Ts = surface["dte"].to_numpy() / 365.0
    iv_mkt = surface["iv"].to_numpy()
    weights = np.where(np.abs(surface["moneyness"] - 1.0) < 0.02, 3.0, 1.0)

    def resid(p):
        iv_mod = model_ivs(p, S, Ks, Ts, r, q)
        e = (iv_mod - iv_mkt) * 100.0
        e = np.where(np.isfinite(e), e, 50.0)
        return e * np.sqrt(weights)

    best = None
    v0_0 = max(iv_mkt[np.abs(surface["moneyness"] - 1).argmin()] ** 2, 0.01)
    starts = [
        [v0_0, 2.0, max(v0_0, 0.03), 0.5, -0.7],
        [v0_0, 1.0, 0.05, 1.0, -0.5],
        [v0_0, 4.0, 0.03, 0.3, -0.8],
    ]
    bounds = ([0.005, 0.1, 0.005, 0.05, -0.95], [1.0, 10.0, 1.0, 3.0, 0.5])
    for x0 in starts:
        try:
            res = least_squares(resid, x0, bounds=bounds, method="trf",
                                max_nfev=120, xtol=1e-8, ftol=1e-8)
            if best is None or res.cost < best.cost:
                best = res
        except Exception:
            continue
    if best is None:
        return None
    rmse = float(np.sqrt(np.mean((resid(best.x)) ** 2)))
    return dict(zip(["v0", "kappa", "theta", "xi", "rho"], best.x)), rmse


# ---------------------------------------------------------------------------
def estimate_hurst():
    rv = pd.read_csv(ROOT / "data" / "processed" / "rv_intraday_spy.csv", parse_dates=["date"])
    x = np.log(rv["rv5"].clip(lower=1e-10).to_numpy())
    lags = np.arange(1, 31)
    vars_ = []
    for lag in lags:
        d = x[lag:] - x[:-lag]
        vars_.append(np.nanvar(d))
    vars_ = np.array(vars_)
    beta = np.polyfit(np.log(lags), np.log(vars_), 1)[0]
    H = beta / 2.0
    out = pd.DataFrame({"lag": lags, "variance": vars_})
    out.to_csv(ROOT / "experiments" / "hurst_scaling.csv", index=False)
    return H, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-dates", type=int, default=0)
    args = ap.parse_args()

    panel = pd.read_parquet(PANEL).set_index("date")
    frames = []
    for year in range(2010, 2020):
        p = SPY_DIR / f"spy_chain_{year}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p))
    chains = pd.concat(frames, ignore_index=True)
    chains["date"] = pd.to_datetime(chains["date"])

    dates = chains["date"].drop_duplicates().sort_values()
    quarter_dates = []
    seen = set()
    for d in dates:
        key = (d.year, (d.month - 1) // 3)
        if key not in seen:
            seen.add(key)
            quarter_dates.append(d)
    if args.max_dates:
        quarter_dates = quarter_dates[:args.max_dates]
    print(f"calibrating {len(quarter_dates)} quarterly dates", flush=True)

    rows = []
    for i, date in enumerate(quarter_dates, 1):
        built = build_surface(chains, date)
        if built is None:
            continue
        surf, S = built
        r = float(panel.loc[date, "ust_3m"]) / 100.0 if date in panel.index else 0.02
        q = float(panel.loc[date, "spx_div_yield"]) if date in panel.index else 0.015
        fit = fit_date(surf, S, r, q)
        if fit is None:
            continue
        params, rmse = fit
        rows.append({"date": date, "S": S, "rmse_iv": rmse, "n_points": len(surf), **params})
        if i % 5 == 0:
            print(f"[{i}/{len(quarter_dates)}] {date.date()} rmse={rmse:.2f} v0={params['v0']:.3f} rho={params['rho']:.2f}", flush=True)

    cal = pd.DataFrame(rows)
    cal.to_csv(ROOT / "experiments" / "heston_calibration.csv", index=False)
    print(cal[["v0", "kappa", "theta", "xi", "rho", "rmse_iv"]].describe().round(4).to_string())

    H, hdf = estimate_hurst()
    print(f"Hurst exponent H = {H:.4f}")

    # summary table
    summary = cal[["v0", "kappa", "theta", "xi", "rho", "rmse_iv"]].agg(["mean", "std", "median"]).T
    summary["H"] = H
    summary.to_csv(TAB / "tab_calibration.csv")
    print(summary.round(4).to_string())

    # figure: sample fit + distributions
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9})
    sample_date = cal["date"].iloc[len(cal) // 2]
    built = build_surface(chains, sample_date)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    if built is not None:
        surf, S = built
        row = cal[cal["date"] == sample_date].iloc[0]
        p = [row["v0"], row["kappa"], row["theta"], row["xi"], row["rho"]]
        r = float(panel.loc[sample_date, "ust_3m"]) / 100.0
        q = float(panel.loc[sample_date, "spx_div_yield"])
        for dte in sorted(surf["dte"].unique()):
            s = surf[surf["dte"] == dte]
            ax[0].plot(s["moneyness"], s["iv"] * 100, "o", ms=3, label=f"Market {int(dte)}d")
            iv_mod = model_ivs(p, S, s["K"].to_numpy(), s["dte"].to_numpy() / 365.0, r, q)
            ax[0].plot(s["moneyness"], iv_mod * 100, "-", lw=0.8)
        ax[0].set_xlabel("Moneyness K/S")
        ax[0].set_ylabel("Implied volatility (%)")
        ax[0].set_title(f"Surface fit, {pd.Timestamp(sample_date).date()}")
        ax[0].legend(fontsize=6, frameon=False)
        ax[0].grid(alpha=0.25)
    ax[1].hist(cal["rho"], bins=15, color="0.4", alpha=0.8)
    ax[1].set_xlabel("Calibrated correlation rho")
    ax[1].set_ylabel("Frequency")
    ax[1].set_title("Heston correlation")
    ax[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_calibration.pdf")
    fig.savefig(FIG / "fig_calibration.png", dpi=200)
    plt.close(fig)
    print("saved calibration outputs")


if __name__ == "__main__":
    main()
