"""Shared utilities for the empirical experiments."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "daily_panel.parquet"
FIG = ROOT / "paper" / "figures"
TAB = ROOT / "paper" / "tables"
EPS = 1e-10


def load_panel() -> pd.DataFrame:
    p = pd.read_parquet(PANEL)
    p = p.sort_values("date").reset_index(drop=True)
    return p


def build_dataset(extended: bool = False) -> pd.DataFrame:
    """Feature matrix for next-day log realised variance.

    Core features are available from 2010 onward. Extended features add the
    option-surface block, which exists 2010-2023 (SPY chains) and 2024-06+
    (SPX chains) but is missing for most of 2024-2026.
    """
    p = load_panel()
    d = pd.DataFrame({"date": p["date"]})
    rv_ann = 252.0 * p["rv2"]

    # HAR components (log annualised variance)
    d["log_rv_d"] = np.log(rv_ann + EPS)
    d["log_rv_w"] = np.log(252.0 * p["rv2"].rolling(5, min_periods=3).mean() + EPS)
    d["log_rv_m"] = np.log(252.0 * p["rv2"].rolling(22, min_periods=11).mean() + EPS)

    # implied-vol block
    d["log_vix"] = np.log(p["vix_close"])
    d["log_vix3m"] = np.log(p["vix3m_close"])
    d["vix_slope_9d"] = p["vix9d_close"] / p["vix_close"] - 1.0
    d["vix_slope_3m"] = p["vix3m_close"] / p["vix_close"] - 1.0
    d["vix_slope_6m"] = p["vix6m_close"] / p["vix_close"] - 1.0
    d["vix_curvature"] = p["vix_curvature"]
    d["vix_ret_5"] = p["vix_ret_5"]
    d["log_vvix"] = np.log(p["vvix_close"])
    d["log_skew"] = np.log(p["skew_close"])

    # return / state block
    d["ret_spx"] = p["ret_spx"]
    d["ret_5"] = p["spx_close"].pct_change(5, fill_method=None)
    d["ret_22"] = p["spx_close"].pct_change(22, fill_method=None)
    d["drawdown"] = p["spx_drawdown"]
    d["ret_skew_22"] = p["ret_skew_22"]
    d["ret_kurt_22"] = p["ret_kurt_22"]

    # rates / dividend
    d["ust_3m"] = p["ust_3m"]
    d["ust_10y"] = p["ust_10y"]
    d["term_spread"] = p["ust_10y"] - p["ust_3m"]
    d["div_yield"] = p["spx_div_yield"]

    if extended:
        d["opt_atm_iv_30"] = p.get("opt_atm_iv_30")
        d["opt_atm_iv_90"] = p.get("opt_atm_iv_90")
        d["opt_skew_30"] = p.get("opt_skew_30")
        d["opt_butterfly_30"] = p.get("opt_butterfly_30")
        d["opt_iv_term_slope_30_90"] = p.get("opt_iv_term_slope_30_90")
        d["opt_atm_put_call_gap"] = p.get("opt_atm_put_call_gap")

    d["rv_ann"] = rv_ann
    d["rv_next"] = rv_ann.shift(-1)
    d["log_rv_next"] = np.log(d["rv_next"] + EPS)
    d["ret_next"] = p["ret_spx"].shift(-1)
    d["vix_iv"] = (p["vix_close"] / 100.0) ** 2
    d["vix_iv_next"] = d["vix_iv"].shift(-1)
    return d


def qlike(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    y_true = np.clip(np.asarray(y_true, dtype=float), 1e-12, None)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 1e-12, None)
    ratio = y_true / y_pred
    return ratio - np.log(ratio) - 1.0


def dm_test(loss_a: np.ndarray, loss_b: np.ndarray, h: int = 5) -> dict:
    """Diebold-Mariano test with Newey-West variance (loss_a vs loss_b)."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    d = d[np.isfinite(d)]
    n = len(d)
    mean = d.mean()
    # Newey-West long-run variance
    gamma0 = np.mean((d - mean) ** 2)
    lr = gamma0
    for lag in range(1, h + 1):
        w = 1.0 - lag / (h + 1.0)
        gamma = np.mean((d[lag:] - mean) * (d[:-lag] - mean))
        lr += 2.0 * w * gamma
    stat = mean / np.sqrt(lr / n)
    # Harvey-Leybourne-Newbold small-sample correction
    corr = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat_hlm = stat * corr
    from scipy.stats import norm
    pval = 2 * (1 - norm.cdf(abs(stat_hlm)))
    return {"dm": float(stat_hlm), "p": float(pval), "mean_diff": float(mean)}


def kupiec_pof(hits: np.ndarray, alpha: float) -> dict:
    hits = np.asarray(hits, dtype=float)
    n = len(hits)
    x = hits.sum()
    p_hat = x / n if n else np.nan
    if x == 0 or x == n:
        return {"lr": np.nan, "p": np.nan, "rate": p_hat}
    from scipy.stats import chi2
    ll0 = x * np.log(alpha) + (n - x) * np.log(1 - alpha)
    ll1 = x * np.log(p_hat) + (n - x) * np.log(1 - p_hat)
    lr = -2 * (ll0 - ll1)
    return {"lr": float(lr), "p": float(1 - chi2.cdf(lr, 1)), "rate": float(p_hat)}


def christoffersen_ind(hits: np.ndarray) -> dict:
    hits = np.asarray(hits, dtype=int)
    if len(hits) < 10:
        return {"lr": np.nan, "p": np.nan}
    from scipy.stats import chi2
    n00 = n01 = n10 = n11 = 0
    for a, b in zip(hits[:-1], hits[1:]):
        if a == 0 and b == 0:
            n00 += 1
        elif a == 0 and b == 1:
            n01 += 1
        elif a == 1 and b == 0:
            n10 += 1
        else:
            n11 += 1
    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    if p in (0, 1) or p01 in (0, 1) or p11 in (0, 1):
        return {"lr": np.nan, "p": np.nan}
    ll_ind = (n00 + n10) * np.log(1 - p) + (n01 + n11) * np.log(p)
    ll_mark = n00 * np.log(1 - p01) + n01 * np.log(p01) + n10 * np.log(1 - p11) + n11 * np.log(p11)
    lr = -2 * (ll_ind - ll_mark)
    return {"lr": float(lr), "p": float(1 - chi2.cdf(lr, 1))}
