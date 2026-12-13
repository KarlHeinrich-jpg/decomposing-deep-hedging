#!/usr/bin/env python3
"""
Out-of-sample test on the DoltHub SPY chains, 2024-2026 (new data source).

Daily overlapping episodes (20 trading days), short ATM call, hedged with the
underlying. Compares delta, delta-gamma, and the simulation-trained MLP and
diffusion policies (zero-shot).
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, TAB  # noqa: E402
from sim import bs_price_delta_gamma_vega  # noqa: E402
from real_daily import build_features  # noqa: E402
from run_sim_hedging import DiffusionActor, MLPPolicy, H  # noqa: E402

torch.set_num_threads(1)
COST = 2e-4
T = 20
R, Q = 0.02, 0.015


def load_chain():
    p = ROOT / "data" / "raw" / "dolthub_spy" / "spy_dolthub_2024_2026.parquet"
    df = pd.read_parquet(p)
    df["date"] = pd.to_datetime(df["date"]); df["expiration"] = pd.to_datetime(df["expiration"])
    df["strike"] = pd.to_numeric(df["strike"], errors="coerce")
    df["vol"] = pd.to_numeric(df["vol"], errors="coerce")
    df["bid"] = pd.to_numeric(df["bid"], errors="coerce")
    df["ask"] = pd.to_numeric(df["ask"], errors="coerce")
    return df.rename(columns={"expiration": "exp"})


def main():
    panel = build_features(pd.read_parquet(ROOT / "data" / "processed" / "daily_panel.parquet"))
    panel = panel[(panel["date"] >= "2024-01-01") & (panel["date"] <= "2026-12-01")].sort_values("date")
    chain = load_chain()
    by_date = {d: g for d, g in chain.groupby("date")}
    by_exp = {e: {d: g for d, g in sub.groupby("date")} for e, sub in chain.groupby("exp")}
    dates = panel["date"].tolist()
    episodes = []
    for d in dates:
        d0 = by_date.get(d)
        if d0 is None or d0.empty:
            continue
        cand = d0[(d0["call_put"].str.lower() == "call") & ((d0["exp"] - d).dt.days.between(25, 45))]
        if cand.empty:
            continue
        exp = cand.iloc[((cand["exp"] - d).dt.days - 30).abs().argmin()]["exp"]
        s = panel.loc[panel["date"] == d, "spy_close"]
        if not len(s):
            continue
        S0 = float(s.iloc[0])
        e = d0[(d0["exp"] == exp) & (d0["call_put"].str.lower() == "call")]
        K = float(e.iloc[(e["strike"] - S0).abs().argmin()]["strike"])
        days = [x for x in dates if d <= x <= exp]
        if len(days) < T + 1:
            continue
        episodes.append({"start": d, "exp": exp, "K": K, "days": days[: T + 1]})
    print(f"{len(episodes)} episodes", flush=True)

    mlp = MLPPolicy(11); mlp.load_state_dict(torch.load(Path(__file__).parent / "mlp_policy.pt", map_location="cpu")); mlp.eval()
    diff = DiffusionActor(11, K_steps=10); diff.load_state_dict(torch.load(Path(__file__).parent / "diffusion_policy.pt", map_location="cpu")); diff.eval()

    rows, allp = [], {}
    for name in ["delta", "delta_gamma", "mlp", "diffusion"]:
        allp[name] = []
    for ep in episodes:
        sub = by_exp.get(ep["exp"], {})
        last = None
        states, Ss = [], []
        for date in ep["days"]:
            d = sub.get(date)
            if d is not None and not d.empty:
                d = d.assign(dist=(d["strike"] - ep["K"]).abs())
                last = d[d["dist"] == d["dist"].min()].iloc[0]
            s = panel.loc[panel["date"] == date, "spy_close"]
            if not len(s):
                break
            S = float(s.iloc[0])
            if last is None:
                break
            tau = max((ep["exp"] - date).days / 365.0, 1 / 365.0)
            iv = float(last["vol"]) if np.isfinite(last["vol"]) else np.nan
            if not np.isfinite(iv) or not (0.01 < iv < 3):
                v = panel.loc[panel["date"] == date, "vix_close"]
                iv = float(v.iloc[0]) / 100.0 if len(v) else 0.2
            _, delta, gamma, vega = bs_price_delta_gamma_vega(
                np.array([S]), ep["K"], np.array([tau]), R, Q, np.array([iv]))
            rv = panel.loc[panel["date"] == date, "rv_hat"]; rv = float(rv.iloc[0])
            lam = panel.loc[panel["date"] == date, "lam_ann"]; lam = float(lam.iloc[0])
            states.append(np.array([np.log(S / ep["K"]), tau, iv, float(delta[0]),
                                    float(gamma[0]) * S, float(vega[0]) / S, rv, H, lam, iv ** 2 - rv]))
            Ss.append(S)
        if len(Ss) < T + 1:
            continue
        for name in ["delta", "delta_gamma", "mlp", "diffusion"]:
            prev = 0.0; total = 0.0
            for t in range(T):
                st = np.concatenate([states[t][:6], [prev], states[t][6:]])
                if name == "delta":
                    h = float(st[3])
                elif name == "delta_gamma":
                    h = float(st[3] + st[4] * (np.exp(st[0]) - 1))
                else:
                    model = mlp if name == "mlp" else diff
                    with torch.no_grad():
                        h = float(model(torch.tensor(st[None, :], dtype=torch.float32)).item())
                h = float(np.clip(h, 0.0, 1.5))
                total += h * (Ss[t + 1] - Ss[t]) - COST * abs(h - prev) * Ss[t]
                prev = h
            allp[name].append((total - max(Ss[-1] - ep["K"], 0.0)) / (Ss[0] / 100.0))

    for name, pnl in allp.items():
        pnl = np.array(pnl)
        loss = -pnl
        q95, q99 = np.quantile(loss, 0.95), np.quantile(loss, 0.99)
        rows.append({"policy": name, "n": len(pnl), "mean": pnl.mean(), "std": pnl.std(),
                     "cvar95": loss[loss >= q95].mean(), "cvar99": loss[loss >= q99].mean()})
    res = pd.DataFrame(rows)
    print(res.to_string(index=False), flush=True)
    res.to_csv(TAB / "tab_real_dolthub.csv", index=False)

    starts = pd.to_datetime([e["start"] for e in episodes])[: len(allp["delta"])]
    months = starts.to_period("M")
    rng = np.random.default_rng(3)
    base = -np.array(allp["delta"])
    boot = []
    for name in ["mlp", "diffusion", "delta_gamma"]:
        x = -np.array(allp[name]); diffs = []
        for _ in range(2000):
            chosen = rng.choice(months.unique(), len(months.unique()), replace=True)
            idx = np.concatenate([np.where(months == m)[0] for m in chosen])
            def cv(a):
                k = max(1, int(0.05 * len(a)))
                return np.sort(a)[-k:].mean()
            diffs.append(cv(x[idx]) - cv(base[idx]))
        diffs = np.array(diffs)
        boot.append({"policy": name, "diff": x.mean() - base.mean(),
                     "ci_low": np.quantile(diffs, 0.025), "ci_high": np.quantile(diffs, 0.975),
                     "p": 2 * min((diffs >= 0).mean(), (diffs <= 0).mean())})
    print(pd.DataFrame(boot).to_string(index=False))
    pd.DataFrame(boot).to_csv(TAB / "tab_real_dolthub_bootstrap.csv", index=False)


if __name__ == "__main__":
    main()
