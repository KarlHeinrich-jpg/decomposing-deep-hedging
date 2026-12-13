#!/usr/bin/env python3
"""
Fine-tune the simulation-trained hedging policies on real SPY episodes
(2010-2019) and save *_ft checkpoints for the out-of-sample backtest.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT  # noqa: E402
from sim import bs_price_delta_gamma_vega, cvar_loss  # noqa: E402
from run_sim_hedging import DiffusionActor, MLPPolicy, H, P  # noqa: E402

torch.set_num_threads(1)
torch.manual_seed(7)
COST = 2e-4
T = 30


def load_spy_chain():
    frames = []
    for year in range(2010, 2020):
        p = ROOT / "data" / "processed" / "spy_option_chain" / f"spy_chain_{year}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p))
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df["exp"] = pd.to_datetime(df["exp"])
    return df.rename(columns={"K": "strike"})


def build_pool(chain, panel, every=5):
    panel = panel.sort_values("date")
    panel["ym"] = panel["date"].dt.to_period("M")
    dates = panel[(panel["date"] >= "2010-01-01") & (panel["date"] <= "2019-12-31")]["date"].tolist()
    starts = dates[::every]
    episodes = []
    for ms in starts:
        d0 = chain[chain["date"] == ms]
        if d0.empty:
            continue
        cand = d0[(d0["cp"] == "c") & (d0["dte"].between(25, 45))]
        if cand.empty:
            continue
        exp = cand.iloc[(cand["dte"] - 30).abs().argmin()]["exp"]
        S0 = float(d0["S"].iloc[0])
        e0 = d0[(d0["exp"] == exp) & (d0["cp"] == "c")]
        K = float(e0.iloc[(e0["strike"] - S0).abs().argmin()]["strike"])
        days = panel[(panel["date"] >= ms) & (panel["date"] <= exp)]["date"].tolist()
        if len(days) < 10:
            continue
        episodes.append({"start": ms, "exp": exp, "K": K, "days": days})
    return episodes


def episode_tensors(ep, chain, panel):
    sub = chain[(chain["exp"] == ep["exp"]) & (chain["cp"] == "c")]
    by_date = {d: g for d, g in sub.groupby("date")}
    S, static, valid = [], [], []
    last = None
    for date in ep["days"]:
        d = by_date.get(date)
        if d is not None and not d.empty:
            d = d.assign(dist=(d["strike"] - ep["K"]).abs())
            d = d[d["dist"] == d["dist"].min()]
            last = d.iloc[0]
        if last is None:
            valid.append(False); S.append(np.nan); static.append(np.zeros(10)); continue
        srow = panel.loc[panel["date"] == date, "spy_close"]
        S_t = float(srow.iloc[0]) if len(srow) and np.isfinite(srow.iloc[0]) else float(last["S"])
        tau = max((ep["exp"] - date).days / 365.0, 1 / 365.0)
        iv = float(last["iv"]) if np.isfinite(last["iv"]) else np.nan
        if not np.isfinite(iv):
            vix = panel.loc[panel["date"] == date, "vix_close"]
            iv = float(vix.iloc[0]) / 100.0 if len(vix) else 0.2
        _, delta, gamma, vega = bs_price_delta_gamma_vega(
            np.array([S_t]), ep["K"], np.array([tau]), P.r, P.q, np.array([iv]))
        rv = panel.loc[panel["date"] == date, "rv_cc_ann_22"]
        rv = float(rv.iloc[0]) if len(rv) and np.isfinite(rv.iloc[0]) else iv ** 2
        static.append(np.array([
            np.log(S_t / ep["K"]), tau, iv, float(delta[0]),
            float(gamma[0]) * S_t, float(vega[0]) / S_t,
            rv, H, P.lam * 252.0, iv ** 2 - rv,
        ]))
        S.append(S_t); valid.append(True)
    # trim to the first T+1 valid days
    idx = [i for i, ok in enumerate(valid) if ok]
    if len(idx) < T + 1:
        return None
    idx = idx[:T + 1]
    S = np.array([S[i] for i in idx])
    static = np.array([static[i] for i in idx])
    return S, static


def rollout_real(policy, S, static, K, scale):
    """S: (B,T+1); static: (B,T,10) excluding prev_h at index 6."""
    B, Tp1 = S.shape
    prev = torch.zeros(B, device=S.device)
    total = torch.zeros(B, device=S.device)
    for t in range(Tp1 - 1):
        st = torch.cat([static[:, t, :6], prev.unsqueeze(1), static[:, t, 6:]], dim=1)
        h = policy(st)
        dpi = h * (S[:, t + 1] - S[:, t]) - COST * torch.abs(h - prev) * S[:, t]
        total = total + dpi
        prev = h
    payoff = torch.clamp(S[:, -1] - K, min=0.0)
    total = total - payoff
    return total / scale


def train(policy, tensors, iters, lr, tag, load_path=None):
    S, static, K, scale = tensors
    S = torch.tensor(S, dtype=torch.float32)
    static = torch.tensor(static, dtype=torch.float32)
    K = torch.tensor(K, dtype=torch.float32)
    scale = torch.tensor(scale, dtype=torch.float32)
    if load_path is not None and Path(load_path).exists():
        policy.load_state_dict(torch.load(load_path, map_location="cpu"))
        print(f"loaded {load_path}", flush=True)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    n = len(S)
    for it in range(iters):
        idx = np.random.choice(n, min(128, n), replace=False)
        total = rollout_real(policy, S[idx], static[idx], K[idx], scale[idx])
        loss = cvar_loss(total, 0.05)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if (it + 1) % 100 == 0:
            print(f"{tag} {it+1}/{iters} cvar={loss.item():.4f}", flush=True)


def main():
    panel = pd.read_parquet(ROOT / "data" / "processed" / "daily_panel.parquet")
    chain = load_spy_chain()
    eps = build_pool(chain, panel)
    print(f"{len(eps)} training episodes", flush=True)
    Ss, sts, Ks, scs = [], [], [], []
    for ep in eps:
        out = episode_tensors(ep, chain, panel)
        if out is None:
            continue
        Ss.append(out[0]); sts.append(out[1]); Ks.append(ep["K"]); scs.append(out[0][0] / 100.0)
    if not Ss:
        raise SystemExit("no episodes")
    Ss = np.stack(Ss); sts = np.stack(sts)
    Ks = np.array(Ks); scs = np.array(scs)
    print("pool", Ss.shape, flush=True)

    mlp = MLPPolicy(11)
    train(mlp, (Ss, sts, Ks, scs), 600, 5e-4, "mlp-ft", "mlp_policy.pt")
    torch.save(mlp.state_dict(), Path(__file__).parent / "mlp_policy_ft.pt")

    diff = DiffusionActor(11, K_steps=10)
    train(diff, (Ss, sts, Ks, scs), 500, 3e-4, "diff-ft", "diffusion_policy.pt")
    torch.save(diff.state_dict(), Path(__file__).parent / "diffusion_policy_ft.pt")


if __name__ == "__main__":
    main()
