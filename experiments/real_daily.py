#!/usr/bin/env python3
"""
Real-data hedging with daily overlapping episodes (SPY, 2010-2023).

Why: the monthly design has only 48 test episodes, so the CVaR differences
are not statistically significant. Daily starts give ~1,000 test episodes
and ~2,500 training episodes; a month-level block bootstrap accounts for
the overlap.

Training: 2010-2017, validation 2018-2019, test 2020-2023.
Policies: delta, delta-gamma, MLP-CVaR, diffusion-CVaR (fine-tuned from the
simulation checkpoints with early stopping on the validation years).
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
from common import ROOT, TAB  # noqa: E402
from sim import bs_price_delta_gamma_vega, cvar_loss  # noqa: E402
from run_sim_hedging import DiffusionActor, MLPPolicy, H, P  # noqa: E402

torch.set_num_threads(1)
COST = 2e-4
T = 20


def load_spy():
    frames = []
    for year in range(2010, 2024):
        p = ROOT / "data" / "processed" / "spy_option_chain" / f"spy_chain_{year}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p))
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]); df["exp"] = pd.to_datetime(df["exp"])
    return df.rename(columns={"K": "strike"})


def build_features(panel):
    panel = panel.sort_values("date").copy()
    ret = panel["ret_spx"]
    vol = ret.rolling(22, min_periods=10).std()
    jump = (ret.abs() > 3.0 * vol).rolling(66, min_periods=20).mean()
    mean_j = float(jump.mean())
    panel["lam_ann"] = (6.0 * (jump / max(mean_j, 1e-6)).clip(0.3, 2.5)).fillna(6.0)
    panel["rv_hat"] = panel["rv_cc_ann_22"].fillna((panel["vix_close"] / 100.0) ** 2)
    return panel


def build_pool(chain, panel, start, end, every=1):
    by_date = {d: g for d, g in chain.groupby("date")}
    dates = panel[(panel["date"] >= start) & (panel["date"] <= end)]["date"].tolist()[::every]
    eps = []
    for d in dates:
        d0 = by_date.get(d)
        if d0 is None or d0.empty:
            continue
        cand = d0[(d0["cp"] == "c") & (d0["dte"].between(28, 45))]
        if cand.empty:
            continue
        exp = cand.iloc[(cand["dte"] - 30).abs().argmin()]["exp"]
        S0 = float(d0["S"].iloc[0])
        e0 = d0[(d0["exp"] == exp) & (d0["cp"] == "c")]
        if e0.empty:
            continue
        K = float(e0.iloc[(e0["strike"] - S0).abs().argmin()]["strike"])
        days = panel[(panel["date"] >= d) & (panel["date"] <= exp)]["date"].tolist()
        if len(days) < 10:
            continue
        eps.append({"start": d, "exp": exp, "K": K, "days": days[: T + 1]})
    return eps


def tensors(ep, chain, panel, exp_groups):
    by_date = exp_groups.get(ep["exp"])
    if by_date is None:
        return None
    S, static = [], []
    last = None
    for date in ep["days"]:
        d = by_date.get(date)
        if d is not None and not d.empty:
            d = d.assign(dist=(d["strike"] - ep["K"]).abs())
            last = d[d["dist"] == d["dist"].min()].iloc[0]
        if last is None:
            return None
        s = panel.loc[panel["date"] == date, "spy_close"]
        S_t = float(s.iloc[0]) if len(s) and np.isfinite(s.iloc[0]) else float(last["S"])
        tau = max((ep["exp"] - date).days / 365.0, 1 / 365.0)
        iv = float(last["iv"]) if np.isfinite(last["iv"]) else np.nan
        if not np.isfinite(iv):
            v = panel.loc[panel["date"] == date, "vix_close"]
            iv = float(v.iloc[0]) / 100.0 if len(v) else 0.2
        _, delta, gamma, vega = bs_price_delta_gamma_vega(
            np.array([S_t]), ep["K"], np.array([tau]), P.r, P.q, np.array([iv]))
        rv = panel.loc[panel["date"] == date, "rv_hat"]
        rv = float(rv.iloc[0]) if len(rv) else iv ** 2
        lam = panel.loc[panel["date"] == date, "lam_ann"]
        lam = float(lam.iloc[0]) if len(lam) else 6.0
        static.append(np.array([
            np.log(S_t / ep["K"]), tau, iv, float(delta[0]),
            float(gamma[0]) * S_t, float(vega[0]) / S_t,
            rv, H, lam, iv ** 2 - rv,
        ]))
        S.append(S_t)
    if len(S) < T + 1:
        return None
    return np.array(S[: T + 1]), np.array(static[: T + 1])


def rollout(policy, S, static, K, scale):
    B = S.shape[0]
    prev = torch.zeros(B)
    total = torch.zeros(B)
    for t in range(T):
        st = torch.cat([static[:, t, :6], prev.unsqueeze(1), static[:, t, 6:]], dim=1)
        h = policy(st)
        dpi = h * (S[:, t + 1] - S[:, t]) - COST * torch.abs(h - prev) * S[:, t]
        total = total + dpi
        prev = h
    return (total - torch.clamp(S[:, -1] - K, min=0.0)) / scale


def pack(eps, chain, panel, exp_groups):
    Ss, sts, Ks, scs, valid = [], [], [], [], []
    for ep in eps:
        out = tensors(ep, chain, panel, exp_groups)
        if out is None:
            continue
        Ss.append(out[0]); sts.append(out[1]); Ks.append(ep["K"]); scs.append(out[0][0] / 100.0)
        valid.append(ep)
    return ((torch.tensor(np.stack(Ss), dtype=torch.float32),
             torch.tensor(np.stack(sts), dtype=torch.float32),
             torch.tensor(np.array(Ks), dtype=torch.float32),
             torch.tensor(np.array(scs), dtype=torch.float32)), valid)


def train(policy, train_t, val_t, ckpt, iters, lr, tag):
    policy.load_state_dict(torch.load(ckpt, map_location="cpu"))
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    best, best_state, patience = np.inf, None, 0
    S, st, K, sc = train_t
    vS, vst, vK, vsc = val_t
    n = len(S)
    for it in range(iters):
        idx = np.random.choice(n, min(128, n), replace=False)
        loss = cvar_loss(rollout(policy, S[idx], st[idx], K[idx], sc[idx]), 0.05)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
        if (it + 1) % 100 == 0:
            policy.eval()
            with torch.no_grad():
                val = cvar_loss(rollout(policy, vS, vst, vK, vsc), 0.05).item()
            policy.train()
            print(f"{tag} {it+1}/{iters} train={loss.item():.4f} val={val:.4f}", flush=True)
            if val < best - 1e-4:
                best, best_state, patience = val, {k: v.clone() for k, v in policy.state_dict().items()}, 0
            else:
                patience += 1
                if patience >= 3:
                    break
    if best_state:
        policy.load_state_dict(best_state)
    return policy


def evaluate(policy, test_t, name, delta_only=False):
    S, st, K, sc = test_t
    S, st, K, sc = S, st, K, sc
    pnls = []
    for i in range(len(S)):
        prev = 0.0
        total = 0.0
        for t in range(T):
            s = st[i, t].numpy()
            if delta_only:
                h = float(s[3])
            else:
                state = np.concatenate([s[:6], [prev], s[6:]])
                with torch.no_grad():
                    h = float(policy(torch.tensor(state[None, :], dtype=torch.float32)).item())
            h = float(np.clip(h, 0.0, 1.5))
            total += h * (float(S[i, t + 1] - S[i, t])) - COST * abs(h - prev) * float(S[i, t])
            prev = h
        pnls.append((total - max(float(S[i, -1] - K[i]), 0.0)) / float(sc[i]))
    return np.array(pnls)


def main():
    panel = build_features(pd.read_parquet(ROOT / "data" / "processed" / "daily_panel.parquet"))
    chain = load_spy()
    print("building pools ...", flush=True)
    tr_eps = build_pool(chain, panel, "2010-01-01", "2017-12-31", every=1)
    va_eps = build_pool(chain, panel, "2018-01-01", "2019-12-31", every=3)
    te_eps = build_pool(chain, panel, "2020-01-01", "2023-12-31", every=1)
    print(f"train {len(tr_eps)} val {len(va_eps)} test {len(te_eps)}", flush=True)
    exp_groups = {e: {d: g for d, g in sub.groupby("date")}
                  for e, sub in chain[chain["cp"] == "c"].groupby("exp")}
    tr, tr_eps = pack(tr_eps, chain, panel, exp_groups)
    va, va_eps = pack(va_eps, chain, panel, exp_groups)
    te, te_eps = pack(te_eps, chain, panel, exp_groups)
    print("tensors", tr[0].shape, va[0].shape, te[0].shape, flush=True)

    rows = []
    pnls = {}
    # delta and delta-gamma benchmarks
    pnls["delta"] = evaluate(None, te, "delta", delta_only=True)
    # delta-gamma: h = delta + gamma*S*(S/K - 1); use state fields
    S, st, K, sc = te
    dg = []
    for i in range(len(S)):
        prev = 0.0; total = 0.0
        for t in range(T):
            s = st[i, t].numpy()
            h = float(s[3] + s[4] * (np.exp(s[0]) - 1.0))
            h = float(np.clip(h, 0.0, 1.5))
            total += h * (float(S[i, t + 1] - S[i, t])) - COST * abs(h - prev) * float(S[i, t])
            prev = h
        dg.append((total - max(float(S[i, -1] - K[i]), 0.0)) / float(sc[i]))
    pnls["delta_gamma"] = np.array(dg)

    mlp = MLPPolicy(11)
    train(mlp, tr, va, Path(__file__).parent / "mlp_policy.pt", 1200, 3e-4, "mlp")
    pnls["mlp"] = evaluate(mlp, te, "mlp")
    torch.save(mlp.state_dict(), Path(__file__).parent / "mlp_policy_real.pt")

    diff = DiffusionActor(11, K_steps=10)
    train(diff, tr, va, Path(__file__).parent / "diffusion_policy.pt", 900, 2e-4, "diffusion")
    pnls["diffusion"] = evaluate(diff, te, "diffusion")
    torch.save(diff.state_dict(), Path(__file__).parent / "diffusion_policy_real.pt")

    # metrics and month-level block bootstrap
    starts = np.array([e["start"] for e in te_eps])[: len(pnls["delta"])]
    months = pd.to_datetime(starts).to_period("M")
    for name, pnl in pnls.items():
        loss = -pnl
        q95, q99 = np.quantile(loss, 0.95), np.quantile(loss, 0.99)
        rows.append({
            "policy": name, "n": len(pnl), "mean_pnl": pnl.mean(), "std_pnl": pnl.std(),
            "cvar95": loss[loss >= q95].mean(), "cvar99": loss[loss >= q99].mean(),
            "rmse": np.sqrt(np.mean(pnl ** 2)),
        })
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "tab_real_daily.csv", index=False)
    print(df.to_string(index=False), flush=True)

    base = -pnls["delta"]
    rng = np.random.default_rng(7)
    boot_rows = []
    for name in ["mlp", "diffusion", "delta_gamma"]:
        x = -pnls[name]
        diffs = []
        for _ in range(2000):
            chosen = rng.choice(months.unique(), size=len(months.unique()), replace=True)
            idx = np.concatenate([np.where(months == m)[0] for m in chosen])
            def cv(a):
                k = max(1, int(0.05 * len(a)))
                return np.sort(a)[-k:].mean()
            diffs.append(cv(x[idx]) - cv(base[idx]))
        diffs = np.array(diffs)
        boot_rows.append({"policy": name, "diff": x.mean() - base.mean(),
                          "cvar95_diff": np.quantile(-x, 0.95) - np.quantile(-base, 0.95),
                          "ci_low": np.quantile(diffs, 0.025),
                          "ci_high": np.quantile(diffs, 0.975),
                          "p": 2 * min((diffs >= 0).mean(), (diffs <= 0).mean())})
    print(pd.DataFrame(boot_rows).to_string(index=False), flush=True)
    pd.DataFrame(boot_rows).to_csv(TAB / "tab_real_daily_bootstrap.csv", index=False)


if __name__ == "__main__":
    main()
