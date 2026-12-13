#!/usr/bin/env python3
"""
Real-data hedging of a short ATM straddle (SPY, 2010-2023).

The liability is a 30-day ATM straddle: payoff |S_T - K|. Its delta is near
zero at inception and its gamma/vega are twice those of a single call, so
delta hedging is less complete than for a call. We train MLP and diffusion
policies on 2010-2017, validate on 2018-2019, and test on 2020-2023 with
daily overlapping episodes.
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
from real_daily import build_features, load_spy  # noqa: E402
from run_sim_hedging import H  # noqa: E402

torch.set_num_threads(1)
torch.manual_seed(5)
COST = 2e-4
T = 20
R, Q = 0.02, 0.015


class StraddleMLP(nn.Module):
    def __init__(self, state_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, state):
        delta = state[:, 3:4]
        return torch.clamp(delta + 1.5 * torch.tanh(self.net(state)), -2.0, 2.0).squeeze(-1)


class StraddleDiffusion(nn.Module):
    def __init__(self, state_dim, hidden=128, K_steps=10):
        super().__init__()
        self.K = K_steps
        self.net = nn.Sequential(
            nn.Linear(state_dim + 2, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        betas = torch.linspace(1e-4, 2e-2, K_steps)
        alphas = 1 - betas
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("abars", torch.cumprod(alphas, dim=0))

    def forward(self, state, a_init=None):
        B = state.shape[0]
        a = torch.randn(B, 1, device=state.device) if a_init is None else a_init
        for k in reversed(range(self.K)):
            t = torch.full((B, 1), k / self.K, device=state.device)
            eps = self.net(torch.cat([state, a, t], dim=1))
            abar = self.abars[k]
            a_mean = (a - (1 - self.alphas[k]) / torch.sqrt(1 - abar) * eps) / torch.sqrt(self.alphas[k])
            if k > 0 and self.training:
                a = a_mean + torch.sqrt(self.betas[k]) * torch.randn_like(a)
            else:
                a = a_mean
        delta = state[:, 3:4]
        return torch.clamp(delta + torch.clamp(a, -1.5, 1.5), -2.0, 2.0).squeeze(-1)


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
        e = d0[(d0["exp"] == exp)]
        K = float(e.iloc[(e["strike"] - S0).abs().argmin()]["strike"])
        days = panel[(panel["date"] >= d) & (panel["date"] <= exp)]["date"].tolist()
        if len(days) < T + 1:
            continue
        eps.append({"start": d, "exp": exp, "K": K, "days": days[: T + 1]})
    return eps


def tensors(ep, groups_c, groups_p, panel):
    bc = groups_c.get(ep["exp"]); bp = groups_p.get(ep["exp"])
    if bc is None or bp is None:
        return None
    S, static = [], []
    last_c = last_p = None
    for date in ep["days"]:
        c = bc.get(date); p = bp.get(date)
        if c is not None and not c.empty:
            c = c.assign(dist=(c["strike"] - ep["K"]).abs()); last_c = c[c["dist"] == c["dist"].min()].iloc[0]
        if p is not None and not p.empty:
            p = p.assign(dist=(p["strike"] - ep["K"]).abs()); last_p = p[p["dist"] == p["dist"].min()].iloc[0]
        if last_c is None or last_p is None:
            return None
        s = panel.loc[panel["date"] == date, "spy_close"]
        S_t = float(s.iloc[0]) if len(s) and np.isfinite(s.iloc[0]) else float(last_c["S"])
        tau = max((ep["exp"] - date).days / 365.0, 1 / 365.0)
        ivc = float(last_c["iv"]) if np.isfinite(last_c["iv"]) else np.nan
        ivp = float(last_p["iv"]) if np.isfinite(last_p["iv"]) else np.nan
        iv = np.nanmean([ivc, ivp])
        if not np.isfinite(iv):
            v = panel.loc[panel["date"] == date, "vix_close"]
            iv = float(v.iloc[0]) / 100.0 if len(v) else 0.2
        price, delta_c, gamma_c, vega_c = bs_price_delta_gamma_vega(
            np.array([S_t]), ep["K"], np.array([tau]), R, Q, np.array([iv]))
        delta_s = 2 * float(delta_c[0]) - 1
        gamma_s = 2 * float(gamma_c[0])
        vega_s = 2 * float(vega_c[0])
        rv = panel.loc[panel["date"] == date, "rv_hat"]; rv = float(rv.iloc[0]) if len(rv) else iv ** 2
        lam = panel.loc[panel["date"] == date, "lam_ann"]; lam = float(lam.iloc[0]) if len(lam) else 6.0
        static.append(np.array([np.log(S_t / ep["K"]), tau, iv, delta_s,
                                gamma_s * S_t, vega_s / S_t, rv, H, lam, iv ** 2 - rv]))
        S.append(S_t)
    if len(S) < T + 1:
        return None
    return np.array(S[: T + 1]), np.array(static[: T + 1])


def pack(eps, groups_c, groups_p, panel):
    Ss, sts, Ks, scs, valid = [], [], [], [], []
    for ep in eps:
        out = tensors(ep, groups_c, groups_p, panel)
        if out is None:
            continue
        Ss.append(out[0]); sts.append(out[1]); Ks.append(ep["K"]); scs.append(out[0][0] / 100.0); valid.append(ep)
    return (torch.tensor(np.stack(Ss), dtype=torch.float32),
            torch.tensor(np.stack(sts), dtype=torch.float32),
            torch.tensor(np.array(Ks), dtype=torch.float32),
            torch.tensor(np.array(scs), dtype=torch.float32)), valid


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
    return (total - torch.abs(S[:, -1] - K)) / scale


def train(policy, tr, va, iters, lr, tag):
    S, st, K, sc = tr; vS, vst, vK, vsc = va
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    best, state, patience = np.inf, None, 0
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
                best, state, patience = val, {k: v.clone() for k, v in policy.state_dict().items()}, 0
            else:
                patience += 1
                if patience >= 3:
                    break
    if state:
        policy.load_state_dict(state)


def evaluate(policy, te, kind="policy"):
    S, st, K, sc = te
    pnls = []
    for i in range(len(S)):
        prev = 0.0; total = 0.0
        for t in range(T):
            s = st[i, t].numpy()
            if kind == "delta":
                h = float(s[3])
            elif kind == "delta_gamma":
                h = float(s[3] + s[4] * (np.exp(s[0]) - 1.0))
            elif kind == "zero":
                h = 0.0
            else:
                state = np.concatenate([s[:6], [prev], s[6:]])
                with torch.no_grad():
                    h = float(policy(torch.tensor(state[None, :], dtype=torch.float32)).item())
            h = float(np.clip(h, -2.0, 2.0))
            total += h * (float(S[i, t + 1] - S[i, t])) - COST * abs(h - prev) * float(S[i, t])
            prev = h
        pnls.append((total - abs(float(S[i, -1] - K[i]))) / float(sc[i]))
    return np.array(pnls)


def main():
    panel = build_features(pd.read_parquet(ROOT / "data" / "processed" / "daily_panel.parquet"))
    chain = load_spy()
    groups_c = {e: {d: g for d, g in sub.groupby("date")} for e, sub in chain[chain["cp"] == "c"].groupby("exp")}
    groups_p = {e: {d: g for d, g in sub.groupby("date")} for e, sub in chain[chain["cp"] == "p"].groupby("exp")}
    print("building pools ...", flush=True)
    tr_eps = build_pool(chain, panel, "2010-01-01", "2017-12-31", 1)
    va_eps = build_pool(chain, panel, "2018-01-01", "2019-12-31", 3)
    te_eps = build_pool(chain, panel, "2020-01-01", "2023-12-31", 1)
    tr, _ = pack(tr_eps, groups_c, groups_p, panel)
    va, _ = pack(va_eps, groups_c, groups_p, panel)
    te, te_valid = pack(te_eps, groups_c, groups_p, panel)
    print(f"train {tr[0].shape[0]} val {va[0].shape[0]} test {te[0].shape[0]}", flush=True)

    pnls = {}
    for kind in ["delta", "delta_gamma", "zero"]:
        pnls[kind] = evaluate(None, te, kind)
    mlp = StraddleMLP(11)
    train(mlp, tr, va, 1200, 3e-4, "mlp")
    pnls["mlp"] = evaluate(mlp, te)
    torch.save(mlp.state_dict(), Path(__file__).parent / "straddle_mlp.pt")
    diff = StraddleDiffusion(11, K_steps=10)
    # behaviour cloning to the delta hedge
    states_bc = []
    S, st, K, sc = tr
    for i in range(min(1500, len(S))):
        prev = 0.0
        for t in range(T):
            s = st[i, t].numpy()
            states_bc.append(np.concatenate([s[:6], [prev], s[6:]]))
            prev = float(s[3])
    states_bc = torch.tensor(np.array(states_bc), dtype=torch.float32)
    opt = torch.optim.Adam(diff.parameters(), lr=1e-3)
    for it in range(600):
        idx = np.random.choice(len(states_bc), 256, replace=False)
        s = states_bc[idx]
        a0 = torch.zeros(len(s), 1)
        k = torch.randint(0, diff.K, (len(s),))
        eps = torch.randn_like(a0)
        abar = diff.abars[k].unsqueeze(1)
        ak = torch.sqrt(abar) * a0 + torch.sqrt(1 - abar) * eps
        t = k.float().unsqueeze(1) / diff.K
        loss = torch.mean((diff.net(torch.cat([s, ak, t], dim=1)) - eps) ** 2)
        opt.zero_grad(); loss.backward(); opt.step()
    train(diff, tr, va, 900, 2e-4, "diffusion")
    pnls["diffusion"] = evaluate(diff, te)
    torch.save(diff.state_dict(), Path(__file__).parent / "straddle_diffusion.pt")

    rows = []
    for name, pnl in pnls.items():
        loss = -pnl
        q95, q99 = np.quantile(loss, 0.95), np.quantile(loss, 0.99)
        rows.append({"policy": name, "n": len(pnl), "mean_pnl": pnl.mean(), "std_pnl": pnl.std(),
                     "cvar95": loss[loss >= q95].mean(), "cvar99": loss[loss >= q99].mean(),
                     "rmse": np.sqrt(np.mean(pnl ** 2))})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "tab_real_straddle.csv", index=False)
    print(df.to_string(index=False), flush=True)

    starts = np.array([e["start"] for e in te_valid])[: len(pnls["delta"])]
    months = pd.to_datetime(starts).to_period("M")
    rng = np.random.default_rng(5)
    boot = []
    base = -pnls["delta"]
    for name in ["mlp", "diffusion"]:
        x = -pnls[name]; diffs = []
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
    pd.DataFrame(boot).to_csv(TAB / "tab_real_straddle_bootstrap.csv", index=False)


if __name__ == "__main__":
    main()
