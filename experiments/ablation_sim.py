#!/usr/bin/env python3
"""Feature ablations for the diffusion hedging policy."""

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
from common import TAB  # noqa: E402
from sim import (build_state_numpy, cvar_loss, eval_numpy, metrics, rollout_torch,
                 simulate_paths)  # noqa: E402
from run_sim_hedging import DiffusionActor, H, K, P, RV_STD, T  # noqa: E402

torch.set_num_threads(1)
torch.manual_seed(11)


def collect_states(S, v, use_stack, use_rp):
    B = S.shape[0]
    prev = np.zeros(B)
    rng = np.random.default_rng(5)
    rv_hat = np.exp(np.log(np.maximum(v[:, 0], 1e-6)) + RV_STD * rng.standard_normal(B))
    out = []
    for t in range(T):
        st, _, _, _, _ = build_state_numpy(
            S[:, t], v[:, t], K, np.full(B, (T - t) / 252.0), P.r, P.q,
            prev, rv_hat, H, P.lam, use_stack, use_rp)
        out.append(st)
        prev = st[:, 3]
    return np.concatenate(out, axis=0)


def bc_warmstart(policy, states, iters=400, batch=256, lr=1e-3):
    states_t = torch.tensor(states, dtype=torch.float32)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    n = len(states_t)
    for it in range(iters):
        idx = np.random.choice(n, batch, replace=False)
        s = states_t[idx]
        a0 = torch.zeros(len(s), 1)
        k = torch.randint(0, policy.K, (len(s),))
        eps = torch.randn_like(a0)
        abar = policy.abars[k].unsqueeze(1)
        a_k = torch.sqrt(abar) * a0 + torch.sqrt(1 - abar) * eps
        t = k.float().unsqueeze(1) / policy.K
        pred = policy.net(torch.cat([s, a_k, t], dim=1))
        loss = torch.mean((pred - eps) ** 2)
        opt.zero_grad(); loss.backward(); opt.step()


def train_variant(use_stack, use_rp, iters=500, batch=128, seed=0):
    torch.manual_seed(seed)
    dim = 11 - (0 if use_stack else 1) - (0 if use_rp else 3)
    policy = DiffusionActor(dim, K_steps=10)
    pool_S, pool_v, pool_lam = simulate_paths(6000, T, P, seed=21 + seed)
    states_bc = collect_states(pool_S[:2000], pool_v[:2000], use_stack, use_rp)
    bc_warmstart(policy, states_bc, iters=400)
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    n = pool_S.shape[0]
    for it in range(iters):
        idx = np.random.choice(n, batch, replace=False)
        S = torch.tensor(pool_S[idx], dtype=torch.float32)
        v = torch.tensor(pool_v[idx], dtype=torch.float32)
        lam = torch.tensor(pool_lam[idx], dtype=torch.float32)
        total = rollout_torch(policy, S, v, K, T, P, H=H, rv_std=RV_STD,
                              use_stack=use_stack, use_rp=use_rp, lam_path=lam)
        loss = cvar_loss(total, 0.05)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if (it + 1) % 100 == 0:
            print(f"stack={use_stack} rp={use_rp} {it+1}/{iters} cvar={loss.item():.4f}", flush=True)
    policy.eval()
    S, v, lam = simulate_paths(2000, T, P, seed=123 + seed)

    def pol(state):
        with torch.no_grad():
            return policy(torch.tensor(state, dtype=torch.float32)).numpy()

    pnl, turn, _ = eval_numpy(pol, S, v, K, T, P, H=H, rv_std=RV_STD,
                              use_stack=use_stack, use_rp=use_rp, lam_path=lam)
    return metrics(pnl, turn)


def main():
    rows = []
    for use_stack, use_rp, name in [(True, True, "full"),
                                    (False, True, "no_stacking"),
                                    (True, False, "no_random_process"),
                                    (False, False, "neither")]:
        for seed in [0, 1, 2]:
            m = train_variant(use_stack, use_rp, seed=seed)
            rows.append({"variant": name, "seed": seed, **m})
            print(name, "seed", seed, rows[-1], flush=True)
    df = pd.DataFrame(rows)
    summary = df.groupby("variant")[["cvar95", "cvar99", "std_pnl", "turnover"]].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(TAB / "tab_ablation.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
