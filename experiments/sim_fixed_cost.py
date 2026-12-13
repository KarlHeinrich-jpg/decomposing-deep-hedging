#!/usr/bin/env python3
"""
Fixed-cost hedging experiment.

A fixed cost per rebalance creates a no-trade band and a non-convex action
choice (hold vs. rebalance). This is the environment in which a multimodal
policy class is supposed to have an advantage over a Gaussian actor.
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
from common import TAB  # noqa: E402
from sim import HestonJump, cvar_loss, eval_numpy, metrics, rollout_torch, simulate_paths  # noqa: E402
from run_sim_hedging import (DiffusionActor, MLPPolicy, H, K, RV_STD, T,
                             collect_delta_states, train_diffusion_bc)  # noqa: E402

torch.set_num_threads(1)
torch.manual_seed(3)
P = HestonJump(v0=0.0204, kappa=3.5058, theta=0.0484, xi=0.9247, rho=-0.7416,
               lam=6.0 / 252.0, mu_j=-0.02, sigma_j=0.04,
               r=0.02, q=0.015, cost=2e-4, fixed_cost=0.05)


def train_policy(policy, pool_S, pool_v, pool_lam, iters, tag, lr=1e-3):
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, iters // 3), gamma=0.5)
    n = pool_S.shape[0]
    for it in range(iters):
        idx = np.random.choice(n, 128, replace=False)
        S = torch.tensor(pool_S[idx], dtype=torch.float32)
        v = torch.tensor(pool_v[idx], dtype=torch.float32)
        lam = torch.tensor(pool_lam[idx], dtype=torch.float32)
        total = rollout_torch(policy, S, v, K, T, P, H=H, rv_std=RV_STD, lam_path=lam)
        loss = cvar_loss(total, 0.05)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step(); sched.step()
        if (it + 1) % 100 == 0:
            print(f"{tag} {it+1}/{iters} cvar={loss.item():.4f}", flush=True)


def main():
    pool_S, pool_v, pool_lam = simulate_paths(8000, T, P, seed=31)
    S_test, v_test, lam_test = simulate_paths(2000, T, P, seed=432)
    rows, pnls = [], {}

    def delta_policy(state):
        return state[:, 3]

    def dg_policy(state):
        return state[:, 3] + state[:, 4] * (np.exp(state[:, 0]) - 1.0)

    for name, pol in [("delta", delta_policy), ("delta_gamma", dg_policy)]:
        pnl, turn, _ = eval_numpy(pol, S_test, v_test, K, T, P, H=H, rv_std=RV_STD,
                                  lam_path=lam_test)
        rows.append({"policy": name, **metrics(pnl, turn)}); pnls[name] = pnl
        print(name, rows[-1], flush=True)

    mlp = MLPPolicy(11)
    nn.init.zeros_(mlp.net[-1].weight); nn.init.zeros_(mlp.net[-1].bias)
    train_policy(mlp, pool_S, pool_v, pool_lam, 1200, "mlp")
    pnl, turn, _ = eval_numpy(lambda s: mlp(torch.tensor(s, dtype=torch.float32)).detach().numpy(),
                              S_test, v_test, K, T, P, H=H, rv_std=RV_STD, lam_path=lam_test)
    rows.append({"policy": "mlp", **metrics(pnl, turn)}); pnls["mlp"] = pnl
    print("mlp", rows[-1], flush=True)

    diff = DiffusionActor(11, K_steps=10)
    states_bc = collect_delta_states(pool_S[:2000], pool_v[:2000])
    train_diffusion_bc(diff, states_bc, iters=600)
    train_policy(diff, pool_S, pool_v, pool_lam, 800, "diffusion")
    pnl, turn, acts = eval_numpy(lambda s: diff(torch.tensor(s, dtype=torch.float32)).detach().numpy(),
                                 S_test, v_test, K, T, P, H=H, rv_std=RV_STD, lam_path=lam_test)
    rows.append({"policy": "diffusion", **metrics(pnl, turn)}); pnls["diffusion"] = pnl
    print("diffusion", rows[-1], flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(TAB / "tab_sim_fixed_cost.csv", index=False)
    print(df.to_string(index=False), flush=True)

    # inspect whether the fixed cost induces a bimodal action distribution
    diff.train()
    state = np.array([[0.0, 30 / 252.0, 0.2, 0.52, 2.0, 0.1, 0.5, 0.04, H, 12.0, 0.0]])
    with torch.no_grad():
        acts = diff(torch.tensor(np.repeat(state, 3000, axis=0), dtype=torch.float32)).numpy()
    print("action mean/std", acts.mean(), acts.std(), "min/max", acts.min(), acts.max())
    np.save(Path(__file__).parent / "fixed_cost_actions.npy", acts)


if __name__ == "__main__":
    main()
