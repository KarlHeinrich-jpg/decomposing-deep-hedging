#!/usr/bin/env python3
"""
Simulation study: dynamic hedging of a short 30-day ATM call under a
Heston--jump data-generating process with Black--Scholes marking.

Policies:
  Delta, Delta-Gamma, MLP-CVaR (deep hedging), Diffusion-CVaR (DDRL),
  SAC, TD3.

Outputs: experiments/sim_hedging_results.csv, paper/tables/tab_sim_hedging.csv,
         paper/figures/fig_sim_cvar.pdf, fig_action_dist.pdf
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIG, TAB  # noqa: E402
from sim import (HestonJump, build_state_numpy, cvar_loss, eval_numpy,
                 metrics, rollout_torch, simulate_paths)  # noqa: E402

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(1)

T = 30
K = 100.0
P = HestonJump(v0=0.0204, kappa=3.5058, theta=0.0484, xi=0.9247, rho=-0.7416,
               lam=6.0 / 252.0, mu_j=-0.02, sigma_j=0.04,
               r=0.02, q=0.015, cost=2e-4)
H = 0.0168
RV_STD = 0.8


# ---------------------------------------------------------------------------
class MLPPolicy(nn.Module):
    def __init__(self, state_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, state):
        delta = state[:, 3:4]
        residual = 0.75 * torch.tanh(self.net(state))
        return torch.clamp(delta + residual, 0.0, 1.5).squeeze(-1)


class DiffusionActor(nn.Module):
    def __init__(self, state_dim, hidden=128, K_steps=10):
        super().__init__()
        self.K = K_steps
        self.net = nn.Sequential(
            nn.Linear(state_dim + 2, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        betas = torch.linspace(1e-4, 2e-2, K_steps)
        alphas = 1.0 - betas
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("abars", torch.cumprod(alphas, dim=0))

    def forward(self, state, a_init=None, steps=None):
        B = state.shape[0]
        a = torch.randn(B, 1, device=state.device) if a_init is None else a_init
        steps = self.K if steps is None else steps
        for k in reversed(range(self.K)):
            t = torch.full((B, 1), k / self.K, device=state.device)
            eps = self.net(torch.cat([state, a, t], dim=1))
            alpha = self.alphas[k]
            abar = self.abars[k]
            a_mean = (a - (1 - alpha) / torch.sqrt(1 - abar) * eps) / torch.sqrt(alpha)
            if k > 0 and steps > 1 and self.training:
                a = a_mean + torch.sqrt(self.betas[k]) * torch.randn_like(a)
            else:
                a = a_mean
        delta = state[:, 3:4]
        residual = torch.clamp(a, -0.75, 0.75)
        return torch.clamp(delta + residual, 0.0, 1.5).squeeze(-1)


def train_pathwise(policy, pool_S, pool_v, pool_lam, iters, lr=1e-3, batch=128, tag="policy"):
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, iters // 3), gamma=0.5)
    n = pool_S.shape[0]
    losses = []
    t0 = time.time()
    for it in range(iters):
        idx = np.random.choice(n, batch, replace=False)
        S = torch.tensor(pool_S[idx], dtype=torch.float32)
        v = torch.tensor(pool_v[idx], dtype=torch.float32)
        lam = torch.tensor(pool_lam[idx], dtype=torch.float32)
        total = rollout_torch(policy, S, v, K, T, P, H=H, rv_std=RV_STD, lam_path=lam)
        loss = cvar_loss(total, 0.05)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss))
        if (it + 1) % 100 == 0:
            print(f"{tag} {it+1}/{iters} cvar={np.mean(losses[-100:]):.4f} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)
    return losses


def collect_delta_states(S, v):
    """States visited by the delta hedge (used for behaviour cloning)."""
    B = S.shape[0]
    prev = np.zeros(B)
    rng = np.random.default_rng(5)
    rv_hat = np.exp(np.log(np.maximum(v[:, 0], 1e-6)) + RV_STD * rng.standard_normal(B))
    out = []
    for t in range(T):
        st, _, _, _, _ = build_state_numpy(
            S[:, t], v[:, t], K, np.full(B, (T - t) / 252.0), P.r, P.q,
            prev, rv_hat, H, P.lam)
        out.append(st)
        prev = st[:, 3]
    return np.concatenate(out, axis=0)


def train_diffusion_bc(policy, states, iters=400, batch=256, lr=1e-3):
    """Behaviour-clone the delta hedge (residual = 0) with a DDPM loss."""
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
        if (it + 1) % 100 == 0:
            print(f"diffusion-bc {it+1}/{iters} loss={loss.item():.4f}", flush=True)


# ---------------------------------------------------------------------------
# Gym environment for SAC / TD3
# ---------------------------------------------------------------------------
def make_env():
    import gymnasium as gym
    from gymnasium import spaces

    class HedgeEnv(gym.Env):
        def __init__(self):
            super().__init__()
            self.action_space = spaces.Box(low=-0.75, high=0.75, shape=(1,), dtype=np.float32)
            self.observation_space = spaces.Box(low=-10, high=10, shape=(11,), dtype=np.float32)
            self.reset()

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            self.S, self.v, self.lam = simulate_paths(1, T, P, seed=np.random.randint(1, 10 ** 9))
            self.t = 0
            self.prev_h = 0.0
            self.rv_hat = np.exp(np.log(max(self.v[0, 0], 1e-6))
                                 + RV_STD * np.random.randn())
            return self._obs(), {}

        def _obs(self):
            st, _, _, _, _ = build_state_numpy(
                np.array([self.S[0, self.t]]), np.array([self.v[0, self.t]]),
                K, np.array([(T - self.t) / 252.0]), P.r, P.q,
                np.array([self.prev_h]), np.array([self.rv_hat]), H, self.lam)
            return st[0].astype(np.float32)

        def step(self, action):
            obs = self._obs()
            delta = float(obs[3])
            h = float(np.clip(delta + np.clip(action[0], -0.75, 0.75), 0.0, 1.5))
            tau_t = (T - self.t) / 252.0
            s_t, v_t = self.S[0, self.t], self.v[0, self.t]
            from sim import bs_price_delta_gamma_vega
            price_t = bs_price_delta_gamma_vega(
                np.array([s_t]), K, np.array([tau_t]), P.r, P.q,
                np.array([np.sqrt(max(v_t, 1e-6))]))[0][0]
            if self.t < T - 1:
                price_n = bs_price_delta_gamma_vega(
                    np.array([self.S[0, self.t + 1]]), K,
                    np.array([(T - self.t - 1) / 252.0]), P.r, P.q,
                    np.array([np.sqrt(max(self.v[0, self.t + 1], 1e-6))]))[0][0]
            else:
                price_n = max(self.S[0, self.t + 1] - K, 0.0)
            dpi = -(price_n - price_t) + h * (self.S[0, self.t + 1] - s_t) \
                - P.cost * abs(h - self.prev_h) * s_t
            self.prev_h = h
            self.t += 1
            done = self.t >= T
            reward = -float(dpi ** 2) * 10.0
            return self._obs(), reward, done, False, {"dpi": dpi}

    return HedgeEnv()


def train_sb3(algo, steps=40000):
    from stable_baselines3 import SAC, TD3
    env = make_env()
    if algo == "sac":
        model = SAC("MlpPolicy", env, learning_rate=1e-3, buffer_size=200000,
                    batch_size=256, gamma=0.99, tau=0.005, verbose=0)
    else:
        model = TD3("MlpPolicy", env, learning_rate=1e-3, buffer_size=200000,
                    batch_size=256, gamma=0.99, tau=0.005, verbose=0)
    model.learn(total_timesteps=steps)
    return model


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    iters_mlp = 300 if args.quick else 1200
    iters_diff = 200 if args.quick else 800
    sb3_steps = 5000 if args.quick else 40000

    print("simulating training pool ...", flush=True)
    pool_S, pool_v, pool_lam = simulate_paths(8000 if not args.quick else 1000, T, P, seed=1)
    print("pool", pool_S.shape, flush=True)

    results = []
    paths = {}

    # ---------------- Delta / Delta-Gamma ----------------
    S_test, v_test, lam_test = simulate_paths(2000 if not args.quick else 300, T, P, seed=123)
    rv_hat = np.exp(np.log(np.maximum(v_test[:, 0], 1e-6)))
    # Delta and Delta-Gamma use the same evaluation loop with custom policies
    def delta_policy(state):
        return state[:, 3]

    def dg_policy(state):
        gamma_S = state[:, 4]
        log_m = state[:, 0]
        return state[:, 3] + gamma_S * (np.exp(log_m) - 1.0)

    for name, pol in [("delta", delta_policy), ("delta_gamma", dg_policy)]:
        pnl, turn, acts = eval_numpy(pol, S_test, v_test, K, T, P, H=H, rv_std=RV_STD,
                                     lam_path=lam_test)
        results.append({"policy": name, **metrics(pnl, turn)})
        paths[name] = pnl
        print(name, results[-1], flush=True)

    # ---------------- MLP CVaR ----------------
    mlp = MLPPolicy(11)
    nn.init.zeros_(mlp.net[-1].weight)
    nn.init.zeros_(mlp.net[-1].bias)
    train_pathwise(mlp, pool_S, pool_v, pool_lam, iters_mlp, tag="mlp")
    pnl, turn, acts = eval_numpy(lambda s: mlp(torch.tensor(s, dtype=torch.float32)).detach().numpy(),
                                 S_test, v_test, K, T, P, H=H, rv_std=RV_STD, lam_path=lam_test)
    results.append({"policy": "mlp_cvar", **metrics(pnl, turn)})
    paths["mlp_cvar"] = pnl
    torch.save(mlp.state_dict(), Path(__file__).parent / "mlp_policy.pt")
    print("mlp_cvar", results[-1], flush=True)

    # ---------------- Diffusion CVaR ----------------
    diff = DiffusionActor(11, K_steps=10)
    states_bc = collect_delta_states(pool_S[:2000], pool_v[:2000])
    train_diffusion_bc(diff, states_bc, iters=200 if args.quick else 600)
    train_pathwise(diff, pool_S, pool_v, pool_lam, iters_diff, tag="diffusion")
    pnl, turn, acts = eval_numpy(lambda s: diff(torch.tensor(s, dtype=torch.float32)).detach().numpy(),
                                 S_test, v_test, K, T, P, H=H, rv_std=RV_STD, lam_path=lam_test)
    results.append({"policy": "diffusion_cvar", **metrics(pnl, turn)})
    paths["diffusion_cvar"] = pnl
    torch.save(diff.state_dict(), Path(__file__).parent / "diffusion_policy.pt")
    print("diffusion_cvar", results[-1], flush=True)

    # ---------------- SAC / TD3 ----------------
    for algo in ["sac", "td3"]:
        try:
            model = train_sb3(algo, sb3_steps)
            def pol(s, model=model):
                res = np.array([model.predict(s[i], deterministic=True)[0][0]
                                for i in range(len(s))])
                return np.clip(s[:, 3] + res, 0.0, 1.5)
            pnl, turn, acts = eval_numpy(pol, S_test, v_test, K, T, P, H=H, rv_std=RV_STD, lam_path=lam_test)
            results.append({"policy": algo, **metrics(pnl, turn)})
            paths[algo] = pnl
            model.save(Path(__file__).parent / f"{algo}_policy")
            print(algo, results[-1], flush=True)
        except Exception as exc:
            print(f"{algo} failed: {exc}", flush=True)

    res = pd.DataFrame(results)
    res.to_csv(Path(__file__).parent / "sim_hedging_results.csv", index=False)
    res.to_csv(TAB / "tab_sim_hedging.csv", index=False)
    print(res.to_string(index=False), flush=True)

    # ---------------- action distribution (multimodality) ----------------
    # evaluate the diffusion policy repeatedly on the same state with different noise
    state_np, _, _, _, _ = build_state_numpy(
        np.full(200, 100.0), np.full(200, 0.04), K, np.full(200, 30 / 252.0),
        P.r, P.q, np.zeros(200), np.full(200, 0.04), H, P.lam)
    state_t = torch.tensor(state_np, dtype=torch.float32)
    with torch.no_grad():
        acts_diff = diff(state_t).numpy()
    # SAC actions on the same state
    acts_sac = None
    try:
        from stable_baselines3 import SAC
        # reuse the trained model if it exists in scope
        pass
    except Exception:
        pass
    np.save(Path(__file__).parent / "diffusion_actions_state.npy", acts_diff)

    # ---------------- figures ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9})
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    ax.bar(res["policy"], res["cvar95"], color="0.45")
    ax.set_ylabel("CVaR 95% (loss)")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_sim_cvar.pdf")
    fig.savefig(FIG / "fig_sim_cvar.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    bins = np.linspace(0, 1.5, 31)
    ax.hist(acts_diff, bins=bins, alpha=0.6, density=True, label="Diffusion policy")
    ax.set_xlabel("Hedge ratio")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_action_dist.pdf")
    fig.savefig(FIG / "fig_action_dist.png", dpi=200)
    plt.close(fig)

    # P&L distribution figure
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    for name in ["delta", "mlp_cvar", "diffusion_cvar"]:
        if name in paths:
            ax.hist(paths[name], bins=60, density=True, histtype="step",
                    label=name.replace("_", " ").title())
    ax.set_xlabel("Terminal hedging P&L")
    ax.set_ylabel("Density")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_pnl_dist.pdf")
    fig.savefig(FIG / "fig_pnl_dist.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
