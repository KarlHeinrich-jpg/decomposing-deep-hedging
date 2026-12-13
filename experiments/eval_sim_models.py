#!/usr/bin/env python3
"""Evaluate saved simulation policies on held-out Heston--jump paths."""

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TAB, FIG  # noqa: E402
from sim import eval_numpy, metrics, simulate_paths  # noqa: E402
from run_sim_hedging import DiffusionActor, MLPPolicy, H, K, P, RV_STD, T  # noqa: E402

torch.set_num_threads(1)
torch.manual_seed(0)


def load_mlp():
    m = MLPPolicy(11)
    p = Path(__file__).parent / "mlp_policy.pt"
    m.load_state_dict(torch.load(p, map_location="cpu"))
    m.eval()
    return m


def load_diff():
    m = DiffusionActor(11, K_steps=10)
    p = Path(__file__).parent / "diffusion_policy.pt"
    m.load_state_dict(torch.load(p, map_location="cpu"))
    m.eval()
    return m


def main():
    S, v, lam = simulate_paths(2000, T, P, seed=123)
    rv_hat = np.exp(np.log(np.maximum(v[:, 0], 1e-6)))
    rows = []
    pnls = {}

    def delta_policy(state):
        return state[:, 3]

    def dg_policy(state):
        return state[:, 3] + state[:, 4] * (np.exp(state[:, 0]) - 1.0)

    for name, pol in [("delta", delta_policy), ("delta_gamma", dg_policy)]:
        pnl, turn, _ = eval_numpy(pol, S, v, K, T, P, H=H, rv_std=RV_STD, lam_path=lam)
        rows.append({"policy": name, **metrics(pnl, turn)})
        pnls[name] = pnl
        print(name, rows[-1], flush=True)

    for name, model in [("mlp_cvar", load_mlp()), ("diffusion_cvar", load_diff())]:
        def pol(state, model=model):
            with torch.no_grad():
                return model(torch.tensor(state, dtype=torch.float32)).numpy()
        pnl, turn, _ = eval_numpy(pol, S, v, K, T, P, H=H, rv_std=RV_STD, lam_path=lam)
        rows.append({"policy": name, **metrics(pnl, turn)})
        pnls[name] = pnl
        print(name, rows[-1], flush=True)

    for algo in ["sac", "td3"]:
        p = Path(__file__).parent / f"{algo}_policy.zip"
        if not p.exists():
            continue
        try:
            if algo == "sac":
                from stable_baselines3 import SAC
                model = SAC.load(str(p))
            else:
                from stable_baselines3 import TD3
                model = TD3.load(str(p))
            def pol(state, model=model):
                res = np.array([model.predict(state[i], deterministic=True)[0][0]
                                for i in range(len(state))])
                return np.clip(state[:, 3] + res, 0.0, 1.5)
            pnl, turn, _ = eval_numpy(pol, S, v, K, T, P, H=H, rv_std=RV_STD, lam_path=lam)
            rows.append({"policy": algo, **metrics(pnl, turn)})
            pnls[algo] = pnl
            print(algo, rows[-1], flush=True)
        except Exception as exc:
            print(f"{algo} failed: {exc}", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(Path(__file__).parent / "sim_hedging_results.csv", index=False)
    res.to_csv(TAB / "tab_sim_hedging.csv", index=False)
    print(res.to_string(index=False), flush=True)

    # P&L distribution figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9})
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    for name in ["delta", "mlp_cvar", "diffusion_cvar"]:
        if name in pnls:
            ax.hist(pnls[name], bins=60, density=True, histtype="step",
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
