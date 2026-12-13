#!/usr/bin/env python3
"""Combined simulation figure: P&L distribution and conditional hedge-ratio distribution."""

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIG  # noqa: E402
from sim import bs_price_delta_gamma_vega, eval_numpy, simulate_paths  # noqa: E402
from run_sim_hedging import DiffusionActor, MLPPolicy, H, K, P, RV_STD, T  # noqa: E402

torch.set_num_threads(1)


def main():
    mlp = MLPPolicy(11); mlp.load_state_dict(torch.load(Path(__file__).parent / "mlp_policy.pt", map_location="cpu")); mlp.eval()
    diff = DiffusionActor(11, K_steps=10); diff.load_state_dict(torch.load(Path(__file__).parent / "diffusion_policy.pt", map_location="cpu")); diff.eval()

    S, v, lam = simulate_paths(2000, T, P, seed=123)
    pnls = {}
    pnls["delta"] = eval_numpy(lambda s: s[:, 3], S, v, K, T, P, H=H, rv_std=RV_STD, lam_path=lam)[0]
    for name, model in [("mlp", mlp), ("diffusion", diff)]:
        def pol(s, model=model):
            with torch.no_grad():
                return model(torch.tensor(s, dtype=torch.float32)).numpy()
        pnls[name] = eval_numpy(pol, S, v, K, T, P, H=H, rv_std=RV_STD, lam_path=lam)[0]

    # representative state: 30-day ATM, 20% vol, moderate jump intensity
    S0, tau, sigma = 100.0, 30 / 252.0, 0.20
    _, delta, gamma, vega = bs_price_delta_gamma_vega(
        np.array([S0]), K, np.array([tau]), P.r, P.q, np.array([sigma]))
    state = np.array([0.0, tau, sigma, float(delta[0]), float(gamma[0]) * S0,
                      float(vega[0]) / S0, 0.5, sigma ** 2, H, 12.0, 0.0])
    diff.train()
    with torch.no_grad():
        acts = diff(torch.tensor(np.repeat(state[None, :], 3000, axis=0), dtype=torch.float32)).numpy()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9})
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    bins = np.linspace(-4, 4, 60)
    for name, pnl in pnls.items():
        ax[0].hist(pnl, bins=bins, density=True, histtype="step", lw=1.0,
                   label=name.title())
    ax[0].set_xlabel("Terminal hedging P&L")
    ax[0].set_ylabel("Density")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("(a) Terminal P&L", fontsize=9)
    ax[0].grid(alpha=0.25)

    ax[1].hist(acts, bins=np.linspace(0.0, 1.0, 41), density=True, color="0.45", alpha=0.85)
    ax[1].set_xlabel("Hedge ratio")
    ax[1].set_ylabel("Density")
    ax[1].set_title("(b) Conditional hedge-ratio distribution (DDPM)", fontsize=9)
    ax[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_sim_combined.pdf")
    fig.savefig(FIG / "fig_sim_combined.png", dpi=200)
    print("saved", FIG / "fig_sim_combined.pdf", "actions mean/std", acts.mean(), acts.std())


if __name__ == "__main__":
    main()
