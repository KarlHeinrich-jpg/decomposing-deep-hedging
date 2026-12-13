#!/usr/bin/env python3
"""Bootstrap significance of the simulation CVaR improvements."""

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim import eval_numpy, simulate_paths  # noqa: E402
from run_sim_hedging import DiffusionActor, MLPPolicy, H, K, P, RV_STD, T  # noqa: E402

torch.set_num_threads(1)
S, v, lam = simulate_paths(2000, T, P, seed=123)
mlp = MLPPolicy(11); mlp.load_state_dict(torch.load(Path(__file__).parent / "mlp_policy.pt", map_location="cpu")); mlp.eval()
diff = DiffusionActor(11, K_steps=10); diff.load_state_dict(torch.load(Path(__file__).parent / "diffusion_policy.pt", map_location="cpu")); diff.eval()

pnls = {}
pnls["delta"] = eval_numpy(lambda s: s[:, 3], S, v, K, T, P, H=H, rv_std=RV_STD, lam_path=lam)[0]
for name, model in [("mlp", mlp), ("diffusion", diff)]:
    def pol(s, model=model):
        with torch.no_grad():
            return model(torch.tensor(s, dtype=torch.float32)).numpy()
    pnls[name] = eval_numpy(pol, S, v, K, T, P, H=H, rv_std=RV_STD, lam_path=lam)[0]

rng = np.random.default_rng(99)
def cvar(loss, alpha):
    k = max(1, int(alpha * len(loss)))
    return np.sort(loss)[-k:].mean()

rows = []
for name in ["mlp", "diffusion"]:
    for alpha, tag in [(0.05, "95"), (0.01, "99")]:
        base = -pnls["delta"]; x = -pnls[name]
        diffs = []
        for _ in range(2000):
            idx = rng.integers(0, len(base), len(base))
            diffs.append(cvar(x[idx], alpha) - cvar(base[idx], alpha))
        diffs = np.array(diffs)
        rows.append({"policy": name, "level": tag,
                     "cvar_policy": cvar(x, alpha), "cvar_delta": cvar(base, alpha),
                     "diff": cvar(x, alpha) - cvar(base, alpha),
                     "ci_low": np.quantile(diffs, 0.025), "ci_high": np.quantile(diffs, 0.975),
                     "p": 2 * min((diffs >= 0).mean(), (diffs <= 0).mean())})
for r in rows:
    print(r)
