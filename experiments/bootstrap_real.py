#!/usr/bin/env python3
"""Bootstrap confidence intervals for real-data CVaR differences vs delta."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TAB  # noqa: E402

RNG = np.random.default_rng(2026)


def cvar(loss, alpha):
    k = max(1, int(alpha * len(loss)))
    return np.sort(loss)[-k:].mean()


def main():
    rows = []
    for market in ["SPY", "SPX"]:
        base_path = Path(__file__).parent / f"real_pnls_{market}_delta.csv"
        if not base_path.exists():
            continue
        base = pd.read_csv(base_path).sort_values("episode")["pnl"].to_numpy()
        for p in sorted(Path(__file__).parent.glob(f"real_pnls_{market}_*.csv")):
            policy = p.stem.replace(f"real_pnls_{market}_", "")
            if policy == "delta":
                continue
            pnl = pd.read_csv(p).sort_values("episode")["pnl"].to_numpy()
            n = min(len(base), len(pnl))
            b, x = -base[:n], -pnl[:n]
            for alpha, tag in [(0.05, "95"), (0.01, "99")]:
                diffs = []
                for _ in range(2000):
                    idx = RNG.integers(0, n, n)
                    diffs.append(cvar(x[idx], alpha) - cvar(b[idx], alpha))
                diffs = np.array(diffs)
                rows.append({
                    "market": market, "policy": policy, "level": tag, "n": n,
                    "cvar_policy": cvar(x, alpha), "cvar_delta": cvar(b, alpha),
                    "diff": cvar(x, alpha) - cvar(b, alpha),
                    "ci_low": np.quantile(diffs, 0.025),
                    "ci_high": np.quantile(diffs, 0.975),
                    "p_two_sided": 2 * min((diffs >= 0).mean(), (diffs <= 0).mean()),
                })
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "tab_bootstrap.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
