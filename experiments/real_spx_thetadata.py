#!/usr/bin/env python3
"""
Real SPX hedging test on ThetaData EOD chains (2023-06 -> 2026-12).

Liability: short 30-day ATM call (SPX monthly, AM-settled, European).
Hedge: the SPX index. Episodes: daily overlapping, 20 trading days.

Policies:
  - delta, delta-gamma
  - simulation-trained MLP / diffusion, zero-shot
  - MLP / diffusion fine-tuned on SPX 2023-2024, tested 2025-2026

Bootstrap: month-level block bootstrap.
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
from run_sim_hedging import DiffusionActor, MLPPolicy, H  # noqa: E402

torch.set_num_threads(1)
torch.manual_seed(13)
COST = 2e-4
T = 20


def load_atm():
    frames = []
    for year in [2023, 2024, 2025, 2026]:
        p = ROOT / "data" / "processed" / "spx_thetadata" / f"spx_atm_{year}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p))
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]); df["exp"] = pd.to_datetime(df["exp"])
    return df


def build_pool(atm, panel, start, end, every=1):
    by_date = {d: g for d, g in atm.groupby("date")}
    dates = panel[(panel["date"] >= start) & (panel["date"] <= end)]["date"].tolist()[::every]
    eps = []
    for d in dates:
        d0 = by_date.get(d)
        if d0 is None or d0.empty:
            continue
        cand = d0[(d0["cp"] == "c") & (d0["dte"].between(25, 45))]
        if cand.empty:
            continue
        exp = cand.iloc[(cand["dte"] - 30).abs().argmin()]["exp"]
        S0 = panel.loc[panel["date"] == d, "spx_close"]
        if not len(S0):
            continue
        S0 = float(S0.iloc[0])
        e = d0[(d0["exp"] == exp) & (d0["cp"] == "c")]
        K = float(e.iloc[(e["strike"] - S0).abs().argmin()]["strike"])
        days = [x for x in panel["date"].tolist() if d <= x <= exp]
        if len(days) < T + 1:
            continue
        eps.append({"start": d, "exp": exp, "K": K, "days": days[: T + 1]})
    return eps


def episode_tensors(ep, by_exp, panel, rv_mode="stack"):
    sub = by_exp.get(ep["exp"])
    if sub is None:
        return None
    by_date = {d: g for d, g in sub.groupby("date")}
    S, static, C = [], [], []
    last = None
    for date in ep["days"]:
        g = by_date.get(date)
        if g is not None and not g.empty:
            g = g.assign(dist=(g["strike"] - ep["K"]).abs())
            last = g[g["dist"] == g["dist"].min()].iloc[0]
        row = panel.loc[panel["date"] == date]
        if row.empty or last is None:
            return None
        S_t = float(row["spx_close"].iloc[0])
        tau = max((ep["exp"] - date).days / 365.0, 1 / 365.0)
        iv = float(last["mid"])  # placeholder, replaced below
        # compute IV from the mid via bisection
        mid = float(last["mid"])
        if not np.isfinite(mid) or mid <= 0:
            return None
        lo, hi = 1e-3, 3.0
        for _ in range(60):
            m = 0.5 * (lo + hi)
            p = bs_price_delta_gamma_vega(np.array([S_t]), ep["K"], np.array([tau]),
                                          0.02, 0.015, np.array([m]))[0][0]
            if p > mid:
                hi = m
            else:
                lo = m
        iv = 0.5 * (lo + hi)
        _, delta, gamma, vega = bs_price_delta_gamma_vega(
            np.array([S_t]), ep["K"], np.array([tau]), 0.02, 0.015, np.array([iv]))
        rv_cc = float(row["rv_cc_ann_22"].iloc[0])
        if rv_mode == "cc":
            rv = rv_cc
        else:
            rv = (float(row["p_stack"].iloc[0])
                  if "p_stack" in row and np.isfinite(row["p_stack"].iloc[0])
                  else rv_cc)
        vix = float(row["vix_close"].iloc[0]) / 100.0 if np.isfinite(row["vix_close"].iloc[0]) else iv
        static.append(np.array([np.log(S_t / ep["K"]), tau, iv, float(delta[0]),
                                float(gamma[0]) * S_t, float(vega[0]) / S_t,
                                rv, H, 6.0, iv ** 2 - rv]))
        S.append(S_t); C.append(mid)
    return np.array(S), np.array(static), np.array(C)


def pack(eps, by_exp, panel, rv_mode="stack"):
    Ss, sts, Cs, Ks, scs, valid = [], [], [], [], [], []
    for ep in eps:
        out = episode_tensors(ep, by_exp, panel, rv_mode=rv_mode)
        if out is None:
            continue
        Ss.append(out[0]); sts.append(out[1]); Cs.append(out[2]); Ks.append(ep["K"])
        scs.append(out[0][0] / 1000.0); valid.append(ep)
    return (torch.tensor(np.stack(Ss), dtype=torch.float32),
            torch.tensor(np.stack(sts), dtype=torch.float32),
            torch.tensor(np.stack(Cs), dtype=torch.float32),
            torch.tensor(np.array(Ks), dtype=torch.float32),
            torch.tensor(np.array(scs), dtype=torch.float32)), valid


def rollout(policy, S, static, C, K, scale):
    B = S.shape[0]
    prev = torch.zeros(B)
    total = torch.zeros(B)
    for t in range(T):
        st = torch.cat([static[:, t, :6], prev.unsqueeze(1), static[:, t, 6:]], dim=1)
        h = policy(st)
        total = total - (C[:, t + 1] - C[:, t]) + h * (S[:, t + 1] - S[:, t]) \
            - COST * torch.abs(h - prev) * S[:, t]
        prev = h
    return total / scale


def train(policy, tr, va, iters, lr, tag, load=None):
    if load is not None and Path(load).exists():
        policy.load_state_dict(torch.load(load, map_location="cpu"))
    S, st, C, K, sc = tr; vS, vst, vC, vK, vsc = va
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    best, state, patience = np.inf, None, 0
    n = len(S)
    for it in range(iters):
        idx = np.random.choice(n, min(128, n), replace=False)
        loss = cvar_loss(rollout(policy, S[idx], st[idx], C[idx], K[idx], sc[idx]), 0.05)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
        if (it + 1) % 100 == 0:
            policy.eval()
            with torch.no_grad():
                val = cvar_loss(rollout(policy, vS, vst, vC, vK, vsc), 0.05).item()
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
    S, st, C, K, sc = te
    pnls = []
    for i in range(len(S)):
        prev = 0.0; total = 0.0
        for t in range(T):
            s = st[i, t].numpy()
            if kind == "delta":
                h = float(s[3])
            elif kind == "delta_gamma":
                h = float(s[3] + s[4] * (np.exp(s[0]) - 1.0))
            else:
                state = np.concatenate([s[:6], [prev], s[6:]])
                with torch.no_grad():
                    h = float(policy(torch.tensor(state[None, :], dtype=torch.float32)).item())
            h = float(np.clip(h, 0.0, 1.5))
            total += -(float(C[i, t + 1] - C[i, t])) + h * (float(S[i, t + 1] - S[i, t])) \
                - COST * abs(h - prev) * float(S[i, t])
            prev = h
        pnls.append(total / float(sc[i]))
    return np.array(pnls)


def cvar_np(loss, alpha=0.05):
    """CVaR of a numpy array of losses, using the same tail definition as
    Table 8 (mean of losses at or above the alpha quantile)."""
    q = np.quantile(loss, 1 - alpha)
    return loss[loss >= q].mean()


def paired_month_bootstrap(x, y, months, n_boot=4000, alpha=0.05, seed=23):
    """Paired month-block bootstrap of CVaR_alpha(x) - CVaR_alpha(y).

    Both P&L vectors are resampled with the same month blocks, so the
    difference is paired episode by episode. Negative values mean x has the
    lower tail loss (x is better).
    """
    rng = np.random.default_rng(seed)
    uniq = months.unique()
    idx_by_month = {m: np.where(months == m)[0] for m in uniq}
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        chosen = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([idx_by_month[m] for m in chosen])
        diffs[b] = cvar_np(x[idx], alpha) - cvar_np(y[idx], alpha)
    obs = cvar_np(x, alpha) - cvar_np(y, alpha)
    p = 2 * min((diffs >= 0).mean(), (diffs <= 0).mean())
    return {"cvar_diff": obs, "ci_low": np.quantile(diffs, 0.025),
            "ci_high": np.quantile(diffs, 0.975), "p": min(1.0, p)}


def main():
    panel = pd.read_parquet(ROOT / "data" / "processed" / "daily_panel.parquet")
    panel = panel[(panel["date"] >= "2023-06-01") & (panel["date"] <= "2026-12-01")].sort_values("date")
    atm = load_atm()
    stack = pd.read_csv(Path(__file__).parent / "stacking_v2_predictions.csv", parse_dates=["date"])
    panel = panel.merge(stack[["date", "p_stack"]], on="date", how="left")
    by_exp = {e: g for e, g in atm.groupby("exp")}
    print("atm", atm.shape, atm["date"].nunique(), "dates", flush=True)

    tr_eps = build_pool(atm, panel, "2023-06-01", "2024-06-30", every=2)
    va_eps = build_pool(atm, panel, "2024-07-01", "2024-12-31", every=2)
    te_eps = build_pool(atm, panel, "2025-01-01", "2026-11-30", every=1)
    tr, _ = pack(tr_eps, by_exp, panel); va, _ = pack(va_eps, by_exp, panel); te, te_valid = pack(te_eps, by_exp, panel)
    # Same test episodes, but the state carries trailing 22-day realised variance
    # (rv_cc_ann_22) instead of the stacked 5-day forecast (p_stack).
    te_cc, te_cc_valid = pack(te_eps, by_exp, panel, rv_mode="cc")
    assert [e["start"] for e in te_cc_valid] == [e["start"] for e in te_valid], "episode sets differ"
    print(f"train {tr[0].shape[0]} val {va[0].shape[0]} test {te[0].shape[0]}", flush=True)

    pnls = {}
    for kind in ["delta", "delta_gamma"]:
        pnls[kind] = evaluate(None, te, kind)

    mlp0 = MLPPolicy(11); mlp0.load_state_dict(torch.load(Path(__file__).parent / "mlp_policy.pt", map_location="cpu")); mlp0.eval()
    pnls["mlp_zeroshot"] = evaluate(mlp0, te)
    diff0 = DiffusionActor(11, K_steps=10); diff0.load_state_dict(torch.load(Path(__file__).parent / "diffusion_policy.pt", map_location="cpu")); diff0.eval()
    pnls["diff_zeroshot"] = evaluate(diff0, te)

    mlp = MLPPolicy(11)
    train(mlp, tr, va, 500, 2e-4, "mlp-ft", load=str(Path(__file__).parent / "mlp_policy.pt"))
    pnls["mlp_ft"] = evaluate(mlp, te)
    diff = DiffusionActor(11, K_steps=10)
    train(diff, tr, va, 400, 1e-4, "diff-ft", load=str(Path(__file__).parent / "diffusion_policy.pt"))
    pnls["diff_ft"] = evaluate(diff, te)

    rows = []
    for name, pnl in pnls.items():
        loss = -pnl
        q95, q99 = np.quantile(loss, 0.95), np.quantile(loss, 0.99)
        rows.append({"policy": name, "n": len(pnl), "mean": pnl.mean(), "std": pnl.std(),
                     "cvar95": loss[loss >= q95].mean(), "cvar99": loss[loss >= q99].mean()})
    res = pd.DataFrame(rows)
    print(res.to_string(index=False), flush=True)
    res.to_csv(TAB / "tab_real_spx_thetadata.csv", index=False)

    starts = pd.to_datetime([e["start"] for e in te_valid])[: len(pnls["delta"])]
    months = starts.to_period("M")
    rng = np.random.default_rng(17)
    base = -pnls["delta"]
    boot = []
    for name in [k for k in pnls if k not in ("delta",)]:
        x = -pnls[name]; diffs = []
        for _ in range(2000):
            chosen = rng.choice(months.unique(), len(months.unique()), replace=True)
            idx = np.concatenate([np.where(months == m)[0] for m in chosen])
            def cv(a):
                k = max(1, int(0.05 * len(a)))
                return np.sort(a)[-k:].mean()
            diffs.append(cv(x[idx]) - cv(base[idx]))
        diffs = np.array(diffs)
        def cv(a):
            k = max(1, int(0.05 * len(a)))
            return np.sort(a)[-k:].mean()
        boot.append({"policy": name, "cvar_diff": cv(x) - cv(base),
                     "ci_low": np.quantile(diffs, 0.025), "ci_high": np.quantile(diffs, 0.975),
                     "p": 2 * min((diffs >= 0).mean(), (diffs <= 0).mean())})
    print(pd.DataFrame(boot).to_string(index=False), flush=True)
    pd.DataFrame(boot).to_csv(TAB / "tab_real_spx_thetadata_bootstrap.csv", index=False)

    # ------------------------------------------------------------------
    # Task A: stacked forecast vs trailing realised variance in the state
    # ------------------------------------------------------------------
    pnls["mlp_zeroshot_cc"] = evaluate(mlp0, te_cc)
    pnls["diff_zeroshot_cc"] = evaluate(diff0, te_cc)

    rows_a = []
    for label, k_stack, k_cc in [("delta", "delta", "delta"),
                                 ("mlp_zeroshot", "mlp_zeroshot", "mlp_zeroshot_cc"),
                                 ("diff_zeroshot", "diff_zeroshot", "diff_zeroshot_cc")]:
        ls, lc = -pnls[k_stack], -pnls[k_cc]
        b95 = paired_month_bootstrap(ls, lc, months, alpha=0.05, seed=31)
        b99 = paired_month_bootstrap(ls, lc, months, alpha=0.01, seed=32)
        rows_a.append({"policy": label,
                       "cvar95_stack": cvar_np(ls, 0.05), "cvar95_cc": cvar_np(lc, 0.05),
                       "diff95": b95["cvar_diff"], "ci95_low": b95["ci_low"],
                       "ci95_high": b95["ci_high"], "p95": b95["p"],
                       "cvar99_stack": cvar_np(ls, 0.01), "cvar99_cc": cvar_np(lc, 0.01),
                       "diff99": b99["cvar_diff"], "ci99_low": b99["ci_low"],
                       "ci99_high": b99["ci_high"], "p99": b99["p"]})
    tab_a = pd.DataFrame(rows_a)
    print("\n=== Task A: stack vs cc in the state (diff = stack - cc; negative = stack better) ===",
          flush=True)
    print(tab_a.to_string(index=False), flush=True)
    tab_a.to_csv(TAB / "tab_real_spx_stack_ablation.csv", index=False)

    # ------------------------------------------------------------------
    # Task B: diffusion vs MLP, paired month-block bootstrap
    # ------------------------------------------------------------------
    rows_b = []
    for label, kd, km in [("zero-shot", "diff_zeroshot", "mlp_zeroshot"),
                          ("fine-tuned", "diff_ft", "mlp_ft")]:
        x, y = -pnls[kd], -pnls[km]
        for alpha, tag in [(0.05, "95"), (0.01, "99")]:
            b = paired_month_bootstrap(x, y, months, alpha=alpha,
                                       seed=41 + int(alpha * 100))
            rows_b.append({"comparison": f"diffusion - MLP ({label})", "cvar": f"CVaR{tag}",
                           "diff": b["cvar_diff"], "ci_low": b["ci_low"],
                           "ci_high": b["ci_high"], "p": b["p"]})
    tab_b = pd.DataFrame(rows_b)
    print("\n=== Task B: diffusion vs MLP (diff = diffusion - MLP; negative = diffusion better) ===",
          flush=True)
    print(tab_b.to_string(index=False), flush=True)
    tab_b.to_csv(TAB / "tab_real_spx_diff_vs_mlp.csv", index=False)

    # Per-episode P&L, for reproducibility of both tasks.
    pnl_df = pd.DataFrame({"start": starts, **pnls})
    pnl_df.to_csv(Path(__file__).parent / "real_spx_pnls.csv", index=False)


if __name__ == "__main__":
    main()
