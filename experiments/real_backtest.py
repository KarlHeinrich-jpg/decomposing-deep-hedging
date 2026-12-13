#!/usr/bin/env python3
"""
Real-data out-of-sample hedging backtest.

Monthly short ATM call episodes built from SPY chains (2010-2023) and
SPX chains (2024-2025). Policies trained in the calibrated simulator are
applied zero-shot; a delta and a delta-gamma benchmark are included.

Outputs:
  experiments/real_backtest_episodes.csv
  paper/tables/tab_real_spy.csv
  paper/tables/tab_real_spx.csv
  paper/figures/fig_real_pnl.pdf
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIG, ROOT, TAB  # noqa: E402
from sim import bs_price_delta_gamma_vega  # noqa: E402
from run_sim_hedging import DiffusionActor, MLPPolicy, H, P  # noqa: E402

torch.set_num_threads(1)
COST = 2e-4


def load_models(suffix=""):
    models = {}
    mlp_path = Path(__file__).parent / f"mlp_policy{suffix}.pt"
    diff_path = Path(__file__).parent / f"diffusion_policy{suffix}.pt"
    if mlp_path.exists():
        m = MLPPolicy(11)
        m.load_state_dict(torch.load(mlp_path, map_location="cpu"))
        m.eval()
        models["mlp_cvar"] = m
    if diff_path.exists():
        d = DiffusionActor(11, K_steps=10)
        d.load_state_dict(torch.load(diff_path, map_location="cpu"))
        d.eval()
        models["diffusion_cvar"] = d
    for algo in ["sac", "td3"]:
        p = Path(__file__).parent / f"{algo}_policy.zip"
        if p.exists():
            try:
                if algo == "sac":
                    from stable_baselines3 import SAC
                    models[algo] = SAC.load(str(p))
                else:
                    from stable_baselines3 import TD3
                    models[algo] = TD3.load(str(p))
            except Exception as exc:
                print(f"could not load {algo}: {exc}")
    return models


def load_chain(market):
    if market == "SPY":
        frames = []
        for year in range(2010, 2024):
            p = ROOT / "data" / "processed" / "spy_option_chain" / f"spy_chain_{year}.parquet"
            if p.exists():
                frames.append(pd.read_parquet(p))
        df = pd.concat(frames, ignore_index=True)
        df["date"] = pd.to_datetime(df["date"])
        df["exp"] = pd.to_datetime(df["exp"])
        df = df.rename(columns={"K": "strike"})
        return df
    frames = []
    for year in [2024, 2025]:
        p = ROOT / "data" / "processed" / "spx_option_chain" / f"spx_chain_{year}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p))
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df["exp"] = pd.to_datetime(df["exp"])
    df = df.rename(columns={"K": "strike", "iv_use": "iv"})
    return df


def build_episodes(chain, panel, stack, start, end, market):
    panel = panel[(panel["date"] >= start) & (panel["date"] <= end)].copy()
    panel = panel.sort_values("date")
    price_col = "spy_close" if market == "SPY" else "spx_close"
    panel = panel.dropna(subset=[price_col])
    chain = chain[(chain["date"] >= start) & (chain["date"] <= end)]
    by_date = {d: g for d, g in chain.groupby("date")}
    # first trading day of each month
    panel["ym"] = panel["date"].dt.to_period("M")
    starts = panel.groupby("ym")["date"].min().tolist()
    episodes = []
    for ms in starts:
        d0 = by_date.get(ms)
        if d0 is None or d0.empty:
            continue
        cand = d0[(d0["cp"] == "c") & (d0["dte"].between(25, 45))]
        if cand.empty:
            continue
        exp = cand.iloc[(cand["dte"] - 30).abs().argmin()]["exp"]
        e0 = d0[(d0["exp"] == exp) & (d0["cp"] == "c")]
        if e0.empty:
            continue
        S0 = float(panel.loc[panel["date"] == ms, price_col].iloc[0])
        K = float(e0.iloc[(e0["strike"] - S0).abs().argmin()]["strike"])
        days = panel[(panel["date"] >= ms) & (panel["date"] <= exp)]["date"].tolist()
        if len(days) < 5:
            continue
        episodes.append({"start": ms, "exp": exp, "K": K, "days": days,
                         "S0": S0, "market": market})
    return episodes


def episode_states(ep, chain, panel, stack, market):
    price_col = "spy_close" if market == "SPY" else "spx_close"
    sub = chain[(chain["exp"] == ep["exp"]) & (chain["cp"] == "c")]
    by_date = {d: g for d, g in sub.groupby("date")}
    rows = []
    last_row = None
    prev_greeks = None
    for date in ep["days"]:
        d = by_date.get(date)
        if d is not None and not d.empty:
            d = d.assign(dist=(d["strike"] - ep["K"]).abs())
            d = d[d["dist"] == d["dist"].min()]
        if d is not None and not d.empty:
            last_row = d.iloc[0]
        row = last_row
        s = panel.loc[panel["date"] == date, price_col]
        S = float(s.iloc[0]) if len(s) else (float(row["S"]) if row is not None else np.nan)
        if not np.isfinite(S) or S <= 0:
            continue
        tau = max((ep["exp"] - date).days / 365.0, 1 / 365.0)
        iv = float(row["iv"]) if row is not None and np.isfinite(row.get("iv", np.nan)) else np.nan
        if not np.isfinite(iv):
            vix = panel.loc[panel["date"] == date, "vix_close"]
            iv = float(vix.iloc[0]) / 100.0 if len(vix) else 0.2
        rows.append({"date": date, "S": S, "tau": tau, "iv": iv})
    if len(rows) < 3:
        return None
    df = pd.DataFrame(rows)
    # stacked RV forecast and VRP
    st = stack[["date", "p_stack"]].rename(columns={"p_stack": "rv_hat"})
    df = df.merge(st, on="date", how="left")
    df["rv_hat"] = df["rv_hat"].fillna(df["iv"] ** 2)
    df["vrp"] = df["iv"] ** 2 - df["rv_hat"]
    vix = panel[["date", "vix_close", "jump_share"]]
    df = df.merge(vix, on="date", how="left")
    df["vix"] = df["vix_close"].ffill() / 100.0
    js = df["jump_share"].ffill().fillna(0.0)
    mean_js = max(float(js.mean()), 1e-6)
    df["lam_ann"] = (6.0 * (js / mean_js).clip(0.3, 2.5)).fillna(6.0)
    return df


def run_episode(df, ep, policy, panel, market):
    K = ep["K"]
    prev_h = 0.0
    total = 0.0
    turn = 0.0
    for i in range(len(df) - 1):
        S = float(df["S"].iloc[i])
        tau = float(df["tau"].iloc[i])
        iv = float(df["iv"].iloc[i])
        rv_hat = float(df["rv_hat"].iloc[i])
        lam_ann = float(df["lam_ann"].iloc[i])
        _, delta, gamma, vega = bs_price_delta_gamma_vega(
            np.array([S]), K, np.array([tau]), P.r, P.q, np.array([iv]))
        delta, gamma, vega = float(delta[0]), float(gamma[0]), float(vega[0])
        state = np.array([np.log(S / K), tau, iv, delta, gamma * S, vega / S,
                          prev_h, rv_hat, H, lam_ann, iv ** 2 - rv_hat])
        h = float(np.clip(policy(state, delta, gamma, S, K), 0.0, 1.5))
        S_next = float(df["S"].iloc[i + 1])
        total += h * (S_next - S) - COST * abs(h - prev_h) * S
        turn += abs(h - prev_h)
        prev_h = h
    payoff = max(float(df["S"].iloc[-1]) - K, 0.0)
    total -= payoff
    return total, turn


def make_policy(name, models):
    if name == "delta":
        return lambda s, d, g, S, K: d
    if name == "delta_gamma":
        return lambda s, d, g, S, K: d + g * (S - K)
    if name in ("mlp_cvar", "diffusion_cvar"):
        m = models[name]
        def pol(s, d, g, S, K, m=m):
            with torch.no_grad():
                return float(m(torch.tensor(s[None, :], dtype=torch.float32)).item())
        return pol
    if name in ("sac", "td3"):
        m = models[name]
        return lambda s, d, g, S, K: float(np.clip(d + m.predict(s.astype(np.float32), deterministic=True)[0][0], 0.0, 1.5))
    raise ValueError(name)


def eval_market(market, chain, panel, stack, models):
    if market == "SPY":
        eps = build_episodes(chain, panel, stack, "2010-01-01", "2023-12-31", market)
        test_eps = [e for e in eps if e["start"] >= pd.Timestamp("2020-01-01")]
    else:
        eps = build_episodes(chain, panel, stack, "2024-06-01", "2025-03-31", market)
        test_eps = eps
    print(f"{market}: {len(test_eps)} test episodes", flush=True)
    names = ["delta", "delta_gamma"] + [m for m in ["mlp_cvar", "diffusion_cvar", "sac", "td3"] if m in models]
    rows = []
    for name in names:
        pol = make_policy(name, models)
        pnls, turns = [], []
        for ep in test_eps:
            df = episode_states(ep, chain, panel, stack, market)
            if df is None or len(df) < 5:
                continue
            pnl, turn = run_episode(df, ep, pol, panel, market)
            pnls.append(pnl); turns.append(turn)
        pnls = np.array(pnls); turns = np.array(turns)
        pd.DataFrame({"policy": name, "episode": np.arange(len(pnls)), "pnl": pnls}).to_csv(
            Path(__file__).parent / f"real_pnls_{market}_{name}.csv", index=False)
        loss = -pnls
        q95 = np.quantile(loss, 0.95) if len(loss) else np.nan
        q99 = np.quantile(loss, 0.99) if len(loss) else np.nan
        rows.append({
            "policy": name, "n": len(pnls),
            "mean_pnl": float(pnls.mean()), "std_pnl": float(pnls.std()),
            "cvar95": float(loss[loss >= q95].mean()) if len(loss) else np.nan,
            "cvar99": float(loss[loss >= q99].mean()) if len(loss) else np.nan,
            "rmse": float(np.sqrt(np.mean(pnls ** 2))),
            "turnover": float(turns.mean()),
        })
        print(name, rows[-1], flush=True)
    return pd.DataFrame(rows)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    panel = pd.read_parquet(ROOT / "data" / "processed" / "daily_panel.parquet")
    stack = pd.read_csv(Path(__file__).parent / "stacking_v2_predictions.csv", parse_dates=["date"])
    models = load_models(args.suffix)
    print("loaded models:", list(models.keys()), flush=True)

    spy = load_chain("SPY")
    res_spy = eval_market("SPY", spy, panel, stack, models)
    res_spy.to_csv(TAB / "tab_real_spy.csv", index=False)
    res_spy.to_csv(Path(__file__).parent / "real_backtest_spy.csv", index=False)

    spx = load_chain("SPX")
    res_spx = eval_market("SPX", spx, panel, stack, models)
    res_spx.to_csv(TAB / "tab_real_spx.csv", index=False)
    res_spx.to_csv(Path(__file__).parent / "real_backtest_spx.csv", index=False)

    # figure: CVaR comparison
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9})
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for j, (name, r) in enumerate([("SPY 2020-2023", res_spy), ("SPX 2024-2025", res_spx)]):
        ax[j].bar(r["policy"], r["cvar95"], color="0.45")
        ax[j].set_title(name, fontsize=9)
        ax[j].set_ylabel("CVaR 95%")
        ax[j].tick_params(axis="x", rotation=25, labelsize=7)
        ax[j].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_real_pnl.pdf")
    fig.savefig(FIG / "fig_real_pnl.png", dpi=200)
    plt.close(fig)
    print("saved real backtest outputs")


if __name__ == "__main__":
    main()
