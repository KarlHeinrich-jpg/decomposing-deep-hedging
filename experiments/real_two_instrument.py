#!/usr/bin/env python3
"""
Two-instrument real-data hedging: short 30-day ATM call, hedged with the
underlying and a 60-day ATM call. Compares delta (underlying only) with a
delta-vega hedge and, if promising, provides the episode panel for learned
policies.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, TAB  # noqa: E402
from sim import bs_price_delta_gamma_vega  # noqa: E402

COST = 2e-4


def load_spy():
    frames = []
    for year in range(2010, 2024):
        p = ROOT / "data" / "processed" / "spy_option_chain" / f"spy_chain_{year}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p))
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]); df["exp"] = pd.to_datetime(df["exp"])
    return df.rename(columns={"K": "strike"})


def pick_contract(chain, date, S, lo, hi):
    d = chain[chain["date"] == date]
    cand = d[(d["cp"] == "c") & (d["dte"].between(lo, hi))]
    if cand.empty:
        return None
    exp = cand.iloc[(cand["dte"] - (lo + hi) / 2).abs().argmin()]["exp"]
    e = d[(d["exp"] == exp) & (d["cp"] == "c")]
    row = e.iloc[(e["strike"] - S).abs().argmin()]
    return {"exp": exp, "K": float(row["strike"])}


def price_row(chain, date, exp, K, carry):
    d = chain[(chain["date"] == date) & (chain["exp"] == exp) & (chain["cp"] == "c")]
    if d.empty:
        # nearest strike on the same expiry
        d = chain[(chain["date"] == date) & (chain["exp"] == exp) & (chain["cp"] == "c")]
    if d.empty:
        return carry
    d = d.assign(dist=(d["strike"] - K).abs())
    row = d[d["dist"] == d["dist"].min()].iloc[0]
    return {"mid": float(row["mid"]), "iv": float(row["iv"]) if np.isfinite(row["iv"]) else carry["iv"] if carry else np.nan,
            "S": float(row["S"])}


def main():
    panel = pd.read_parquet(ROOT / "data" / "processed" / "daily_panel.parquet").sort_values("date")
    panel = panel[(panel["date"] >= "2020-01-01") & (panel["date"] <= "2023-12-31")]
    chain = load_spy()
    chain = chain[(chain["date"] >= "2020-01-01") & (chain["date"] <= "2024-03-31")]
    by_date = {d: g for d, g in chain.groupby("date")}
    panel["ym"] = panel["date"].dt.to_period("M")
    starts = panel.groupby("ym")["date"].min().tolist()

    res_delta, res_dv, rows = [], [], []
    for ms in starts:
        d0 = by_date.get(ms)
        if d0 is None or d0.empty:
            continue
        S0 = float(d0["S"].iloc[0])
        L = pick_contract(chain, ms, S0, 25, 45)
        H = pick_contract(chain, ms, S0, 50, 80)
        if L is None or H is None:
            continue
        days = panel[(panel["date"] >= ms) & (panel["date"] <= L["exp"])]["date"].tolist()
        if len(days) < 10:
            continue
        pnl_d, pnl_v = 0.0, 0.0
        prev_hs_d, prev_hs_v, prev_hh_v = 0.0, 0.0, 0.0
        carryL, carryH = None, None
        ok = True
        for i in range(len(days) - 1):
            t, tn = days[i], days[i + 1]
            rl = price_row(chain, t, L["exp"], L["K"], carryL)
            rh = price_row(chain, t, H["exp"], H["K"], carryH)
            rln = price_row(chain, tn, L["exp"], L["K"], rl)
            rhn = price_row(chain, tn, H["exp"], H["K"], rh)
            if rl is None or rh is None or rln is None or rhn is None:
                ok = False; break
            carryL, carryH = rl, rh
            S, Sn = rl["S"], rln["S"]
            tauL = max((L["exp"] - t).days / 365.0, 1 / 365.0)
            tauH = max((H["exp"] - t).days / 365.0, 1 / 365.0)
            _, dL, gL, vL = bs_price_delta_gamma_vega(np.array([S]), L["K"], np.array([tauL]),
                                                     0.02, 0.015, np.array([rl["iv"]]))
            _, dH, gH, vH = bs_price_delta_gamma_vega(np.array([S]), H["K"], np.array([tauH]),
                                                     0.02, 0.015, np.array([rh["iv"]]))
            dL, vL, dH, vH = float(dL[0]), float(vL[0]), float(dH[0]), float(vH[0])
            # delta hedge
            hs_d = dL
            pnl_d += -(rln["mid"] - rl["mid"]) + hs_d * (Sn - S) \
                - COST * abs(hs_d - prev_hs_d) * S
            prev_hs_d = hs_d
            # delta-vega hedge (short liability: need +vega from a long H)
            hh = vL / max(vH, 1e-6)
            hs = dL - hh * dH
            hs = float(np.clip(hs, -2, 2)); hh = float(np.clip(hh, -2, 2))
            pnl_v += -(rln["mid"] - rl["mid"]) + hs * (Sn - S) + hh * (rhn["mid"] - rh["mid"]) \
                - COST * (abs(hs - prev_hs_v) * S + abs(hh - prev_hh_v) * rh["mid"])
            prev_hs_v, prev_hh_v = hs, hh
        if not ok:
            continue
        pnl_d -= max(float(rln["S"]) - L["K"], 0.0)
        pnl_v -= max(float(rln["S"]) - L["K"], 0.0)
        res_delta.append(pnl_d); res_dv.append(pnl_v)
        rows.append({"start": ms, "L_K": L["K"], "H_K": H["K"], "pnl_delta": pnl_d, "pnl_dv": pnl_v})

    df = pd.DataFrame(rows)
    print(f"{len(df)} episodes", flush=True)
    out = []
    for name, pnl in [("delta", np.array(res_delta)), ("delta_vega", np.array(res_dv))]:
        loss = -pnl
        q95, q99 = np.quantile(loss, 0.95), np.quantile(loss, 0.99)
        out.append({"policy": name, "n": len(pnl), "mean": pnl.mean(), "std": pnl.std(),
                    "cvar95": loss[loss >= q95].mean(), "cvar99": loss[loss >= q99].mean()})
    res = pd.DataFrame(out)
    print(res.to_string(index=False), flush=True)
    res.to_csv(TAB / "tab_two_instrument.csv", index=False)
    df.to_csv(Path(__file__).parent / "two_instrument_episodes.csv", index=False)

    # bootstrap CVaR difference
    base = -np.array(res_delta); x = -np.array(res_dv)
    rng = np.random.default_rng(11)
    diffs = []
    for _ in range(2000):
        idx = rng.integers(0, len(base), len(base))
        def cv(a):
            k = max(1, int(0.05 * len(a)))
            return np.sort(a)[-k:].mean()
        diffs.append(cv(x[idx]) - cv(base[idx]))
    diffs = np.array(diffs)
    print("delta_vega vs delta CVaR95 diff", x.mean() - base.mean(),
          "CI", np.quantile(diffs, 0.025), np.quantile(diffs, 0.975),
          "p", 2 * min((diffs >= 0).mean(), (diffs <= 0).mean()))


if __name__ == "__main__":
    main()
