#!/usr/bin/env python3
"""
Stacking experiment v2: forecast next-5-day average realised variance.

Target: y5_t = (1/5) * sum_{i=1..5} 252 * r_{t+i}^2.
Train 2010-2019, out-of-sample 2020-2026 with annual refits.
Base learners: HAR, HAR-X (HAR + implied-vol block), GARCH(1,1)-t, LightGBM, LSTM.
Meta learner: non-negative simplex weights minimising QLIKE on OOF (2015-2019).

Outputs: experiments/stacking_v2_predictions.csv, paper/tables/tab_stacking.csv,
         paper/tables/tab_stacking_dm.csv, paper/figures/fig_rv_forecast.*
"""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from arch import arch_model
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EPS, FIG, TAB, build_dataset, dm_test, qlike  # noqa: E402

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(1)

HAR = ["log_rv_d", "log_rv_w", "log_rv_m"]
HARX = HAR + ["log_vix", "vix_slope_3m", "log_skew", "log_vvix"]
CORE = [
    "log_rv_d", "log_rv_w", "log_rv_m", "log_vix", "log_vix3m",
    "vix_slope_9d", "vix_slope_3m", "vix_slope_6m", "vix_curvature", "vix_ret_5",
    "log_vvix", "log_skew", "ret_spx", "ret_5", "ret_22", "drawdown",
    "ret_skew_22", "ret_kurt_22", "ust_3m", "ust_10y", "term_spread", "div_yield",
]
MODELS = ["har", "harx", "garch", "lgbm", "lstm", "vix"]


def add_target(data: pd.DataFrame) -> pd.DataFrame:
    rv = data["rv_ann"]
    data = data.copy()
    data["y5"] = sum(rv.shift(-i) for i in range(1, 6)) / 5.0
    data["log_y5"] = np.log(data["y5"] + EPS)
    return data


# ---------------------------------------------------------------------------
def fit_ridge(train, pred, feats):
    tr = train.dropna(subset=feats + ["log_y5"])
    sc = StandardScaler().fit(tr[feats])
    m = Ridge(alpha=10.0).fit(sc.transform(tr[feats]), tr["log_y5"])
    raw = m.predict(sc.transform(pred[feats].ffill().fillna(tr[feats].median())))
    return np.exp(np.clip(raw, -8.0, 2.0))


def fit_garch(train, pred):
    ret = train["ret_spx"].dropna().to_numpy() * 100.0
    res = arch_model(ret, vol="Garch", p=1, q=1, dist="t", mean="Constant").fit(
        disp="off", show_warning=False)
    om, al, be = (float(res.params[k]) for k in ["omega", "alpha[1]", "beta[1]"])
    sig2 = float(res.conditional_volatility[-1] ** 2)
    mu = float(res.params["mu"])
    eps = ret[-1] - mu
    out = []
    for r in pred["ret_spx"].ffill().to_numpy() * 100.0:
        sig2 = om + al * eps ** 2 + be * sig2
        out.append(sig2 / 10000.0 * 252.0)
        eps = r - mu
    return np.clip(np.array(out), 1e-5, 5.0)


def fit_lgbm(train, pred):
    tr = train.dropna(subset=["log_y5"])
    m = lgb.LGBMRegressor(
        objective="regression", n_estimators=600, learning_rate=0.03,
        num_leaves=31, min_child_samples=20, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=1.0, random_state=42, n_jobs=1, verbosity=-1,
    )
    m.fit(tr[CORE], tr["log_y5"])
    raw = m.predict(pred[CORE])
    return np.exp(np.clip(raw, -8.0, 2.0))


class LSTMNet(nn.Module):
    def __init__(self, n_in, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, 1, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def fit_lstm(train, pred, seq_len=22, epochs=50, seed=42):
    torch.manual_seed(seed)
    full = pd.concat([train, pred], ignore_index=True)
    full[CORE] = full[CORE].ffill()
    full[CORE] = full[CORE].fillna(train[CORE].median())
    split = len(train)
    x = full[CORE].to_numpy(np.float32)
    y = full["log_y5"].to_numpy(np.float32)
    xs, ys, idx = [], [], []
    for i in range(seq_len - 1, len(full)):
        xs.append(x[i - seq_len + 1:i + 1]); ys.append(y[i]); idx.append(i)
    xs = np.stack(xs); ys = np.array(ys); idx = np.array(idx)
    tr_m = idx < split
    te_m = idx >= split
    if tr_m.sum() < 100 or te_m.sum() == 0:
        return np.full(len(pred), np.nan)
    sc = StandardScaler().fit(xs[tr_m].reshape(-1, x.shape[1]))
    xs = sc.transform(xs.reshape(-1, x.shape[1])).reshape(xs.shape)
    mu, sd = ys[tr_m].mean(), ys[tr_m].std() + 1e-8
    yz = (ys - mu) / sd
    n_tr = int(tr_m.sum()); val_n = max(50, int(0.15 * n_tr))
    tr_i = np.where(tr_m)[0][:-val_n]; va_i = np.where(tr_m)[0][-val_n:]
    net = LSTMNet(x.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = nn.MSELoss()
    best, state, patience = np.inf, None, 0
    for _ in range(epochs):
        net.train()
        perm = np.random.permutation(tr_i)
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            opt.zero_grad()
            loss = lossf(net(torch.tensor(xs[b])), torch.tensor(yz[b]))
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            v = lossf(net(torch.tensor(xs[va_i])), torch.tensor(yz[va_i])).item()
        if v < best - 1e-5:
            best, state, patience = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 8:
                break
    if state:
        net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        raw = net(torch.tensor(xs[te_m])).numpy() * sd + mu
    return np.exp(np.clip(raw, -8.0, 2.0))


# ---------------------------------------------------------------------------
def predict_year(train, pred):
    return {
        "har": fit_ridge(train, pred, HAR),
        "harx": fit_ridge(train, pred, HARX),
        "garch": fit_garch(train, pred),
        "lgbm": fit_lgbm(train, pred),
        "lstm": fit_lstm(train, pred),
        "vix": np.clip(pred["vix_iv"].to_numpy(), 1e-5, 5.0),
    }


def meta_weights(oof: pd.DataFrame, models):
    """Simplex weights minimising QLIKE on OOF predictions."""
    y = oof["y5"].to_numpy()
    P = oof[[f"p_{m}" for m in models]].to_numpy()

    def obj(w):
        blend = np.clip(P @ w, 1e-6, None)
        return np.nanmean(qlike(y, blend))

    n = len(models)
    res = minimize(obj, np.ones(n) / n, method="SLSQP",
                   bounds=[(0, 1)] * n,
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                   options={"maxiter": 200, "ftol": 1e-10})
    return res.x, res.fun


def main():
    t0 = time.time()
    data = add_target(build_dataset(False)).dropna(subset=["log_y5"]).reset_index(drop=True)

    # ---- OOF 2015-2019 ----
    oof_rows = []
    for year in range(2015, 2020):
        tr = data[data["date"] < f"{year}-01-01"].iloc[:-5]
        va = data[data["date"].dt.year == year].reset_index(drop=True)
        preds = predict_year(tr, va)
        row = {"date": va["date"], "y5": va["y5"]}
        for k, v in preds.items():
            row[f"p_{k}"] = v
        oof_rows.append(pd.DataFrame(row))
        print(f"OOF {year}: n={len(va)}", flush=True)
    oof = pd.concat(oof_rows, ignore_index=True).dropna()
    w, oof_q = meta_weights(oof, MODELS)
    print("meta weights:", dict(zip(MODELS, np.round(w, 3))), "OOF QLIKE", round(oof_q, 4), flush=True)

    # ---- annual refit 2020-2026 ----
    rows = []
    for year in range(2020, 2027):
        tr = data[data["date"] < f"{year}-01-01"]
        te = data[data["date"].dt.year == year].reset_index(drop=True)
        if len(te) == 0:
            continue
        preds = predict_year(tr, te)
        row = {"date": te["date"], "y5": te["y5"], "vix_iv": te["vix_iv"]}
        for k, v in preds.items():
            row[f"p_{k}"] = v
        rows.append(pd.DataFrame(row))
        print(f"test {year}: n={len(te)}", flush=True)
    test = pd.concat(rows, ignore_index=True).dropna()
    test["p_stack"] = np.clip(test[[f"p_{m}" for m in MODELS]].to_numpy() @ w, 1e-6, None)
    test["p_eq"] = np.clip(test[[f"p_{m}" for m in MODELS]].mean(axis=1), 1e-6, None)
    test.to_csv(Path(__file__).parent / "stacking_v2_predictions.csv", index=False)
    oof.to_csv(Path(__file__).parent / "stacking_v2_oof.csv", index=False)

    # ---- evaluation ----
    y = test["y5"].to_numpy()
    rows = []
    for k in MODELS + ["stack", "eq"]:
        p = test[f"p_{k}"].to_numpy()
        ql = qlike(y, p)
        rows.append({
            "model": k,
            "qlike": float(np.nanmean(ql)),
            "qlike_median": float(np.nanmedian(ql)),
            "rmse_log": float(np.sqrt(np.nanmean((np.log(p) - np.log(y + EPS)) ** 2))),
            "mae_log": float(np.nanmean(np.abs(np.log(p) - np.log(y + EPS)))),
            "n": int(np.isfinite(ql).sum()),
        })
    res = pd.DataFrame(rows).sort_values("qlike")
    print(res.to_string(index=False), flush=True)

    ql = {k: qlike(y, test[f"p_{k}"].to_numpy()) for k in MODELS + ["stack", "eq"]}
    dm_rows = []
    for k in ["har", "harx", "garch", "lgbm", "lstm", "stack", "eq"]:
        for base in ["vix", "har"]:
            d = dm_test(ql[k], ql[base])
            dm_rows.append({"model": k, "vs": base, **d})
    dm = pd.DataFrame(dm_rows)
    print(dm.to_string(index=False), flush=True)

    res.to_csv(TAB / "tab_stacking.csv", index=False)
    dm.to_csv(TAB / "tab_stacking_dm.csv", index=False)
    pd.DataFrame({"model": MODELS, "weight": w}).to_csv(TAB / "tab_stacking_weights.csv", index=False)

    # ---- figures ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9})
    d = test.set_index("date")
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.plot(d.index, np.sqrt(d["y5"]), color="0.25", lw=0.7, label="Realised volatility (5-day)")
    ax.plot(d.index, np.sqrt(d["p_stack"]), color="tab:blue", lw=0.8, label="Stacked forecast")
    ax.plot(d.index, np.sqrt(d["p_vix"]), color="tab:red", lw=0.6, alpha=0.7, label="VIX implied")
    ax.set_ylabel("Annualised volatility")
    ax.legend(frameon=False, ncol=3, fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_rv_forecast.pdf")
    fig.savefig(FIG / "fig_rv_forecast.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    ax.bar(res["model"], res["qlike"], color="0.45")
    ax.set_ylabel("QLIKE")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_qlike_bar.pdf")
    fig.savefig(FIG / "fig_qlike_bar.png", dpi=200)
    plt.close(fig)
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
