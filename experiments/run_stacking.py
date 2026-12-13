#!/usr/bin/env python3
"""
Stacking experiment: next-day realised-variance forecasting.

Train 2010-2019, out-of-sample 2020-2026.
Base learners: HAR-RV, GARCH(1,1)-t, LightGBM, LSTM.
Meta learner: non-negative linear stacking (OOF, expanding folds).
Benchmarks: VIX implied variance.

Outputs: experiments/stacking_predictions.csv, paper/tables/tab_stacking.csv,
         paper/figures/fig_rv_forecast.pdf, fig_qlike_bar.pdf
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
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EPS, FIG, TAB, build_dataset, dm_test, qlike  # noqa: E402

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(1)

CORE = [
    "log_rv_d", "log_rv_w", "log_rv_m", "log_vix", "log_vix3m",
    "vix_slope_9d", "vix_slope_3m", "vix_slope_6m", "vix_curvature", "vix_ret_5",
    "log_vvix", "log_skew", "ret_spx", "ret_5", "ret_22", "drawdown",
    "ret_skew_22", "ret_kurt_22", "ust_3m", "ust_10y", "term_spread", "div_yield",
]
HAR = ["log_rv_d", "log_rv_w", "log_rv_m"]


# ---------------------------------------------------------------------------
# base learners
# ---------------------------------------------------------------------------
def fit_har(train: pd.DataFrame, pred: pd.DataFrame) -> np.ndarray:
    tr = train.dropna(subset=HAR + ["log_rv_next"])
    m = LinearRegression().fit(tr[HAR], tr["log_rv_next"])
    return m.predict(pred[HAR])


def fit_garch(train: pd.DataFrame, pred: pd.DataFrame) -> np.ndarray:
    ret = train["ret_spx"].dropna().to_numpy() * 100.0
    am = arch_model(ret, vol="Garch", p=1, q=1, dist="t", mean="Constant")
    res = am.fit(disp="off", show_warning=False)
    omega = float(res.params["omega"])
    alpha = float(res.params["alpha[1]"])
    beta = float(res.params["beta[1]"])
    # last conditional variance and residual from the training sample
    sig2 = float(res.conditional_volatility[-1] ** 2)
    resid = ret[-1] - float(res.params["mu"])
    out = []
    for r in pred["ret_spx"].to_numpy() * 100.0:
        sig2 = omega + alpha * resid ** 2 + beta * sig2
        out.append(sig2 / 10000.0 * 252.0)  # annualised variance
        resid = r - float(res.params["mu"])
    return np.log(np.clip(np.array(out), 1e-10, None))


def fit_lgbm(train: pd.DataFrame, pred: pd.DataFrame) -> np.ndarray:
    tr = train.dropna(subset=["log_rv_next"])
    model = lgb.LGBMRegressor(
        objective="regression", n_estimators=700, learning_rate=0.03,
        num_leaves=31, min_child_samples=20, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=1.0, random_state=42, n_jobs=1,
        verbosity=-1,
    )
    model.fit(tr[CORE], tr["log_rv_next"])
    return model.predict(pred[CORE])


class LSTMNet(nn.Module):
    def __init__(self, n_in: int, hidden: int = 32, layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, layers, batch_first=True, dropout=0.0)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def _sequences(df: pd.DataFrame, seq_len: int):
    x = df[CORE].to_numpy(dtype=np.float32)
    y = df["log_rv_next"].to_numpy(dtype=np.float32)
    xs, ys, idx = [], [], []
    for i in range(seq_len - 1, len(df)):
        xs.append(x[i - seq_len + 1:i + 1])
        ys.append(y[i])
        idx.append(i)
    return np.stack(xs), np.array(ys, dtype=np.float32), np.array(idx)


def fit_lstm(train: pd.DataFrame, pred: pd.DataFrame, seq_len: int = 22,
             epochs: int = 60, seed: int = 42) -> np.ndarray:
    torch.manual_seed(seed)
    full = pd.concat([train, pred], axis=0).reset_index(drop=True)
    full[CORE] = full[CORE].ffill()
    med = train[CORE].median()
    full[CORE] = full[CORE].fillna(med)
    split = len(train)
    xs, ys, idx = _sequences(full, seq_len)
    tr_mask = idx < split
    te_mask = idx >= split
    if tr_mask.sum() < 100 or te_mask.sum() == 0:
        return np.full(len(pred), np.nan)

    scaler = StandardScaler().fit(xs[tr_mask].reshape(-1, xs.shape[-1]))
    xs = scaler.transform(xs.reshape(-1, xs.shape[-1])).reshape(xs.shape)
    y_mean, y_std = ys[tr_mask].mean(), ys[tr_mask].std() + 1e-8
    yz = (ys - y_mean) / y_std

    # time-ordered validation tail
    n_tr = int(tr_mask.sum())
    val_n = max(50, int(0.15 * n_tr))
    tr_idx = np.where(tr_mask)[0][:-val_n]
    va_idx = np.where(tr_mask)[0][-val_n:]

    net = LSTMNet(xs.shape[-1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    best, best_state, patience = np.inf, None, 0
    for ep in range(epochs):
        net.train()
        perm = np.random.permutation(tr_idx)
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            xb = torch.tensor(xs[b])
            yb = torch.tensor(yz[b])
            opt.zero_grad()
            loss = loss_fn(net(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            val = loss_fn(net(torch.tensor(xs[va_idx])), torch.tensor(yz[va_idx])).item()
        if val < best - 1e-5:
            best, best_state, patience = val, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 8:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred_te = net(torch.tensor(xs[te_mask])).numpy() * y_std + y_mean
    return pred_te


# ---------------------------------------------------------------------------
# stacking
# ---------------------------------------------------------------------------
def oof_predictions(data: pd.DataFrame, val_years, embargo: int = 5):
    rows = []
    for year in val_years:
        tr = data[data["date"] < f"{year}-01-01"].iloc[:-embargo]
        va = data[data["date"].dt.year == year]
        if len(va) == 0:
            continue
        preds = {
            "har": fit_har(tr, va),
            "garch": fit_garch(tr, va),
            "lgbm": fit_lgbm(tr, va),
            "lstm": fit_lstm(tr, va),
        }
        for k, v in preds.items():
            rows.append(pd.DataFrame({"date": va["date"].to_numpy(), "model": k, "pred": v}))
        print(f"  OOF {year}: n={len(va)}", flush=True)
    return pd.concat(rows, ignore_index=True)


def main():
    t0 = time.time()
    data = build_dataset(extended=False)
    data = data.dropna(subset=["log_rv_next"]).reset_index(drop=True)
    train = data[data["date"] <= "2019-12-31"].reset_index(drop=True)
    test = data[data["date"] >= "2020-01-01"].reset_index(drop=True)
    print(f"train {len(train)} test {len(test)}", flush=True)

    # ---- OOF and meta weights ----
    print("OOF stacking ...", flush=True)
    oof = oof_predictions(data, [2015, 2016, 2017, 2018, 2019])
    oof_wide = oof.pivot(index="date", columns="model", values="pred")
    meta_y = data.set_index("date")["log_rv_next"].reindex(oof_wide.index)
    mask = meta_y.notna() & oof_wide.notna().all(axis=1)
    meta = LinearRegression(positive=True, fit_intercept=True)
    meta.fit(oof_wide[mask], meta_y[mask])
    print("meta weights:", dict(zip(oof_wide.columns, np.round(meta.coef_, 3))),
          "intercept", round(float(meta.intercept_), 3), flush=True)

    # ---- final base models on full train ----
    print("final base models ...", flush=True)
    preds = {
        "har": fit_har(train, test),
        "garch": fit_garch(train, test),
        "lgbm": fit_lgbm(train, test),
        "lstm": fit_lstm(train, test),
        "vix": np.log(np.clip(test["vix_iv"].to_numpy(), 1e-10, None)),
    }
    for k, v in preds.items():
        test[f"pred_{k}"] = v
    X = test[[f"pred_{k}" for k in oof_wide.columns]].to_numpy()
    test["pred_stack"] = meta.predict(X)
    test.to_csv(Path(__file__).parent / "stacking_predictions.csv", index=False)

    # ---- evaluation ----
    y = test["rv_next"].to_numpy()
    rows = []
    for k in ["vix", "har", "garch", "lgbm", "lstm", "stack"]:
        p = np.exp(test[f"pred_{k}"].to_numpy())
        ql = qlike(y, p)
        rows.append({
            "model": k,
            "qlike": float(np.nanmean(ql)),
            "rmse_log": float(np.sqrt(np.nanmean((test[f"pred_{k}"] - test["log_rv_next"]) ** 2))),
            "mae_log": float(np.nanmean(np.abs(test[f"pred_{k}"] - test["log_rv_next"]))),
            "n": int(np.isfinite(ql).sum()),
        })
    res = pd.DataFrame(rows).sort_values("qlike")
    print(res.to_string(index=False), flush=True)

    # DM tests vs HAR and vs VIX
    ql = {k: qlike(y, np.exp(test[f"pred_{k}"].to_numpy()))
          for k in ["vix", "har", "garch", "lgbm", "lstm", "stack"]}
    dm_rows = []
    for k in ["garch", "lgbm", "lstm", "stack"]:
        for base in ["har", "vix"]:
            d = dm_test(ql[k], ql[base])
            dm_rows.append({"model": k, "vs": base, **d})
    dm = pd.DataFrame(dm_rows)
    print(dm.to_string(index=False), flush=True)

    res.to_csv(TAB / "tab_stacking.csv", index=False)
    dm.to_csv(TAB / "tab_stacking_dm.csv", index=False)

    # ---- figures ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9,
    })
    d = test.set_index("date")
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.plot(d.index, np.sqrt(d["rv_next"]), color="0.25", lw=0.7, label="Realised volatility")
    ax.plot(d.index, np.sqrt(np.exp(d["pred_stack"])), color="tab:blue", lw=0.8, label="Stacked forecast")
    ax.plot(d.index, np.sqrt(d["vix_iv"]), color="tab:red", lw=0.6, alpha=0.7, label="VIX implied")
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
