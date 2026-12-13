#!/usr/bin/env python3
"""
Value-at-risk and expected-shortfall backtest.

Models (annual refit, out-of-sample 2020-2026):
  - Historical simulation (rolling 250 days)
  - GARCH(1,1)-t
  - Quantile LightGBM
  - Average of GARCH-t and quantile LightGBM

Outputs: experiments/var_es_predictions.csv, paper/tables/tab_var_es.csv
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import lightgbm as lgb
import numpy as np
import pandas as pd
from arch import arch_model
from scipy.stats import t as tdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TAB, build_dataset, kupiec_pof, christoffersen_ind  # noqa: E402

CORE = [
    "log_rv_d", "log_rv_w", "log_rv_m", "log_vix", "log_vix3m",
    "vix_slope_9d", "vix_slope_3m", "vix_slope_6m", "vix_curvature", "vix_ret_5",
    "log_vvix", "log_skew", "ret_spx", "ret_5", "ret_22", "drawdown",
    "ret_skew_22", "ret_kurt_22", "ust_3m", "ust_10y", "term_spread", "div_yield",
]


def garch_var_es(ret_train, ret_test, alpha):
    ret = ret_train.dropna().to_numpy() * 100.0
    res = arch_model(ret, vol="Garch", p=1, q=1, dist="t", mean="Constant").fit(
        disp="off", show_warning=False)
    om, al, be = (float(res.params[k]) for k in ["omega", "alpha[1]", "beta[1]"])
    nu = float(res.params["nu"])
    mu = float(res.params["mu"])
    sig2 = float(res.conditional_volatility[-1] ** 2)
    eps = ret[-1] - mu
    var, es = [], []
    for r in ret_test.to_numpy() * 100.0:
        sig2 = om + al * eps ** 2 + be * sig2
        sig = np.sqrt(sig2)
        q = tdist.ppf(alpha, nu)
        var.append(-(mu + sig * q) / 100.0)
        # ES of a Student-t
        pdf = tdist.pdf(q, nu)
        es_t = (-mu + sig * (pdf / alpha) * ((nu + q ** 2) / (nu - 1))) / 100.0
        es.append(es_t)
        eps = r - mu
    return np.array(var), np.array(es)


def qlgbm_var(ret_train, X_train, X_test, alpha):
    m = lgb.LGBMRegressor(
        objective="quantile", alpha=alpha, n_estimators=400, learning_rate=0.03,
        num_leaves=31, min_child_samples=30, subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=1, verbosity=-1,
    )
    m.fit(X_train, ret_train)
    return -m.predict(X_test)  # loss convention: positive VaR


def main():
    data = build_dataset(False)
    data["ret_next"] = data["ret_spx"].shift(-1)
    data = data.dropna(subset=["ret_next"]).reset_index(drop=True)

    rows = []
    for year in range(2020, 2027):
        tr = data[data["date"] < f"{year}-01-01"]
        te = data[data["date"].dt.year == year].reset_index(drop=True)
        if len(te) == 0:
            continue
        # historical simulation
        hs95 = np.quantile(tr["ret_spx"].dropna().to_numpy()[-250:], 0.05, axis=0)
        hs99 = np.quantile(tr["ret_spx"].dropna().to_numpy()[-250:], 0.01, axis=0)
        # GARCH-t
        gv95, ge95 = garch_var_es(tr["ret_spx"], te["ret_spx"], 0.05)
        gv99, ge99 = garch_var_es(tr["ret_spx"], te["ret_spx"], 0.01)
        # quantile LightGBM
        tr2 = tr.dropna(subset=CORE + ["ret_next"])
        Xtr, ytr = tr2[CORE], tr2["ret_next"]
        Xte = te[CORE].ffill().fillna(tr2[CORE].median())
        qv95 = qlgbm_var(ytr, Xtr, Xte, 0.05)
        qv99 = qlgbm_var(ytr, Xtr, Xte, 0.01)
        qv975 = qlgbm_var(ytr, Xtr, Xte, 0.025)
        qv90 = qlgbm_var(ytr, Xtr, Xte, 0.10)
        # ES95 from the average of 1%, 2.5%, 5%, 10% quantiles
        qe95 = (qv99 + qv975 + qv95 + qv90) / 4.0

        out = te[["date", "ret_next"]].copy()
        out["hs95"] = -hs95
        out["hs99"] = -hs99
        out["garch95"] = gv95
        out["garch99"] = gv99
        out["garch_es95"] = ge95
        out["garch_es99"] = ge99
        out["ql95"] = qv95
        out["ql99"] = qv99
        out["ql_es95"] = qe95
        out["avg95"] = 0.5 * (gv95 + qv95)
        out["avg99"] = 0.5 * (gv99 + qv99)
        out["avg_es95"] = 0.5 * (ge95 + qe95)
        out["blend95"] = 0.9 * gv95 + 0.1 * qv95
        out["blend99"] = 0.9 * gv99 + 0.1 * qv99
        out["blend_es95"] = 0.9 * ge95 + 0.1 * qe95
        # historical-simulation ES
        tail = tr["ret_spx"].dropna().to_numpy()[-250:]
        out["hs_es95"] = -tail[tail <= np.quantile(tail, 0.05)].mean()
        out["hs_es99"] = -tail[tail <= np.quantile(tail, 0.01)].mean()
        rows.append(out)
        print(f"{year}: n={len(te)}", flush=True)

    d = pd.concat(rows, ignore_index=True).dropna()
    d.to_csv(Path(__file__).parent / "var_es_predictions.csv", index=False)

    def es_ratio(loss, es):
        hit = loss > es * 0  # placeholder
        return np.nan

    res = []
    for alpha, tag in [(0.05, "95"), (0.01, "99")]:
        for model in ["hs", "garch", "ql", "avg", "blend"]:
            var = d[f"{model}{tag}"].to_numpy()
            loss = -d["ret_next"].to_numpy()
            hits = (loss > var).astype(int)
            kp = kupiec_pof(hits, alpha)
            ci = christoffersen_ind(hits)
            tail_loss = loss[loss > var]
            es_col = f"{model}_es{tag}" if f"{model}_es{tag}" in d else None
            es_pred = d[es_col].mean() if es_col else np.nan
            res.append({
                "level": tag,
                "model": model,
                "exceed_rate": hits.mean(),
                "expected": alpha,
                "kupiec_p": kp["p"],
                "christoffersen_p": ci["p"],
                "es_pred_mean": es_pred,
                "es_realised": tail_loss.mean() if len(tail_loss) else np.nan,
                "es_ratio": (tail_loss.mean() / es_pred) if es_pred and len(tail_loss) else np.nan,
                "n": len(loss),
            })
    r = pd.DataFrame(res)
    print(r.to_string(index=False), flush=True)
    r.to_csv(TAB / "tab_var_es.csv", index=False)


if __name__ == "__main__":
    main()
