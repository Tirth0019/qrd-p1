"""
Robustness 2 (exploratory, post-holdout, walk-forward months only): ridge regression on the
same features, same walk-forward windows. Missing values: training-window medians plus a
missing flag; features standardised on the training rows. The penalty is chosen on the last
month of each training window from config robustness.ridge_alphas, then the model fitted on
the other 11 months is used (as for LightGBM). Ridge minimises squared error, LightGBM absolute error.
    python scripts/15_ridge.py
Writes outputs/forecasts/<M>_<target>_h<h>_ridge.parquet and outputs/tables/rob_ridge.csv
"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p1.config import CFG, DATA, OUT
from p1 import splits, evaluate
from p1.features import FEATURES

ID = ["date", "k", "type", "bucket", "days_to_expiry", "expiry_day"]
ALPHAS = CFG["robustness"]["ridge_alphas"]


def design(df, med, cols_flag, mu=None, sd=None):
    X = df[FEATURES].astype(float)
    flags = X[cols_flag].isna().astype(float).add_suffix("_na") if cols_flag else pd.DataFrame(index=X.index)
    X = X.fillna(med).fillna(0.0)
    X = pd.concat([X, flags], axis=1)
    if mu is None:
        mu, sd = X.mean(), X.std().replace(0, 1).fillna(1)
    return ((X - mu) / sd).to_numpy(), mu, sd


def fit(X, y, alpha):
    Xc = np.column_stack([np.ones(len(X)), X])
    I = np.eye(Xc.shape[1]); I[0, 0] = 0          # no penalty on the intercept
    return np.linalg.solve(Xc.T @ Xc + alpha * I, Xc.T @ y)


def predict(X, b):
    return b[0] + X @ b[1:]


rows = []
for m in CFG["markets"]:
    for h in CFG["horizons"]:
        f = pd.read_parquet(DATA / f"features_{m}_h{h}.parquet")
        for target in CFG["targets"]:
            out, t0 = [], time.time()
            for month in splits.test_months():
                tr0, va0, te0, te1 = splits.window(month)
                fit_r = f[(f["date"] >= tr0) & (f["date"] < va0)].dropna(subset=[target])
                val_r = f[(f["date"] >= va0) & (f["date"] < te0)].dropna(subset=[target])
                test = f[(f["date"] >= te0) & (f["date"] <= te1)]
                if test.empty or fit_r.empty or val_r.empty:
                    continue
                med = fit_r[FEATURES].astype(float).median().fillna(0.0)   # all-missing column -> 0 plus its flag
                cols_flag = [c for c in FEATURES if fit_r[c].isna().any()]
                Xf, mu, sd = design(fit_r, med, cols_flag)
                Xv, _, _ = design(val_r, med, cols_flag, mu, sd)
                yf, yv = fit_r[target].to_numpy(), val_r[target].to_numpy()
                best = min(ALPHAS, key=lambda al: np.abs(predict(Xv, fit(Xf, yf, al)) - yv).mean())
                b = fit(Xf, yf, best)
                Xt, _, _ = design(test, med, cols_flag, mu, sd)
                o = test[ID + [target]].rename(columns={target: "y"}).copy()
                o["ridge"] = predict(Xt, b)
                o["month"], o["alpha"] = month, best
                out.append(o)
            res = pd.concat(out, ignore_index=True)
            res.to_parquet(OUT / "forecasts" / f"{m}_{target}_h{h}_ridge.parquet", index=False)

            # compare with LightGBM and the best baseline, on the same rows
            ev, models = evaluate.load(m, target, h)
            scale = 1e4 if target == "spread_rel" else 1.0
            r = res[["date", "k", "type", "bucket", "ridge"]].copy()
            r["ridge"] = r["ridge"] * scale
            ev = ev.merge(r, on=["date", "k", "type", "bucket"], how="inner").dropna(subset=["lgbm", "ridge", "har", "tod", "last"])
            err = {c: (ev[c] - ev["y"]).abs() for c in ["last", "tod", "har", "lgbm", "ridge"]}
            best_base = min(["last", "tod", "har"], key=lambda c: err[c].mean())
            daily = pd.DataFrame(err).groupby(ev["date"]).mean()
            st_lr, p_lr = evaluate.nw_dm(daily["lgbm"] - daily["ridge"])
            st_rb, p_rb = evaluate.nw_dm(daily["ridge"] - daily[best_base])
            rows.append({"market": m, "target": target, "h": h, "best_baseline": best_base,
                         "mae_best_baseline": err[best_base].mean(), "mae_ridge": err["ridge"].mean(),
                         "mae_lgbm": err["lgbm"].mean(),
                         "ridge_vs_best_pct": 100 * (1 - err["ridge"].mean() / err[best_base].mean()),
                         "lgbm_vs_ridge_pct": 100 * (1 - err["lgbm"].mean() / err["ridge"].mean()),
                         "dm_lgbm_vs_ridge": st_lr, "p_lgbm_vs_ridge": p_lr,
                         "dm_ridge_vs_best": st_rb, "p_ridge_vs_best": p_rb})
            print(f"{m} {target} h={h}: ridge {err['ridge'].mean():.4f}, lgbm {err['lgbm'].mean():.4f}, "
                  f"{best_base} {err[best_base].mean():.4f} ({time.time()-t0:.0f}s)")
r = pd.DataFrame(rows)
r["p_holm_lgbm_vs_ridge"] = evaluate.holm(r["p_lgbm_vs_ridge"].fillna(1).to_numpy())
r["p_holm_ridge_vs_best"] = evaluate.holm(r["p_ridge_vs_best"].fillna(1).to_numpy())
r.to_csv(OUT / "tables" / "rob_ridge.csv", index=False)
print(r.round(4).to_string(index=False))
