"""
Robustness 4 (exploratory, post-holdout): does LightGBM's larger error jump at the September
2025 expiry change come from its expiry-calendar features? Retrains NIFTY volume models without
config robustness.nocal_drop for robustness.nocal_months (same walk-forward windows), then
applies the pre-registered RQ4 rule to LightGBM, LightGBM without calendar features, and HAR.
Hypothesis, fixed before running: if the calendar features cause the extra degradation, the
model without them jumps less than full LightGBM, closer to HAR.
    python scripts/17_rq4_nocal.py
Writes outputs/forecasts/NIFTY_y_vol_h<h>_lgbm_nocal.parquet and outputs/tables/rob_rq4_nocal.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p1.config import CFG, DATA, OUT
from p1 import splits, models

R = CFG["robustness"]
br = pd.Timestamp(CFG["rq4"]["break_date"])
W = CFG["rq4"]["window_weeks"]
KEYS = ["date", "k", "type", "bucket"]
rows = []
for h in CFG["horizons"]:
    f = pd.read_parquet(DATA / f"features_NIFTY_h{h}.parquet")
    out = []
    for month in R["nocal_months"]:
        tr0, va0, te0, te1 = splits.window(month)
        fit = f[(f["date"] >= tr0) & (f["date"] < va0)]
        val = f[(f["date"] >= va0) & (f["date"] < te0)]
        test = f[(f["date"] >= te0) & (f["date"] <= te1)]
        pred, mdl = models.fit_predict(fit, val, test, "y_vol", drop=R["nocal_drop"])
        o = test[KEYS].copy(); o["lgbm_nocal"] = pred
        out.append(o)
        print(f"h={h} {month}: {mdl.best_iteration_} trees")
    nc = pd.concat(out, ignore_index=True)
    nc.to_parquet(OUT / "forecasts" / f"NIFTY_y_vol_h{h}_lgbm_nocal.parquet", index=False)
    base = pd.read_parquet(OUT / "forecasts" / f"NIFTY_y_vol_h{h}_base.parquet")
    lg = pd.read_parquet(OUT / "forecasts" / f"NIFTY_y_vol_h{h}_lgbm.parquet", columns=KEYS + ["lgbm"])
    e = base.merge(lg, on=KEYS).merge(nc, on=KEYS).dropna(subset=["y", "har", "lgbm", "lgbm_nocal"])
    e["week"] = pd.to_datetime(e["date"]).dt.to_period("W-SUN").dt.start_time
    wk = pd.DataFrame({c: (e[c] - e["y"]).abs() for c in ["har", "lgbm", "lgbm_nocal"]}).groupby(e["week"]).mean()
    for model in ["lgbm", "lgbm_nocal", "har"]:
        pre = wk.loc[(wk.index >= br - pd.Timedelta(weeks=W)) & (wk.index < br), model]
        post = wk.loc[(wk.index >= br) & (wk.index < br + pd.Timedelta(weeks=W)), model]
        band = pre.mean() + pre.std()
        roll = post.rolling(4, min_periods=4).mean()
        stay = (roll <= band).astype(int).rolling(4, min_periods=4).sum() == 4
        rec = int(round((stay.idxmax() - pd.Timedelta(weeks=6) - br).days / 7)) if stay.any() else np.nan
        rows.append({"h": h, "model": model, "pre_mean": pre.mean(), "post_first4_mean": post.head(4).mean(),
                     "jump_pct": 100 * (post.head(4).mean() / pre.mean() - 1),
                     "degraded": post.head(4).mean() > band, "weeks_to_recover": rec,
                     "mae_window": pd.concat([pre, post]).mean()})
r = pd.DataFrame(rows)
r.to_csv(OUT / "tables" / "rob_rq4_nocal.csv", index=False)
print(r.round(4).to_string(index=False))
