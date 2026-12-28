"""
Robustness 5 (exploratory, post-holdout): volume forecast error in lots as well as in logs.
Lots = exp(forecast) - 1, so a log-scale forecast is the median, not the mean, in lots; we report
mean and median absolute error in lots, and MAE as a share of mean lots.
    python scripts/18_level_error.py
Writes outputs/tables/rob_level.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p1.config import CFG, OUT
from p1 import evaluate

rows = []
for m in CFG["markets"]:
    for h in CFG["horizons"]:
        f, models = evaluate.load(m, "y_vol", h)
        f = f.dropna(subset=["last", "tod", "har", "lgbm"])
        lots = np.expm1(f["y"])
        for c in ["last", "tod", "har", "lgbm"]:
            err = (np.expm1(f[c].clip(lower=0)) - lots).abs()
            rows.append({"market": m, "h": h, "model": c, "mae_lots": err.mean(),
                         "median_ae_lots": err.median(), "mean_lots": lots.mean(),
                         "mae_share_of_mean_pct": 100 * err.mean() / lots.mean(),
                         "mae_log": (f[c] - f["y"]).abs().mean()})
r = pd.DataFrame(rows)
best = r[r["model"] != "lgbm"].loc[lambda d: d.groupby(["market", "h"])["mae_lots"].idxmin()][["market", "h", "model", "mae_lots"]]
best = best.rename(columns={"model": "best_baseline_lots", "mae_lots": "best_mae_lots"})
r = r.merge(best, on=["market", "h"])
r.to_csv(OUT / "tables" / "rob_level.csv", index=False)
piv = r.pivot_table(index=["market", "h"], columns="model", values=["mae_lots", "median_ae_lots"]).round(1)
print(piv.to_string())
for (m, h), g in r.groupby(["market", "h"]):
    g = g.set_index("model")
    b = g["best_baseline_lots"].iloc[0]
    print(f"{m} h={h}: LightGBM MAE in lots {g.loc['lgbm','mae_lots']:.0f} vs best baseline ({b}) {g.loc[b,'mae_lots']:.0f} "
          f"-> {100*(1-g.loc['lgbm','mae_lots']/g.loc[b,'mae_lots']):.1f}% lower; mean lots {g['mean_lots'].iloc[0]:.0f}")
