"""
LightGBM walk-forward.
Run from the repo root:
  python scripts/05_train_lgbm.py --market NIFTY --months 2022-01      (one-month check)
  python scripts/05_train_lgbm.py                                      (full run)
  python scripts/05_train_lgbm.py --ablation                           (RQ2: no flow features)
Writes outputs/forecasts/<M>_<target>_h<h>_lgbm[_abl].parquet and a log in outputs/logs/.
"""
import sys, argparse, time
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p1.config import CFG, DATA, OUT
from p1 import splits, models

ap = argparse.ArgumentParser()
ap.add_argument("--market", default="both")
ap.add_argument("--months", default="", help="comma list, e.g. 2022-01 (default: all)")
ap.add_argument("--ablation", action="store_true")
a = ap.parse_args()
markets = CFG["markets"] if a.market == "both" else [a.market]
months = a.months.split(",") if a.months else splits.test_months()
tag = "lgbm_abl" if a.ablation else "lgbm"
ID = ["date", "k", "type", "bucket", "days_to_expiry", "expiry_day"]
log = open(OUT / "logs" / f"train_{tag}.log", "a", encoding="utf-8")

for m in markets:
    for h in CFG["horizons"]:
        f = pd.read_parquet(DATA / f"features_{m}_h{h}.parquet")
        for target in CFG["targets"]:
            out, t0 = [], time.time()
            for month in months:
                tr0, va0, te0, te1 = splits.window(month)
                fit = f[(f["date"] >= tr0) & (f["date"] < va0)]
                val = f[(f["date"] >= va0) & (f["date"] < te0)]
                test = f[(f["date"] >= te0) & (f["date"] <= te1)]
                if test.empty or fit.empty:
                    continue
                if val.empty:
                    # data gap (BANKNIFTY Apr 2024): early-stop on the latest month with data instead
                    va0 = fit["date"].max().to_period("M").start_time
                    val = fit[fit["date"] >= va0]
                    fit = fit[fit["date"] < va0]
                    msg = f"{m} {target} h={h} {month}: validation month empty, using {va0:%Y-%m}"
                    print(msg); log.write(msg + "\n"); log.flush()
                pred, model = models.fit_predict(fit, val, test, target, a.ablation)
                o = test[ID + [target]].rename(columns={target: "y"}).copy()
                o[tag] = pred
                o["month"] = month
                o["best_iter"] = model.best_iteration_
                out.append(o)
                ok = o.dropna(subset=["y"])
                msg = f"{m} {target} h={h} {month}: MAE {(ok[tag]-ok['y']).abs().mean():.4f}, iters {model.best_iteration_}"
                print(msg); log.write(msg + "\n"); log.flush()
            if out:
                res = pd.concat(out, ignore_index=True)
                suffix = "" if not a.months else "_check"
                res.to_parquet(OUT / "forecasts" / f"{m}_{target}_h{h}_{tag}{suffix}.parquet", index=False)
                print(f"  {m} {target} h={h}: {len(out)} months in {time.time()-t0:.0f}s")
