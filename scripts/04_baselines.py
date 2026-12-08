"""
Baseline forecasts for every walk-forward test month.
Run from the repo root:  python scripts/04_baselines.py [--market NIFTY]
Writes outputs/forecasts/<M>_<target>_h<h>_base.parquet
"""
import sys, argparse
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p1.config import CFG, DATA, OUT
from p1 import splits, baselines

ap = argparse.ArgumentParser()
ap.add_argument("--market", default="both")
a = ap.parse_args()
markets = CFG["markets"] if a.market == "both" else [a.market]
ID = ["date", "k", "type", "bucket", "days_to_expiry", "expiry_day"]

for m in markets:
    for h in CFG["horizons"]:
        f = pd.read_parquet(DATA / f"features_{m}_h{h}.parquet")
        for target in CFG["targets"]:
            out = []
            for month in splits.test_months():
                tr0, _, te0, te1 = splits.window(month)
                train = f[(f["date"] >= tr0) & (f["date"] < te0)]
                test = f[(f["date"] >= te0) & (f["date"] <= te1)]
                if test.empty:
                    continue
                o = test[ID + [target]].rename(columns={target: "y"}).copy()
                for name, pred in baselines.baseline_preds(train, test, target).items():
                    o[name] = pred
                o["month"] = month
                out.append(o)
            res = pd.concat(out, ignore_index=True)
            res.to_parquet(OUT / "forecasts" / f"{m}_{target}_h{h}_base.parquet", index=False)
            ok = res.dropna(subset=["y"])
            mae = {c: (ok[c] - ok["y"]).abs().mean() for c in ["last", "tod", "har"]}
            print(f"{m} {target} h={h}: " + ", ".join(f"{k} MAE {v:.4f}" for k, v in mae.items()))
