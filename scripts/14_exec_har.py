"""
Robustness 1 (exploratory, post-holdout, walk-forward months only): a HAR-driven execution
schedule. Same rule as the forecast schedule, with HAR forecasts in place of LightGBM.
Only the new schedule is simulated; fills are deterministic, so it is merged order by order
with the saved cap-10% run (which must exist: run 07_execution.py first).
    python scripts/14_exec_har.py [--workers 4]
Writes outputs/execution/<M>_orders_cap10_har.parquet, outputs/tables/rob_har_summary.csv,
rob_har_paired.csv
"""
import sys, argparse, time
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p1.config import CFG, OUT
from p1 import splits
from p1.execution.run import run_market
from p1.execution import score

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    months = splits.test_months()
    allo = []
    for m in CFG["markets"]:
        base = OUT / "execution" / f"{m}_orders_cap10.parquet"
        if not base.exists():
            sys.exit(f"missing {base}: run scripts/07_execution.py first")
        t0 = time.time()
        h = run_market(m, months, CFG["execution"]["cap"], a.workers, schedules=["forecast_har"])
        h.to_parquet(OUT / "execution" / f"{m}_orders_cap10_har.parquet", index=False)
        o = pd.read_parquet(base)
        keys = score.ORDER_KEY
        n_base = o[o["schedule"] == "forecast"][keys].drop_duplicates().shape[0]
        n_har = h[keys].drop_duplicates().shape[0]
        print(f"{m}: {n_har:,} HAR-schedule orders (forecast schedule: {n_base:,}) in {time.time()-t0:.0f}s")
        if n_har != n_base:
            print(f"  WARNING: order counts differ; only matched orders enter the paired comparison")
        allo.append(pd.concat([o, h], ignore_index=True))
    o = pd.concat(allo, ignore_index=True)
    s = score.summarize(o, ("market", "schedule"))
    pairs = [("forecast_har", "twap"), ("forecast_har", "static"), ("forecast", "forecast_har")]
    bs = CFG["execution"]["bootstrap"]
    pr = score.paired_pairs(o, pairs, reps=bs["reps"], seed=bs["seed"])
    s.to_csv(OUT / "tables" / "rob_har_summary.csv", index=False)
    pr.to_csv(OUT / "tables" / "rob_har_paired.csv", index=False)
    print(s[["market", "schedule", "mean_abs_slip_bps", "median_abs_slip_bps", "signed_slip_bps", "cross_share"]].round(2).to_string(index=False))
    print(pr.round(2).to_string(index=False))
    for m, g in s.groupby("market"):
        g = g.set_index("schedule")["mean_abs_slip_bps"]
        gap = g["twap"] - g["oracle"]
        print(f"{m}: capture of TWAP-to-oracle gain: LightGBM {(g['twap']-g['forecast'])/gap:.0%}, HAR {(g['twap']-g['forecast_har'])/gap:.0%}")
