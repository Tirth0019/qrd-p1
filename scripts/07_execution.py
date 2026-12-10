"""
Execution test (RQ3). Run from the repo root:
  python scripts/07_execution.py --market NIFTY --months 2022-06    (quick check)
  python scripts/07_execution.py                                    (all walk-forward months, cap 0.10)
  python scripts/07_execution.py --cap 0.20                         (sensitivity)
Writes outputs/execution/<M>_orders_cap<cap>.parquet and outputs/tables/exec_*.csv/.md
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
    ap.add_argument("--market", default="both")
    ap.add_argument("--months", default="")
    ap.add_argument("--cap", type=float, default=CFG["execution"]["cap"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sizing", choices=["mean", "median"], default="mean",
                    help="median = post-hoc sensitivity (logged), not the pre-registered rule")
    a = ap.parse_args()
    markets = CFG["markets"] if a.market == "both" else [a.market]
    months = a.months.split(",") if a.months else splits.test_months()
    tag = f"cap{int(a.cap * 100)}" + ("_median" if a.sizing == "median" else "") + ("_check" if a.months else "")
    T = OUT / "tables"
    allo = []
    for m in markets:
        t0 = time.time()
        o = run_market(m, months, a.cap, a.workers, sizing=a.sizing)
        if o.empty:
            print(f"{m}: no orders"); continue
        o.to_parquet(OUT / "execution" / f"{m}_orders_{tag}.parquet", index=False)
        print(f"{m}: {o[['date','k0','n','kind','type','size_pct','side']].drop_duplicates().shape[0]:,} parent orders "
              f"x {o['schedule'].nunique()} schedules in {time.time()-t0:.0f}s")
        allo.append(o)
    o = pd.concat(allo, ignore_index=True)
    s = score.summarize(o, ("market", "schedule"))
    cuts = score.summarize(o, ("market", "schedule", "size_pct", "n", "kind", "side"))
    pr = score.paired(o, by=("market",), reps=CFG["execution"]["bootstrap"]["reps"],
                      seed=CFG["execution"]["bootstrap"]["seed"])
    pr_size = score.paired(o, by=("market", "size_pct", "n"), reps=500,
                           seed=CFG["execution"]["bootstrap"]["seed"])
    out = [("exec_summary", s), ("exec_cuts", cuts), ("exec_paired", pr), ("exec_paired_by_size", pr_size)]
    if "hs_bps" in o.columns:   # pre-registered secondary sensitivity: half-spread cost of each schedule's fills
        out.append(("exec_paired_hs", score.paired(o, metric="hs_bps", by=("market",),
                    reps=CFG["execution"]["bootstrap"]["reps"], seed=CFG["execution"]["bootstrap"]["seed"])))
    for name, df in out:
        df.to_csv(T / f"{name}_{tag}.csv", index=False)
    (T / f"exec_summary_{tag}.md").write_text(s.round(2).to_markdown(index=False), encoding="utf-8")
    (T / f"exec_paired_{tag}.md").write_text(pr.round(3).to_markdown(index=False), encoding="utf-8")
    print(s.round(2).to_string(index=False))
    print("\nForecast minus other schedule, mean absolute slippage (bps), 95% day-bootstrap CI:")
    print(pr.round(3).to_string(index=False))
    for m, g in s.groupby("market"):
        print(f"{m}: forecast captures {score.oracle_capture(g):.0%} of the TWAP-to-oracle gain")
