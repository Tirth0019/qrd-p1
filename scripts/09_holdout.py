"""
Holdout, February to July 2026. Runs ONCE, only from a clean working tree whose HEAD is
tagged p1-frozen. Same procedure as the walk-forward: for each holdout month, models are
trained on the 12 months before it (last month = early stopping), baselines fitted on the
same window. Then evaluation and the execution test on the holdout months.
    git tag p1-frozen
    python scripts/09_holdout.py
Writes everything under outputs/holdout/.
"""
import sys, subprocess, time
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p1.config import CFG, DATA, OUT, ROOT
from p1 import splits, models, baselines, evaluate
from p1.execution.run import run_market
from p1.execution import score


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


if __name__ == "__main__":
    tags = git("tag", "--points-at", "HEAD").split()
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if "p1-frozen" not in tags or dirty:
        sys.exit("Refusing to run: HEAD must be tagged p1-frozen and the working tree clean.\n"
                 f"tags at HEAD: {tags or 'none'}; uncommitted changes: {'yes' if dirty else 'no'}")
    H = OUT / "holdout"
    if (H / "DONE").exists():
        sys.exit("Holdout already run (outputs/holdout/DONE exists). It runs once.")
    FD = H / "forecasts"; TD = H / "tables"
    FD.mkdir(parents=True, exist_ok=True); TD.mkdir(parents=True, exist_ok=True)
    hs, he = splits.holdout()
    months = [str(p) for p in pd.period_range(hs, he, freq="M")]
    commit = git("rev-parse", "--short", "HEAD")
    print(f"Holdout {months[0]} to {months[-1]} from commit {commit}")
    ID = ["date", "k", "type", "bucket", "days_to_expiry", "expiry_day"]
    t0 = time.time()
    for m in CFG["markets"]:
        for h in CFG["horizons"]:
            f = pd.read_parquet(DATA / f"features_{m}_h{h}.parquet")
            for target in CFG["targets"]:
                base_out, lg_out = [], []
                for month in months:
                    tr0, va0, te0, te1 = splits.window(month)
                    train = f[(f["date"] >= tr0) & (f["date"] < te0)]
                    fit = f[(f["date"] >= tr0) & (f["date"] < va0)]
                    val = f[(f["date"] >= va0) & (f["date"] < te0)]
                    test = f[(f["date"] >= te0) & (f["date"] <= te1)]
                    if test.empty:
                        continue
                    o = test[ID + [target]].rename(columns={target: "y"}).copy()
                    for name, pred in baselines.baseline_preds(train, test, target).items():
                        o[name] = pred
                    o["month"] = month
                    base_out.append(o)
                    pred, mdl = models.fit_predict(fit, val, test, target)
                    lo = test[ID + [target]].rename(columns={target: "y"}).copy()
                    lo["lgbm"] = pred; lo["month"] = month; lo["best_iter"] = mdl.best_iteration_
                    lg_out.append(lo)
                pd.concat(base_out).to_parquet(FD / f"{m}_{target}_h{h}_base.parquet", index=False)
                pd.concat(lg_out).to_parquet(FD / f"{m}_{target}_h{h}_lgbm.parquet", index=False)
                print(f"  {m} {target} h={h} done")
    mae, cuts, dm, wk = evaluate.run(FD)
    for name, df in [("forecast_mae", mae), ("forecast_cuts", cuts), ("forecast_dm", dm)]:
        df.to_csv(TD / f"{name}.csv", index=False)
    print(mae.pivot_table(index=["market", "target", "h"], columns="model", values="mae").round(4).to_string())
    allo = []
    for m in CFG["markets"]:
        o = run_market(m, months, CFG["execution"]["cap"], 4, FD)
        if len(o):
            o.to_parquet(H / f"{m}_orders_cap10.parquet", index=False)
            allo.append(o)
    if allo:
        o = pd.concat(allo, ignore_index=True)
        s = score.summarize(o, ("market", "schedule"))
        pr = score.paired(o, by=("market",), reps=CFG["execution"]["bootstrap"]["reps"],
                          seed=CFG["execution"]["bootstrap"]["seed"])
        s.to_csv(TD / "exec_summary.csv", index=False); pr.to_csv(TD / "exec_paired.csv", index=False)
        print(s.round(2).to_string(index=False)); print(pr.round(3).to_string(index=False))
    (H / "DONE").write_text(f"commit {commit}\nfinished {pd.Timestamp.now()}\n", encoding="utf-8")
    print(f"Holdout finished in {time.time() - t0:.0f}s. Do not rerun.")
