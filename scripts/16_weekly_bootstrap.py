"""
Robustness 3 (exploratory, post-holdout): the execution comparisons with a block bootstrap by
trading week instead of trading day, on the saved cap-10% orders (and the HAR schedule if
14_exec_har.py has run). No simulation is rerun.
    python scripts/16_weekly_bootstrap.py
Writes outputs/tables/rob_weekly.csv (day and week intervals side by side)
"""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p1.config import CFG, OUT
from p1.execution import score

parts = []
for m in CFG["markets"]:
    parts.append(pd.read_parquet(OUT / "execution" / f"{m}_orders_cap10.parquet"))
    h = OUT / "execution" / f"{m}_orders_cap10_har.parquet"
    if h.exists():
        parts.append(pd.read_parquet(h))
o = pd.concat(parts, ignore_index=True)
pairs = [("forecast", "twap"), ("forecast", "static"), ("forecast", "oracle")]
if "forecast_har" in set(o["schedule"]):
    pairs += [("forecast", "forecast_har")]
bs = CFG["execution"]["bootstrap"]
d = score.paired_pairs(o, pairs, block="day", reps=bs["reps"], seed=bs["seed"])
w = score.paired_pairs(o, pairs, block="week", reps=bs["reps"], seed=bs["seed"])
r = d.merge(w[["market", "a", "b", "ci_lo", "ci_hi", "blocks"]], on=["market", "a", "b"], suffixes=("_day", "_week"))
r["width_ratio"] = (r["ci_hi_week"] - r["ci_lo_week"]) / (r["ci_hi_day"] - r["ci_lo_day"])
r.to_csv(OUT / "tables" / "rob_weekly.csv", index=False)
print(r.round(2).to_string(index=False))
