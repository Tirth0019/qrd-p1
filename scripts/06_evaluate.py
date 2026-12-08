"""
Forecast evaluation tables (RQ1, RQ2). Run from the repo root:  python scripts/06_evaluate.py
Writes outputs/tables/forecast_*.csv and .md
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p1.config import OUT
from p1 import evaluate

mae, cuts, dm, wk = evaluate.run()
T = OUT / "tables"
for name, df in [("forecast_mae", mae), ("forecast_cuts", cuts), ("forecast_dm", dm), ("forecast_weekly_mae", wk)]:
    df.to_csv(T / f"{name}.csv", index=False)
piv = mae.pivot_table(index=["market", "target", "h"], columns="model", values="mae").round(4)
(T / "forecast_mae.md").write_text(piv.to_markdown(), encoding="utf-8")
print("MAE (spread in bps):"); print(piv.to_string())
if len(dm):
    show = dm[dm["best_baseline"] | (dm["family"] == "RQ2")][
        ["family", "market", "target", "h", "vs", "rel_mae", "dm_stat", "p_holm"]].round(4)
    (T / "forecast_dm.md").write_text(show.to_markdown(index=False), encoding="utf-8")
    print("\nLightGBM vs best baseline, and RQ2 (full vs no-flow):"); print(show.to_string(index=False))
