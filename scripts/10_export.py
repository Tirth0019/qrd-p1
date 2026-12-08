"""
Figures and the results log for writing.  python scripts/10_export.py
Reads outputs/tables (walk-forward) and outputs/holdout/tables if present.
Writes outputs/figures/*.png and notes/results_log.md (headline numbers + source files).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p1.config import CFG, OUT, ROOT

T, F, HT = OUT / "tables", OUT / "figures", OUT / "holdout" / "tables"
log = ["# P1 results log", "", f"Generated {pd.Timestamp.now():%Y-%m-%d %H:%M}. Numbers are copied from the files named; "
       "edit this log only by rerunning the script.", ""]

# RQ1: LightGBM relative to best baseline
dm = pd.read_csv(T / "forecast_dm.csv")
best = dm[(dm["family"] == "RQ1") & dm["best_baseline"]].copy()
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, target in zip(axes, ["y_vol", "spread_rel"]):
    for i, m in enumerate(CFG["markets"]):
        g = best[(best["target"] == target) & (best["market"] == m)].sort_values("h")
        x = np.arange(len(g)) + (i - 0.5) * 0.35
        ax.bar(x, 1 - g["rel_mae"], width=0.35, label=m)
    ax.set_xticks(range(len(CFG["horizons"])))
    ax.set_xticklabels([f"{h * 5} min" for h in CFG["horizons"]])
    ax.set_title("Volume" if target == "y_vol" else "Spread estimate")
axes[0].set_ylabel("MAE reduction vs best baseline")
axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
axes[0].legend(frameon=False)
fig.tight_layout(); fig.savefig(F / "rq1_rel_mae.png", dpi=200)

log += ["## RQ1 forecast accuracy (walk-forward)", "Source: outputs/tables/forecast_dm.csv, forecast_mae.csv", ""]
log += [best[["market", "target", "h", "vs", "rel_mae", "dm_stat", "p_holm"]].round(4).to_markdown(index=False), ""]

rq2 = dm[dm["family"] == "RQ2"]
log += ["## RQ2 order flow (full minus no-flow model)", "Source: outputs/tables/forecast_dm.csv", "",
        rq2[["market", "target", "h", "mae_diff", "rel_mae", "dm_stat", "p_holm"]].round(5).to_markdown(index=False), ""]

# RQ3: execution
ep = T / "exec_paired_cap10.csv"
if ep.exists():
    pr = pd.read_csv(ep)
    s = pd.read_csv(T / "exec_summary_cap10.csv")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for i, m in enumerate(pr["market"].unique()):
        g = pr[pr["market"] == m]
        y = np.arange(len(g)) + i * 0.3
        ax.errorbar(g["mean_diff"], y, xerr=[g["mean_diff"] - g["ci_lo"], g["ci_hi"] - g["mean_diff"]],
                    fmt="o", capsize=3, label=m)
        ax.set_yticks(np.arange(len(g)) + 0.15); ax.set_yticklabels("forecast - " + g["vs"])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("difference in mean absolute slippage vs VWAP (bps); below 0 = forecast better")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(F / "rq3_paired.png", dpi=200)
    log += ["## RQ3 execution (walk-forward, cap 10%)", "Source: outputs/tables/exec_summary_cap10.csv, exec_paired_cap10.csv", "",
            s.round(2).to_markdown(index=False), "", pr.round(3).to_markdown(index=False), ""]
    s20 = T / "exec_summary_cap20.csv"
    if s20.exists():
        log += ["Sensitivity, cap 20%: outputs/tables/exec_summary_cap20.csv", "",
                pd.read_csv(s20).round(2).to_markdown(index=False), ""]

r4 = T / "rq4.csv"
if r4.exists():
    log += ["## RQ4 regime break (NIFTY, Sep 2025)", "Source: outputs/tables/rq4.csv; figure outputs/figures/rq4_weekly_mae.png", "",
            pd.read_csv(r4).round(4).to_markdown(index=False), ""]

if HT.exists():
    log += ["## Holdout, Feb to Jul 2026 (run once)", "Source: outputs/holdout/tables/", ""]
    for name in ("forecast_mae", "exec_summary", "exec_paired"):
        p = HT / f"{name}.csv"
        if p.exists():
            d = pd.read_csv(p)
            if name == "forecast_mae":
                d = d.pivot_table(index=["market", "target", "h"], columns="model", values="mae").reset_index()
            log += [f"### {name}", "", d.round(4).to_markdown(index=False), ""]

(ROOT / "notes" / "results_log.md").write_text("\n".join(log), encoding="utf-8")
print("Wrote notes/results_log.md and figures in outputs/figures/")
