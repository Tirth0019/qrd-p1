"""
RQ4: NIFTY forecast error around the September 2025 move to Tuesday expiry.
Run after 06_evaluate.py:  python scripts/08_rq4.py
Uses outputs/tables/forecast_weekly_mae.csv. Writes outputs/tables/rq4.csv/.md and
outputs/figures/rq4_weekly_mae.png

Recovery rule (fixed here, before looking): pre-break level = mean weekly MAE over the
window_weeks before the break, band = that mean + 1 standard deviation of those weeks.
Weeks to recover = first week after the break from which the 4-week rolling mean MAE
stays inside the band for 4 consecutive weeks.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p1.config import CFG, OUT

br = pd.Timestamp(CFG["rq4"]["break_date"])
W = CFG["rq4"]["window_weeks"]
wk = pd.read_csv(OUT / "tables" / "forecast_weekly_mae.csv", parse_dates=["week"])
wk = wk[(wk["market"] == "NIFTY") & (wk["target"] == "y_vol")]
rows = []
fig, axes = plt.subplots(1, len(CFG["horizons"]), figsize=(13, 3.6), sharey=True)
for ax, h in zip(np.atleast_1d(axes), CFG["horizons"]):
    g = wk[wk["h"] == h].sort_values("week").set_index("week")
    win = g[(g.index >= br - pd.Timedelta(weeks=W)) & (g.index < br + pd.Timedelta(weeks=W))]
    for model in ("lgbm", "har"):
        if model not in g:
            continue
        pre = g.loc[(g.index >= br - pd.Timedelta(weeks=W)) & (g.index < br), model]
        post = g.loc[g.index >= br, model]
        band = pre.mean() + pre.std()
        degraded = post.head(4).mean() > band
        roll = post.rolling(4, min_periods=4).mean()
        inside = (roll <= band).astype(int)
        stay = inside.rolling(4, min_periods=4).sum() == 4
        rec = np.nan
        if stay.any():
            first = stay.idxmax() - pd.Timedelta(weeks=6)   # start of the first of 4 qualifying windows
            rec = int(round((first - br).days / 7))
        rows.append({"h": h, "model": model, "pre_mean": pre.mean(), "pre_sd": pre.std(),
                     "post_first4_mean": post.head(4).mean(),
                     "jump_pct": 100 * (post.head(4).mean() / pre.mean() - 1),
                     "degraded": degraded,
                     "weeks_to_recover": rec})
        ax.plot(win.index, win[model], label=model, lw=1.6 if model == "lgbm" else 1.0)
    ax.axvline(br, color="k", ls="--", lw=0.8)
    ax.set_title(f"h = {h}")
    ax.tick_params(axis="x", rotation=45)
np.atleast_1d(axes)[0].set_ylabel("weekly MAE, log(1 + lots)")
np.atleast_1d(axes)[0].legend(frameon=False)
fig.suptitle("NIFTY volume forecast error around the move to Tuesday expiry")
fig.tight_layout()
fig.savefig(OUT / "figures" / "rq4_weekly_mae.png", dpi=200)
r = pd.DataFrame(rows)
r.to_csv(OUT / "tables" / "rq4.csv", index=False)
(OUT / "tables" / "rq4.md").write_text(r.round(4).to_markdown(index=False), encoding="utf-8")
print(r.round(4).to_string(index=False))
