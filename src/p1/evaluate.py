"""
Forecast evaluation (RQ1, RQ2).

Loss: absolute error. Spread errors are reported in bps of price (x 1e4).
Diebold-Mariano: the loss differential is averaged per trading day across all six series
and intervals, then tested with a Newey-West (Bartlett) long-run variance on the daily series.
Daily aggregation absorbs the intraday and cross-series dependence; lags follow the
usual rule floor(4 (T/100)^(2/9)). Holm correction across every test in a family.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from .config import CFG, OUT

KEYS = ["date", "k", "type", "bucket"]
BASES = ["last", "tod", "har"]


def load(market, target, h, fdir=None):
    d = fdir or (OUT / "forecasts")
    f = pd.read_parquet(d / f"{market}_{target}_h{h}_base.parquet")
    for tag in ("lgbm", "lgbm_abl"):
        p = d / f"{market}_{target}_h{h}_{tag}.parquet"
        if p.exists():
            f = f.merge(pd.read_parquet(p)[KEYS + [tag]], on=KEYS, how="left")
    f = f.dropna(subset=["y"])
    scale = 1e4 if target == "spread_rel" else 1.0
    models = [c for c in BASES + ["lgbm", "lgbm_abl"] if c in f.columns]
    for c in models + ["y"]:
        f[c] = f[c] * scale
    f["market"], f["target"], f["h"] = market, target, h
    return f, models


def nw_dm(d):
    """DM statistic and two-sided p-value for a 1-D series of loss differentials."""
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    T = len(d)
    if T < 10:
        return np.nan, np.nan
    L = int(np.floor(4 * (T / 100) ** (2 / 9)))
    u = d - d.mean()
    lrv = u @ u / T
    for l in range(1, L + 1):
        lrv += 2 * (1 - l / (L + 1)) * (u[l:] @ u[:-l]) / T
    stat = d.mean() / np.sqrt(lrv / T)
    return stat, 2 * (1 - norm.cdf(abs(stat)))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def run(fdir=None):
    mae_rows, cut_rows, dm_rows, weekly = [], [], [], []
    for m in CFG["markets"]:
        for target in CFG["targets"]:
            for h in CFG["horizons"]:
                try:
                    f, models = load(m, target, h, fdir)
                except FileNotFoundError:
                    continue
                f = f.dropna(subset=[c for c in models if c != "lgbm_abl"])
                err = {c: (f[c] - f["y"]).abs() for c in models}
                for c in models:
                    mae_rows.append({"market": m, "target": target, "h": h, "model": c,
                                     "mae": err[c].mean(), "rmse": np.sqrt(((f[c] - f["y"]) ** 2).mean()),
                                     "n": len(f)})
                # cuts: bucket, expiry day, type
                for cut in ("bucket", "expiry_day", "type"):
                    for val, g in f.groupby(cut):
                        for c in models:
                            cut_rows.append({"market": m, "target": target, "h": h, "cut": cut,
                                             "value": val, "model": c,
                                             "mae": (g[c] - g["y"]).abs().mean(), "n": len(g)})
                # DM tests on daily mean loss differentials
                daily = pd.DataFrame({c: err[c] for c in models}).groupby(f["date"]).mean()
                if "lgbm" in models:
                    best = min(BASES, key=lambda c: err[c].mean())
                    for b in BASES:
                        s, p = nw_dm(daily["lgbm"] - daily[b])
                        dm_rows.append({"family": "RQ1", "market": m, "target": target, "h": h,
                                        "model": "lgbm", "vs": b, "best_baseline": b == best,
                                        "mae_diff": daily["lgbm"].mean() - daily[b].mean(),
                                        "rel_mae": err["lgbm"].mean() / err[b].mean(),
                                        "dm_stat": s, "p": p})
                if "lgbm_abl" in models:
                    s, p = nw_dm(daily["lgbm"] - daily["lgbm_abl"])
                    dm_rows.append({"family": "RQ2", "market": m, "target": target, "h": h,
                                    "model": "lgbm", "vs": "lgbm_abl", "best_baseline": False,
                                    "mae_diff": daily["lgbm"].mean() - daily["lgbm_abl"].mean(),
                                    "rel_mae": err["lgbm"].mean() / err["lgbm_abl"].mean(),
                                    "dm_stat": s, "p": p})
                wk = pd.DataFrame({c: err[c] for c in models})
                wk["week"] = f["date"].dt.to_period("W-SUN").dt.start_time
                w = wk.groupby("week").mean().reset_index()
                w["market"], w["target"], w["h"] = m, target, h
                weekly.append(w)

    mae = pd.DataFrame(mae_rows)
    cuts = pd.DataFrame(cut_rows)
    dm = pd.DataFrame(dm_rows)
    if len(dm):
        dm["p_holm"] = np.nan
        for fam, g in dm.groupby("family"):
            dm.loc[g.index, "p_holm"] = holm(g["p"].fillna(1).to_numpy())
    wk = pd.concat(weekly, ignore_index=True) if weekly else pd.DataFrame()
    return mae, cuts, dm, wk
