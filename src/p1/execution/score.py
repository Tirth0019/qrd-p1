"""Per-order scores, summaries, paired differences and the block bootstrap by trading day."""
import numpy as np
import pandas as pd

ORDER_KEY = ["date", "k0", "n", "kind", "type", "size_pct", "side"]


def summarize(o, by=("schedule",)):
    g = o.groupby(list(by))
    return g.agg(orders=("slip_bps", "size"),
                 mean_abs_slip_bps=("slip_bps", lambda x: x.abs().mean()),
                 median_abs_slip_bps=("slip_bps", lambda x: x.abs().median()),
                 rmse_slip_bps=("slip_bps", lambda x: np.sqrt((x ** 2).mean())),
                 signed_slip_bps=("slip_bps", "mean"),
                 mean_abs_slip_rs_lot=("slip_rs_lot", lambda x: x.abs().mean()),
                 median_abs_slip_rs_lot=("slip_rs_lot", lambda x: x.abs().median()),
                 is_bps=("is_bps", "mean"),
                 cost_bps=("cost_bps", "mean"),
                 net_bps=("net_bps", "mean"),
                 cross_share=("cross_share", "mean"),
                 **({"half_spread_bps": ("hs_bps", "mean")} if "hs_bps" in o.columns else {}),
                 fallback_rate=("fallback", "mean")).reset_index()


def paired(o, metric="abs_slip_bps", reps=2000, seed=7, by=()):
    """Forecast minus each other schedule, per order; 95% CI by resampling trading days."""
    o = o.copy()
    o["abs_slip_bps"] = o["slip_bps"].abs()
    idx = ORDER_KEY + [b for b in by if b not in ORDER_KEY]
    w = o.pivot_table(index=idx, columns="schedule", values=metric).reset_index()
    rng = np.random.default_rng(seed)
    rows = []
    groups = w.groupby(list(by)) if by else [((), w)]
    for key, g in groups:
        days = g["date"].unique()
        for other in ("twap", "static", "oracle"):
            if other not in g or "forecast" not in g:
                continue
            d = (g["forecast"] - g[other]).dropna()
            dd = d.groupby(g.loc[d.index, "date"]).agg(["sum", "count"])
            idx = rng.integers(0, len(dd), size=(reps, len(dd)))
            s, c = dd["sum"].to_numpy(), dd["count"].to_numpy()
            boot = s[idx].sum(1) / c[idx].sum(1)
            row = {"vs": other, "mean_diff": d.mean(), "ci_lo": np.percentile(boot, 2.5),
                   "ci_hi": np.percentile(boot, 97.5), "orders": len(d), "days": len(days)}
            if by:
                row.update(dict(zip(by, key if isinstance(key, tuple) else (key,))))
            rows.append(row)
    return pd.DataFrame(rows)


def oracle_capture(summary):
    """Share of the TWAP-to-oracle gain in mean absolute slippage captured by the forecast."""
    s = summary.set_index("schedule")["mean_abs_slip_bps"]
    gap = s.get("twap") - s.get("oracle")
    return (s.get("twap") - s.get("forecast")) / gap if gap and gap != 0 else np.nan


def paired_pairs(o, pairs, by=("market",), block="day", reps=2000, seed=7, metric="abs_slip_bps"):
    """A minus B per order for each (A, B) in pairs; 95% CI by resampling blocks of trading days
    (block = "day") or trading weeks (block = "week")."""
    o = o.copy()
    o["abs_slip_bps"] = o["slip_bps"].abs()
    idx = ORDER_KEY + [b for b in by if b not in ORDER_KEY]
    w = o.pivot_table(index=idx, columns="schedule", values=metric).reset_index()
    w["blk"] = pd.to_datetime(w["date"]).dt.to_period("W").astype(str) if block == "week" else w["date"]
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in (w.groupby(list(by)) if by else [((), w)]):
        for a, b in pairs:
            if a not in g or b not in g:
                continue
            d = (g[a] - g[b]).dropna()
            dd = d.groupby(g.loc[d.index, "blk"]).agg(["sum", "count"])
            s, c = dd["sum"].to_numpy(), dd["count"].to_numpy()
            idx_ = rng.integers(0, len(dd), size=(reps, len(dd)))
            boot = s[idx_].sum(1) / c[idx_].sum(1)
            row = {"a": a, "b": b, "block": block, "mean_diff": d.mean(),
                   "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5),
                   "orders": len(d), "blocks": len(dd)}
            row.update(dict(zip(by, key if isinstance(key, tuple) else (key,))))
            rows.append(row)
    return pd.DataFrame(rows)
