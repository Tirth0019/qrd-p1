"""Readers for everything the models need. Paths come from config.yaml."""
import glob
import numpy as np
import pandas as pd
from .config import CFG, DATA, ROOT

BUCKETS = list(CFG["buckets"].keys())          # ATM, OTM1, OTM2
EDGES = list(CFG["buckets"].values())          # 0.5, 1.5, 3.0
N_INT = CFG["intervals_per_day"]


def bucket_of(m):
    e1, e2, e3 = EDGES
    return np.select([np.abs(m) <= e1, (m > e1) & (m <= e2), (m > e2) & (m <= e3)],
                     BUCKETS, default="")


def load_targets(market):
    t = pd.read_parquet(DATA / f"targets_{market}.parquet")
    t["date"] = pd.to_datetime(t["date"])
    return t.sort_values(["type", "bucket", "date", "k"]).reset_index(drop=True)


def load_days(market):
    d = pd.read_csv(DATA / "panel" / f"{market}_days.csv")
    d = d[d["status"] == "ok"].copy()
    d["date"] = pd.to_datetime(d["date"])
    d["lot"] = d["lot_inferred"].where(d["lot_inferred"] > 1).ffill()
    return d[["date", "lot", "lot_inferred"]]


def panel5_years(market):
    return sorted(glob.glob(str(DATA / "panel" / f"{market}_5min_*.parquet")))


def load_vix():
    """India VIX close per (date, interval k); stale and filled minutes dropped."""
    v = pd.read_parquet(DATA / "kite_vix_data" / "india_vix_1m_clean.parquet")
    for c in ("is_stale", "is_filled"):
        if c in v.columns:
            v = v[~v[c].astype(bool)]
    if "session" in v.columns:
        v = v[v["session"] == "regular"]
    ts = pd.to_datetime(v["timestamp"])
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    v = pd.DataFrame({"ts": ts, "vix": v["close"].values})
    v["date"] = v["ts"].dt.normalize()
    mins = (v["ts"] - v["date"] - pd.Timedelta(hours=9, minutes=15)).dt.total_seconds() // 60
    v["k"] = (mins // 5).astype(int)
    v = v[(v["k"] >= 0) & (v["k"] < N_INT)]
    return v.sort_values("ts").groupby(["date", "k"], as_index=False)["vix"].last()


def load_event_dates():
    """NIFTY sessions affected by a market event, from ref/source/market_events_2020_2026.csv.
    Uses nifty_session (the session the event lands in: an overnight US CPI or FOMC release
    counts for the next session, not its calendar date). Cancelled events are dropped, and so
    are unscheduled intraday events, which are not known at the start of the session."""
    p = ROOT / "ref" / "source" / "market_events_2020_2026.csv"
    if not p.exists():
        return set()
    e = pd.read_csv(p)
    e = e[e["status"] != "cancelled"]
    unsched = e["detail"].fillna("").str.contains("unscheduled", case=False)
    e = e[~(unsched & (e["timing"] == "intraday"))]
    d = pd.to_datetime(e["nifty_session"], errors="coerce").dropna()
    return set(d.dt.normalize())
