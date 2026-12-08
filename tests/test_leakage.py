"""
Scramble every raw value after the cut-off c = j - h and check that the features
for row j are unchanged. Runs on a synthetic panel, so it needs no data.
    pytest tests/test_leakage.py -q
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p1 import features  # noqa: E402

RAW_COLS = ["y_vol", "spread_rel", "n_strikes_traded", "u_open", "u_close", "u_rv", "vix", "sf", "doi", "iv"]


def synthetic(n_days=40, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    rows = pd.MultiIndex.from_product([["CE", "PE"], ["ATM", "OTM1", "OTM2"], dates, range(75)],
                                      names=["type", "bucket", "date", "k"]).to_frame(index=False)
    n = len(rows)
    for c in RAW_COLS:
        rows[c] = rng.normal(size=n)
    rows["n_strikes_traded"] = rng.integers(1, 6, n).astype(float)
    rows["u_open"] = rows["u_close"] = 20000 + rng.normal(size=n)
    rows["days_to_expiry"] = rows["date"].dt.dayofweek
    rows["expiry_day"] = rows["days_to_expiry"] == 3
    rows["event_day"] = False
    rows["market"] = "NIFTY"
    return rows.sort_values(["type", "bucket", "date", "k"]).reset_index(drop=True)


def test_no_lookahead():
    raw = synthetic()
    rng = np.random.default_rng(1)
    for typ in ("CE", "PE"):
        for bkt in ("ATM", "OTM1", "OTM2"):
            _check_series(raw, rng, typ, bkt)


def _check_series(raw, rng, typ, bkt):
    series = (raw["type"] == typ) & (raw["bucket"] == bkt)
    idx = raw.index[series]
    for h in (1, 3, 6):
        base = features.build(raw, h)
        for pos in (40 * 75 - 1, 25 * 75 + 2, 30 * 75 + 40):   # last row, early in a day, mid-day
            j = idx[pos]
            cutoff = raw.loc[j - h, ["date", "k"]]
            later = (raw["date"] > cutoff["date"]) | ((raw["date"] == cutoff["date"]) & (raw["k"] > cutoff["k"]))
            scr = raw.copy()
            for c in RAW_COLS:
                scr.loc[later, c] = rng.normal(size=later.sum()) * 100
            got = features.build(scr, h)
            cols = [c for c in features.FEATURES if c not in ("k", "h", "dow", "type_c", "bucket_c",
                                                               "days_to_expiry", "expiry_day", "event_day")]
            a, b = base.loc[j, cols].astype(float), got.loc[j, cols].astype(float)
            bad = [c for c in cols if not (np.isclose(a[c], b[c]) or (np.isnan(a[c]) and np.isnan(b[c])))]
            assert not bad, f"{typ} {bkt} h={h}, row {pos}: look-ahead in {bad}"
