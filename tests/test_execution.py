"""Toy-day tests with answers worked out by hand.  pytest tests/test_execution.py -q"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p1.execution.fills import simulate          # noqa: E402
from p1.execution.schedules import weights      # noqa: E402
from p1.execution.costs import cost_per_lot     # noqa: E402

N = 375


def bars(vol_per_min=100.0, price=10.0):
    vol = np.full(N, vol_per_min)
    return {"vol": vol, "tp": np.full(N, price), "high": np.full(N, price + 1), "low": np.full(N, price - 1)}


def ctx(tod=None):
    t = np.ones(75) if tod is None else tod
    return {"tod": t, "fc": {1: t, 3: t, 6: t}, "real": t}


def test_twap_fills_everything_when_liquid():
    # 2 intervals, Q = 20 lots, 100 lots/minute, cap 10% -> 10 lots/minute max.
    r = simulate(bars(), 0, 2, 20, "twap", ctx(), 0.10)
    assert r["filled"] == 20 and r["cross"] == 0
    assert np.isclose(r["value"] / r["filled"], 10.0)


def test_even_split_within_interval():
    # Q = 10 in one interval: cumulative targets 2,4,6,8,10 -> 2 lots per minute.
    b = bars()
    r = simulate(b, 0, 1, 10, "twap", ctx(), 0.10)
    assert r["filled"] == 10


def test_cap_binds_and_residual_crosses_at_high_or_low():
    # 1 lot/minute traded, cap 10% -> 0 lots per minute; everything crosses at the end.
    b = bars(vol_per_min=1.0)
    r = simulate(b, 0, 1, 5, "twap", ctx(), 0.10)
    assert r["filled"] == 0 and r["cross"] == 5
    assert r["cross_buy"] == 11.0 and r["cross_sell"] == 9.0


def test_untraded_minutes_fill_nothing_and_carry():
    b = bars()
    b["vol"][:4] = 0                     # first 4 minutes of interval 0 untraded
    r = simulate(b, 0, 2, 10, "twap", ctx(), 0.10)
    # interval 0 target 5: only minute 4 trades, fills min(5, 10) = 5; interval 1 gets 5.
    assert r["filled"] == 10 and r["cross"] == 0


def test_schedule_weights_sum_to_one_and_follow_curve():
    tod = np.ones(75); tod[1] = 3.0
    w = weights("static", ctx(tod), 0, 2)
    assert np.isclose(w.sum(), 1) and np.isclose(w[1], 0.75)
    w = weights("twap", ctx(tod), 0, 4)
    assert np.allclose(w, 0.25)


def test_forecast_never_uses_future_beyond_6_intervals():
    # beyond 6 intervals the forecast schedule uses the curve scaled by the 6th-interval ratio
    tod = np.ones(75)
    c = {"tod": tod, "fc": {1: tod * 2, 3: tod * 2, 6: tod * 2}, "real": tod}
    w = weights("forecast", c, 0, 12)
    assert np.allclose(w, 1 / 12)


def test_costs_known_trade():
    r = {"stt_sell_premium_pct": 0.1, "exch_txn_per_crore_premium": 3503, "sebi_fee_per_crore": 10,
         "stamp_buy_pct": 0.003, "gst_pct": 18}
    # 1 lot of 75 at Rs 100 = Rs 7,500 premium
    sell = cost_per_lot(r, 100, 75, "sell")
    exch = 7500 * 3503 / 1e7; sebi = 7500 * 10 / 1e7
    assert np.isclose(sell, 7.5 + exch + sebi + 0.18 * (exch + sebi))
    buy = cost_per_lot(r, 100, 75, "buy")
    assert np.isclose(buy, 7500 * 0.003 / 100 + exch + sebi + 0.18 * (exch + sebi))


def test_har_schedule_uses_har_forecasts_only():
    tod = np.ones(75)
    c = {"tod": tod, "fc": {1: tod * 5, 3: tod * 5, 6: tod * 5},
         "fc_har": {1: tod, 3: tod, 6: tod}, "real": tod}
    c["fc_har"][1] = tod.copy(); c["fc_har"][1][0] = 3.0
    w = weights("forecast_har", c, 0, 2)
    assert np.isclose(w[0], 3 / 4)          # driven by the HAR arrays, not the LightGBM ones
