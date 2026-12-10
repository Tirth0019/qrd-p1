"""
Fill rule on realised one-minute bars (observed data only).

For one parent order over intervals [k0, k0 + n):
  * at the start of each interval, the schedule's share of the remaining quantity becomes
    the interval target
  * the target is worked evenly across the interval's 5 minutes (cumulative targets
    1/5, 2/5, ... of it), whole lots only
  * a minute fills at most cap x that minute's traded lots, at the bar's typical price
    (high + low + close) / 3; an untraded minute fills nothing
  * what is unfilled carries into the next minute and the next interval's plan
  * any residual after the last minute crosses at that minute's high (buy) or low (sell);
    if the last minute did not trade, the next traded bar of the day is used, else the
    last traded bar of the horizon (case flagged)
Buy and sell fill the same quantities at the same minutes; only the final cross differs.
"""
import numpy as np
from .schedules import weights

MIN_PER_INT = 5


def simulate(bars, k0, n, Q, schedule, ctx, cap):
    """bars: dict of arrays over the day's 375 minutes for one contract:
         vol (lots, 0 if untraded), tp, high, low.
    Returns dict with filled qty and value (excluding the final cross), cross qty and
    cross prices for buy and sell, and a fallback flag."""
    vol, tp = bars["vol"], bars["tp"]
    R = int(Q)
    filled, value = 0, 0.0
    per_int = np.zeros(n)
    for i in range(n):
        k = k0 + i
        if R <= 0:
            break
        w = weights(schedule, ctx, k, k0 + n)
        target = R * w[0]
        done = 0
        for mm in range(MIN_PER_INT):
            t = k * MIN_PER_INT + mm
            want = int(np.floor(target * (mm + 1) / MIN_PER_INT - done + 1e-9))
            if want <= 0 or vol[t] <= 0:
                continue
            q = min(want, int(np.floor(cap * vol[t] + 1e-9)), R)
            if q <= 0:
                continue
            done += q
            R -= q
            filled += q
            value += q * tp[t]
            per_int[i] += q
    cross = R
    per_int[n - 1] += cross
    last_t = (k0 + n) * MIN_PER_INT - 1
    fallback = False
    t_cross = last_t
    if vol[last_t] <= 0:
        fallback = True
        after = np.nonzero(vol[last_t + 1:] > 0)[0]
        if len(after):
            t_cross = last_t + 1 + after[0]
        else:
            before = np.nonzero(vol[k0 * MIN_PER_INT:last_t + 1] > 0)[0]
            t_cross = k0 * MIN_PER_INT + before[-1] if len(before) else last_t
    return {"Q": int(Q), "filled": filled, "value": value, "cross": cross,
            "cross_buy": bars["high"][t_cross], "cross_sell": bars["low"][t_cross],
            "fallback": fallback and cross > 0, "per_int": per_int}
