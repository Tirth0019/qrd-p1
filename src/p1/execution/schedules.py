"""
Schedule weights for the remaining intervals of a parent order, decided at the start of
interval `now` (absolute index k). Every schedule re-plans the remaining quantity over the
remaining intervals in proportion to its weights; only the current interval's share is used.

ctx holds, per absolute interval k of the day (arrays of length 75):
  tod[k]         static curve, expected lots (from the time-of-day baseline)
  fc[h][k]       forecast lots for interval k made h intervals ahead (h in 1, 3, 6), LightGBM
  fc_har[h][k]   the same from the HAR baseline (exploratory schedule "forecast_har")
  real[k]        realised lots of the traded contract (oracle only)
"""
import numpy as np

SCHEDULES = ["twap", "static", "forecast", "oracle"]


def _forecast_weights(ctx, now, end, key="fc"):
    w = np.empty(end - now)
    for i, j in enumerate(range(now, end)):
        d = j - now + 1                       # 1 = the interval about to start
        h = 1 if d == 1 else 3 if d <= 3 else 6 if d <= 6 else None
        if h is not None:
            v = ctx[key][h][j]                # made with data up to j - h <= now - 1
        else:                                 # beyond 6 intervals: curve scaled by the
            j6 = now + 5                      # forecast/curve ratio at the 6th interval
            ratio = ctx[key][6][j6] / ctx["tod"][j6] if ctx["tod"][j6] > 0 else np.nan
            v = ctx["tod"][j] * ratio
        w[i] = v if np.isfinite(v) and v >= 0 else ctx["tod"][j]
    return w


def weights(name, ctx, now, end):
    if name == "twap":
        w = np.ones(end - now)
    elif name == "static":
        w = np.asarray(ctx["tod"][now:end], float)
    elif name == "forecast":
        w = _forecast_weights(ctx, now, end)
    elif name == "forecast_har":
        w = _forecast_weights(ctx, now, end, key="fc_har")
    elif name == "oracle":
        w = np.asarray(ctx["real"][now:end], float)
    else:
        raise ValueError(name)
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    if w.sum() <= 0:
        w = np.ones(end - now)
    return w / w.sum()
