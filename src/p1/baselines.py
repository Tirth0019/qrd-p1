"""Baselines: last value, time-of-day curve, HAR (OLS fitted on the training window)."""
import numpy as np

COLS = {"y_vol": ("yv_l1", "tod_y_vol", ["yv_l1", "yv_d1", "yv_w5"]),
        "spread_rel": ("sp_l1", "tod_spread_rel", ["sp_l1", "sp_d1", "sp_w5"])}


def har_fit_predict(train, test, target):
    """One HAR per series (type x bucket), fitted by OLS on the training rows."""
    _, _, x = COLS[target]
    pred = np.full(len(test), np.nan)
    for (t, b), tr in train.groupby(["type", "bucket"]):
        tr = tr.dropna(subset=x + [target])
        mask = ((test["type"] == t) & (test["bucket"] == b)).to_numpy()
        if len(tr) < 50 or not mask.any():
            continue
        X = np.column_stack([np.ones(len(tr))] + [tr[c].to_numpy() for c in x])
        beta, *_ = np.linalg.lstsq(X, tr[target].to_numpy(), rcond=None)
        te = test.loc[mask, x].to_numpy()
        pred[mask] = beta[0] + te @ beta[1:]
    return pred


def baseline_preds(train, test, target):
    last, tod, _ = COLS[target]
    return {"last": test[last].to_numpy(),
            "tod": test[tod].to_numpy(),
            "har": har_fit_predict(train, test, target)}
