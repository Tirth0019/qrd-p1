"""Walk-forward months and the holdout, from config.yaml."""
import pandas as pd
from .config import CFG


def test_months():
    s = CFG["splits"]
    return [str(p) for p in pd.period_range(s["test_start"], s["test_end"], freq="M")]


def window(month, train_months=None):
    """Return (train_start, valid_start, test_start, test_end) timestamps for a test month.
    Train = the `train_months` months before the test month; the last of them is the
    early-stopping validation month."""
    tm = train_months or CFG["splits"]["train_months"]
    p = pd.Period(month, freq="M")
    test_start = p.start_time
    test_end = p.end_time.normalize()
    train_start = (p - tm).start_time
    valid_start = (p - 1).start_time
    return train_start, valid_start, test_start, test_end


def holdout():
    h = CFG["splits"]["holdout"]
    return pd.Timestamp(h["start"]), pd.Timestamp(h["end"])
