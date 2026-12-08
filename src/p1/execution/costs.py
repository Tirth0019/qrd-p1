"""Statutory costs from ref/costs.csv, applied by trade date. Returns Rs per lot."""
import pandas as pd
from ..config import ROOT


def load_costs():
    c = pd.read_csv(ROOT / "ref" / "costs.csv")
    c["date_from"] = pd.to_datetime(c["date_from"])
    return c.sort_values("date_from").reset_index(drop=True)


def rates_on(costs, date):
    row = costs[costs["date_from"] <= pd.Timestamp(date)]
    if row.empty:
        raise ValueError(f"no cost row on or before {date}")
    return row.iloc[-1]


def cost_per_lot(r, price, lot_units, side):
    """Statutory cost in Rs for one lot traded at `price` (premium per unit).
    STT on sell premium; exchange charge and SEBI fee on premium; stamp duty on buys;
    GST on exchange charge and SEBI fee. Brokerage is excluded."""
    premium = price * lot_units
    stt = premium * r["stt_sell_premium_pct"] / 100 if side == "sell" else 0.0
    exch = premium * r["exch_txn_per_crore_premium"] / 1e7
    sebi = premium * r["sebi_fee_per_crore"] / 1e7
    stamp = premium * r["stamp_buy_pct"] / 100 if side == "buy" else 0.0
    gst = (exch + sebi) * r["gst_pct"] / 100
    return stt + exch + sebi + stamp + gst
