"""
Recompute statutory costs on saved execution orders after ref/costs.csv changes, and
rewrite the execution tables. Slippage is unaffected; only cost_bps and net_bps change.
    python scripts/07b_recost.py            (all outputs/execution/*_orders_*.parquet)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p1.config import CFG, OUT
from p1.execution.costs import load_costs, rates_on, cost_per_lot
from p1.execution import score

costs = load_costs()
tags = {}
files = [(p, OUT / "tables", "") for p in sorted((OUT / "execution").glob("*_orders_*.parquet"))]
files += [(p, OUT / "holdout" / "tables", "holdout") for p in sorted((OUT / "holdout").glob("*_orders_*.parquet"))]
for p, tdir, kind in files:
    o = pd.read_parquet(p)
    rates = {d: rates_on(costs, d) for d in o["date"].unique()}
    c = np.array([cost_per_lot(rates[d], P, lot, side)
                  for d, P, lot, side in zip(o["date"], o["avg_price"], o["lot"], o["side"])])
    o["cost_bps"] = c / (o["avg_price"] * o["lot"]) * 1e4
    o["net_bps"] = o["slip_bps"] + o["cost_bps"]
    o.to_parquet(p, index=False)
    tag = p.stem.split("_orders_")[1]
    tags.setdefault((kind, tdir, tag), []).append(o)
    print(f"recosted {p.name}: mean cost {o['cost_bps'].mean():.2f} bps")
for (kind, T, tag), parts in tags.items():
    o = pd.concat(parts, ignore_index=True)
    s = score.summarize(o, ("market", "schedule"))
    name = "exec_summary" if kind == "holdout" else f"exec_summary_{tag}"
    s.to_csv(T / f"{name}.csv", index=False)
    (T / f"{name}.md").write_text(s.round(2).to_markdown(index=False), encoding="utf-8")
    if kind != "holdout":
        score.summarize(o, ("market", "schedule", "size_pct", "n", "kind", "side")).to_csv(
            T / f"exec_cuts_{tag}.csv", index=False)
    print(f"rewrote {kind or 'walk-forward'} {name}")
