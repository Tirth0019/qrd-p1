"""Load config.yaml once. Usage: from p1.config import CFG, DATA, OUT"""
import os
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
with open(ROOT / "config.yaml", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

DATA = Path(CFG["data_dir"])
OUT = ROOT / CFG["out_dir"]
for sub in ("forecasts", "execution", "tables", "figures", "logs"):
    (OUT / sub).mkdir(parents=True, exist_ok=True)
