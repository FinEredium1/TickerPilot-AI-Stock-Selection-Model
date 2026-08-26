"""Phase 1 spot-check: dump suspicious rows for manual verification.

Run from project root:  python scripts/spot_check.py
Paste the output back into chat.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils.common import load_config, abspath

pd.set_option("display.width", 200)
cfg = load_config()
p = pd.read_parquet(abspath(cfg["data"]["panel_file"]))
p["date"] = pd.to_datetime(p["date"])

def show(label, df, cols=("date", "ticker", "close", "adj_close", "volume", "ret_1d")):
    print(f"\n=== {label} ===")
    print(df[list(cols)].to_string(index=False))

# 1. DHR around Fortive spin-off (2016-07-05) -- suspected adjustment error
m = (p.ticker == "DHR") & p.date.between("2016-06-28", "2016-07-08")
show("DHR spin-off window", p[m])

# 2. CVNA sub-$1 rows (never traded below ~$3.55 -- suspicious)
m = (p.ticker == "CVNA") & (p.close < 1)
show("CVNA sub-$1 rows", p[m].head(10))

# 3. SEE last rows (data ends early -- delisted or gap?)
show("SEE last 5 rows", p[p.ticker == "SEE"].tail(5))

# 4. Sanity anchors vs known historical prices
anchors = [("AAPL", "2020-09-01"), ("NVDA", "2024-06-07"), ("MSFT", "2021-12-31"), ("SPY", "2014-01-02")]
for t, d in anchors:
    m = (p.ticker == t) & (p.date == d)
    if m.any():
        show(f"anchor {t} {d}", p[m])
    else:
        print(f"\n=== anchor {t} {d}: NOT IN PANEL ===")

# 5. Count of >50% daily moves overall (should be ~14, matching the report)
print(f"\n>50% daily moves total: {(p.ret_1d.abs() > 0.5).sum()}")
