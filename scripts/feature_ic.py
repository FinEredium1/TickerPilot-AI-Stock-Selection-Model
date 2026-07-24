"""Diagnostic: univariate rank IC of each feature vs the 5d label, by year.

This is descriptive analysis (no model fitting, no selection on test data).
Positive IC = high feature value -> outperforms next week.

Run from project root:  python scripts/feature_ic.py
Paste output back into chat.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils.common import abspath
from src.features.build_features import FEATURES

f = pd.read_parquet(abspath("data/processed/features.parquet"))
f["date"] = pd.to_datetime(f["date"])
f["year"] = f["date"].dt.year

print(f"{'feature':<15}", end="")
years = sorted(f["year"].unique())
for y in years:
    print(f"{y:>8}", end="")
print(f"{'ALL':>8}{'t-stat':>8}")

for feat in FEATURES:
    ics = f.groupby("date").apply(
        lambda g: g[feat].rank().corr(g["label_z"].rank())
    ).dropna()
    print(f"{feat:<15}", end="")
    for y in years:
        yi = ics[ics.index.year == y]
        print(f"{yi.mean():>+8.3f}", end="")
    t = ics.mean() / ics.std() * len(ics) ** 0.5
    print(f"{ics.mean():>+8.3f}{t:>+8.2f}")
