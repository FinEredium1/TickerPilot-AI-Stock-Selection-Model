"""F1 spine verification: known-answer + coverage checks on xbrl_facts.

Run from project root:  python scripts/verify_xbrl.py
Read-only. Known answers from Apple's FY2023 10-K (accepted 2023-11-02):
total revenue $383,285M and total assets $352,583M, public record.
"""
from __future__ import annotations

import sys

import pandas as pd

FAIL = 0


def check(name: str, ok: bool, detail: str) -> None:
    global FAIL
    print(f"[{'OK' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAIL = 1


def main() -> None:
    f = pd.read_parquet("data/external/xbrl_facts.parquet")
    aapl = f[(f["ticker"] == "AAPL")
             & (f["form"] == "10-K")
             & (f["fiscal_year"].astype(str) == "2023")
             & (~f["is_amendment"])]

    rev = aapl[(aapl["concept"] == "revenue") & (aapl["qtrs"] == 4)
               & (aapl["period_end"] == "2023-09-30")]
    check("AAPL FY2023 revenue",
          len(rev) > 0 and abs(rev["value"].iloc[0] - 383_285_000_000) < 1e6,
          (f"{rev['value'].iloc[0]:,.0f}" if len(rev) else "no row")
          + " (public record 383,285,000,000)")

    assets = aapl[(aapl["concept"] == "assets") & (aapl["qtrs"] == 0)
                  & (aapl["period_end"] == "2023-09-30")]
    check("AAPL FY2023 assets",
          len(assets) > 0
          and abs(assets["value"].iloc[0] - 352_583_000_000) < 1e6,
          (f"{assets['value'].iloc[0]:,.0f}" if len(assets) else "no row")
          + " (public record 352,583,000,000)")

    check("acceptance timestamps",
          f["accepted"].notna().all() and f["accepted"].min().year >= 2009,
          f"{f['accepted'].min()} to {f['accepted'].max()}")

    cov = f.groupby("concept")["ticker"].nunique().sort_values(ascending=False)
    print("[INFO] ticker coverage per concept:")
    for concept, n in cov.items():
        print(f"        {concept:<20} {n}")
    check("core coverage",
          int(cov.get("revenue", 0)) >= 450 and int(cov.get("assets", 0)) >= 450,
          f"revenue {cov.get('revenue', 0)}, assets {cov.get('assets', 0)} "
          "tickers (gross_profit expectedly thinner: banks/insurers)")

    print(f"[INFO] {len(f):,} fact rows, {f['ticker'].nunique()} tickers, "
          f"{f['accession'].nunique():,} accessions, "
          f"{int(f['is_amendment'].sum()):,} amendment rows")
    print()
    print("ALL CHECKS PASSED" if not FAIL else "CHECKS FAILED")
    sys.exit(FAIL)


if __name__ == "__main__":
    main()
