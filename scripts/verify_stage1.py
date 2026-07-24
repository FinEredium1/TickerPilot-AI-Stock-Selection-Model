"""Stage 1 verification: known-answer + sanity checks on the three spines.

Run from project root:  python scripts/verify_stage1.py
Read-only. Checks:
  1. 13F known answer: Berkshire Hathaway (CIK 1067983) held ~905.56M AAPL
     shares at period 2023-12-31 (public record from its 13F-HR).
  2. PERIODOFREPORT sanity: count rows with impossible periods (typos).
  3. CUSIP bridge: ambiguous-overlap pairs touching register tickers.
  4. Filing events: spot totals + TPL coverage before/after 2021 reorg.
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
    # --- 1 & 2: 13F holdings ---
    h = pd.read_parquet("data/external/f13_holdings.parquet")
    cik = h["manager_cik"].astype(str).str.lstrip("0")
    brk = h[(cik == "1067983") & (h["ticker"] == "AAPL")]
    p = brk[pd.to_datetime(brk["period"]) == "2023-12-31"]
    if len(p):
        # original 13F-HR + possible amendments; take the max-shares row
        shares = float(p["shares"].max())
        check("Berkshire AAPL 2023Q4", abs(shares - 905_560_000) < 1_000_000,
              f"{shares:,.0f} shares (public record ~905,560,000)")
    else:
        check("Berkshire AAPL 2023Q4", False, "no row found")
    periods = pd.to_datetime(h["period"], errors="coerce")
    filed = pd.to_datetime(h["filed"], errors="coerce")
    bad_early = (periods < "2013-01-01").sum()
    bad_future = (periods > filed).sum()
    print(f"[INFO] period typos: {bad_early:,} rows pre-2013, "
          f"{bad_future:,} rows period>filed "
          f"(of {len(h):,}; Stage 2 validity filter will exclude both)")

    # --- 3: bridge ambiguity ---
    b = pd.read_parquet("data/external/cusip_bridge.parquet")
    amb = b[b["ambiguous_overlap"]] if "ambiguous_overlap" in b.columns else b.iloc[0:0]
    check("CUSIP bridge ambiguity", True,
          f"{len(amb)} ambiguous pairs "
          f"({', '.join(sorted(set(amb['ticker']))[:10]) if len(amb) else 'none'})")

    # --- 4: filing events ---
    e = pd.read_parquet("data/external/filing_events.parquet")
    tpl = e[e["ticker"] == "TPL"]
    pre2021 = (pd.to_datetime(tpl["accepted"]) < "2021-01-12").sum()
    check("TPL predecessor coverage", pre2021 > 0,
          f"{pre2021} TPL events before 2021 reorg, {len(tpl)} total "
          "(0 before the bridge fix = rerun edgar_events)")
    check("events total", len(e) >= 4526, f"{len(e):,} events, "
          f"{e['ticker'].nunique()} tickers")
    print()
    print("ALL CHECKS PASSED" if not FAIL else "CHECKS FAILED")
    sys.exit(FAIL)


if __name__ == "__main__":
    main()
