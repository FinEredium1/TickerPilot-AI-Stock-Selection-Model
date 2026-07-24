"""Point-in-time annual universe selection.

For each calendar year Y >= first_year, select the top_n tickers by median
daily dollar volume over year Y-1, requiring min_trading_days of coverage.
Only information available before Y is used -- no lookahead.

Output: data/processed/universe.csv with columns (year, ticker, rank,
median_dollar_volume).

Run from project root:  python -m src.ingest.select_universe
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utils.common import abspath, load_candidates, load_config


def select_universe(panel: pd.DataFrame, first_year: int, top_n: int,
                    min_days: int) -> pd.DataFrame:
    required = {"date", "ticker", "dollar_volume"}
    missing = sorted(required - set(panel.columns))
    if missing:
        raise ValueError("Panel missing universe-selection columns: " + ", ".join(missing))
    if panel.empty:
        raise ValueError("Cannot select a universe from an empty panel")
    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel["date"], errors="raise")
    if panel[["date", "ticker", "dollar_volume"]].isna().any().any():
        raise ValueError("Panel has missing date, ticker, or dollar_volume values")
    if (panel["dollar_volume"] < 0).any():
        raise ValueError("Panel has negative dollar_volume values")
    panel["year"] = panel["date"].dt.year
    last_year = panel["year"].max()

    rows = []
    for year in range(first_year, last_year + 1):
        prev = panel[panel["year"] == year - 1]
        stats = prev.groupby("ticker").agg(
            median_dollar_volume=("dollar_volume", "median"),
            n_days=("date", "nunique"),
        )
        eligible = stats[stats["n_days"] >= min_days]
        top = eligible.nlargest(top_n, "median_dollar_volume").reset_index()
        if len(top) < top_n:
            raise ValueError(
                f"Universe year {year} has only {len(top)} eligible tickers; "
                f"configured top_n={top_n} and min_trading_days={min_days}"
            )
        top["year"] = year
        top["rank"] = range(1, len(top) + 1)
        rows.append(top[["year", "ticker", "rank", "median_dollar_volume"]])
        print(f"{year}: {len(top)} tickers selected from {len(eligible)} eligible")

    if not rows:
        raise ValueError(
            f"Panel ends in {last_year}, before first selectable universe year {first_year}"
        )
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    cfg = load_config()
    panel = pd.read_parquet(abspath(cfg["data"]["panel_file"]))

    # Benchmark ETFs (SPY etc.) are downloaded but must never enter the
    # stock universe -- they'd rank #1 by dollar volume.
    cand = load_candidates(abspath(cfg["data"]["candidates_file"]))
    benchmarks = set(cand.loc[cand["status"] == "benchmark", "ticker"])
    panel = panel[~panel["ticker"].isin(benchmarks)]
    uni = select_universe(
        panel,
        cfg["universe"]["first_year"],
        cfg["universe"]["top_n"],
        cfg["universe"]["min_trading_days"],
    )
    out = abspath(cfg["data"]["universe_file"])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    temporary = out + ".tmp"
    try:
        uni.to_csv(temporary, index=False)
        os.replace(temporary, out)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    n_unique = uni["ticker"].nunique()
    print(f"\nUniverse: {len(uni)} (year, ticker) rows, {n_unique} unique tickers")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
