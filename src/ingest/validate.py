"""Validate the price panel and selected universe before research continues.

Selected-universe coverage gaps are hard failures.  A gap may be a real
delisting, but until a terminal return or explicit liquidation treatment is
available it is unsafe to silently classify that gap as benign.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utils.common import abspath, load_config

PANEL_COLUMNS = {"date", "ticker", "close", "adj_close", "volume", "ret_1d"}
UNIVERSE_COLUMNS = {"year", "ticker", "rank", "median_dollar_volume"}


def _schema_failures(panel: pd.DataFrame, universe: pd.DataFrame) -> list[str]:
    failures = []
    missing_panel = sorted(PANEL_COLUMNS - set(panel.columns))
    missing_universe = sorted(UNIVERSE_COLUMNS - set(universe.columns))
    if missing_panel:
        failures.append("panel missing required columns: " + ", ".join(missing_panel))
    if missing_universe:
        failures.append("universe missing required columns: " + ", ".join(missing_universe))
    if panel.empty:
        failures.append("panel contains no rows")
    if universe.empty:
        failures.append("universe contains no rows")
    return failures


def validate(
    panel: pd.DataFrame, universe: pd.DataFrame, cfg: dict
) -> tuple[list[str], list[str]]:
    """Return hard failures and review-only flags without mutating inputs."""
    hard, soft = _schema_failures(panel, universe), []
    if hard:
        return hard, soft

    panel = panel.copy()
    universe = universe.copy()
    try:
        panel["date"] = pd.to_datetime(panel["date"], errors="raise", utc=True).dt.tz_localize(None)
    except (TypeError, ValueError) as exc:
        return [f"panel contains invalid dates: {exc}"], soft
    if panel["date"].isna().any():
        hard.append(f"{panel['date'].isna().sum()} panel rows have missing dates")

    numeric_year = pd.to_numeric(universe["year"], errors="coerce")
    invalid_years = numeric_year.isna() | (numeric_year % 1 != 0)
    if invalid_years.any():
        hard.append(f"{invalid_years.sum()} universe rows have invalid years")
    else:
        universe["year"] = numeric_year.astype(int)

    missing_tickers = panel["ticker"].isna().sum()
    if missing_tickers:
        hard.append(f"{missing_tickers} panel rows have missing tickers")
    missing_universe_tickers = universe["ticker"].isna().sum()
    if missing_universe_tickers:
        hard.append(f"{missing_universe_tickers} universe rows have missing tickers")

    dupes = panel.duplicated(subset=["date", "ticker"]).sum()
    if dupes:
        hard.append(f"{dupes} duplicate (date, ticker) panel rows")
    universe_dupes = universe.duplicated(subset=["year", "ticker"]).sum()
    if universe_dupes:
        hard.append(f"{universe_dupes} duplicate (year, ticker) universe rows")

    bad_px = (
        panel["close"].isna()
        | panel["adj_close"].isna()
        | (panel["close"] <= 0)
        | (panel["adj_close"] <= 0)
    ).sum()
    if bad_px:
        hard.append(f"{bad_px} rows with non-positive or missing prices")
    bad_volume = (panel["volume"].isna() | (panel["volume"] < 0)).sum()
    if bad_volume:
        hard.append(f"{bad_volume} rows with negative or missing volume")

    # Prefer a benchmark calendar: using the union can let an entire missing
    # market session disappear from the expected-date denominator.
    vcfg = cfg["validation"]
    calendar_ticker = vcfg.get("calendar_ticker", "SPY")
    calendar_dates = panel.loc[panel["ticker"] == calendar_ticker, "date"].drop_duplicates()
    if calendar_dates.empty:
        calendar_dates = panel["date"].drop_duplicates()
        hard.append(
            f"configured calendar ticker {calendar_ticker} is absent; the panel date union "
            "cannot prove that whole-market sessions are complete"
        )

    coverage_floor = float(vcfg.get("min_universe_coverage", 0.95))
    if not invalid_years.any() and not missing_universe_tickers:
        for year, group in universe.groupby("year", sort=True):
            members = pd.Index(group["ticker"].drop_duplicates())
            year_dates = calendar_dates[calendar_dates.dt.year == year]
            expected = len(year_dates)
            if expected == 0:
                hard.append(
                    f"universe year {year} has {len(members)} selected tickers but no panel "
                    f"calendar dates (all selected tickers have zero assessable coverage)"
                )
                continue

            sub = panel[
                (panel["date"].dt.year == year) & panel["ticker"].isin(members)
            ]
            coverage = sub.groupby("ticker")["date"].nunique().reindex(members, fill_value=0)
            for ticker, n_days in coverage.items():
                ratio = n_days / expected
                message = f"{ticker} has {n_days}/{expected} days in universe year {year}"
                if n_days == 0:
                    hard.append(message + " (zero coverage)")
                elif ratio < coverage_floor:
                    hard.append(
                        message
                        + " (coverage gap or unresolved terminal event; do not assume a delisting return)"
                    )
                elif n_days < expected:
                    soft.append(message + " (minor coverage gap)")

    extreme = panel[panel["ret_1d"].abs() > vcfg["max_abs_daily_return"]]
    for _, row in extreme.iterrows():
        soft.append(
            f"extreme return {row['ret_1d']:+.1%} {row['ticker']} "
            f"{row['date'].date()} (check split adjustment)"
        )

    cheap = panel.loc[panel["close"] < vcfg["min_price"], "ticker"].dropna().unique()
    if len(cheap):
        soft.append(f"sub-$1 prices: {', '.join(sorted(cheap))}")

    if not panel.empty:
        last_date = panel["date"].max()
        stale_days = int(vcfg.get("stale_after_days", 30))
        ends = panel.groupby("ticker")["date"].max()
        stale = ends[ends < last_date - pd.Timedelta(days=stale_days)]
        if len(stale):
            soft.append(
                f"{len(stale)} tickers end >{stale_days} days before {last_date.date()} "
                "(investigate terminal events/data gaps): "
                + ", ".join(sorted(stale.index)[:20])
                + ("..." if len(stale) > 20 else "")
            )
    return hard, soft


def main() -> None:
    cfg = load_config()
    panel_path = abspath(cfg["data"]["panel_file"])
    universe_path = abspath(cfg["data"]["universe_file"])
    try:
        panel = pd.read_parquet(panel_path)
    except Exception as exc:
        raise SystemExit(f"Could not read panel {panel_path}: {exc}") from exc
    try:
        universe = pd.read_csv(universe_path)
    except Exception as exc:
        raise SystemExit(f"Could not read universe {universe_path}: {exc}") from exc
    hard, soft = validate(panel, universe, cfg)

    report = abspath("data/processed/validation_report.txt")
    os.makedirs(os.path.dirname(report), exist_ok=True)
    if panel.empty or "date" not in panel or "ticker" not in panel:
        summary = f"Panel: {len(panel):,} rows\n"
    else:
        dates = pd.to_datetime(panel["date"], errors="coerce")
        summary = (
            f"Panel: {len(panel):,} rows, {panel['ticker'].nunique()} tickers, "
            f"{dates.min().date()} to {dates.max().date()}\n"
        )
    temporary = report + ".tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as f:
            f.write(summary + "\n")
            f.write(f"HARD FAILURES ({len(hard)}):\n" + "\n".join(hard or ["none"]) + "\n\n")
            f.write(f"SOFT FLAGS ({len(soft)}):\n" + "\n".join(soft or ["none"]) + "\n")
        os.replace(temporary, report)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

    print(f"Hard failures: {len(hard)}  |  Soft flags: {len(soft)}")
    print(f"Report: {report}")
    if hard:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
