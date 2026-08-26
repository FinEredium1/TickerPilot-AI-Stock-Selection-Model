"""Combine per-ticker parquet files into one (date, ticker) panel.

Adds dollar_volume and adjusted daily return. Drops obviously bad rows
(zero/negative prices, missing adj_close).

Run from project root:  python -m src.ingest.build_panel
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utils.common import abspath, load_candidates, load_config, price_filename

PRICE_COLUMNS = {"open", "high", "low", "close", "adj_close", "volume"}


def build_panel(prices_dir: str, ticker_by_filename: dict[str, str] | None = None) -> pd.DataFrame:
    frames = []
    for path in sorted(glob.glob(os.path.join(prices_dir, "*.parquet"))):
        filename = os.path.basename(path)
        if ticker_by_filename is not None and filename not in ticker_by_filename:
            raise ValueError(
                f"Orphan price file {filename} is not represented in candidates.csv"
            )
        ticker = (
            ticker_by_filename[filename]
            if ticker_by_filename is not None
            else filename[:-8].replace("_", ".")
        )
        try:
            df = pd.read_parquet(path).reset_index()
        except Exception as exc:
            raise ValueError(f"Could not read price file {path}: {exc}") from exc
        missing = sorted(PRICE_COLUMNS - set(df.columns))
        if missing:
            raise ValueError(f"Price file {path} missing columns: {', '.join(missing)}")
        date_column = "date" if "date" in df.columns else df.columns[0]
        if date_column != "date":
            df = df.rename(columns={date_column: "date"})
        df["ticker"] = ticker
        frames.append(df)
    if not frames:
        raise SystemExit(f"No price files found in {prices_dir}. Run download_prices first.")

    panel = pd.concat(frames, ignore_index=True)
    try:
        panel["date"] = pd.to_datetime(panel["date"], errors="raise", utc=True).dt.tz_localize(None).dt.normalize()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Price files contain invalid dates: {exc}") from exc

    invalid = (
        panel[["date", "ticker", "adj_close", "close", "volume"]].isna().any(axis=1)
        | (panel["close"] <= 0)
        | (panel["adj_close"] <= 0)
        | (panel["volume"] < 0)
    )
    if invalid.any():
        raise ValueError(
            f"Price inputs contain {invalid.sum()} rows with missing/non-positive prices, "
            "missing identifiers, or invalid volume; source files were left unchanged"
        )
    duplicates = panel.duplicated(subset=["date", "ticker"]).sum()
    if duplicates:
        raise ValueError(
            f"Price inputs contain {duplicates} duplicate (date, ticker) rows; "
            "source files were left unchanged"
        )

    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    panel["dollar_volume"] = panel["close"] * panel["volume"]
    panel["ret_1d"] = panel.groupby("ticker")["adj_close"].pct_change(fill_method=None)
    panel.loc[~np.isfinite(panel["ret_1d"]), "ret_1d"] = float("nan")

    # Null out known-bad returns (e.g., botched spin-off adjustments).
    # NOTE: downstream multi-day returns must be compounded from ret_1d,
    # never taken as adj_close ratios, so these exclusions propagate.
    excl_path = os.path.join(os.path.dirname(prices_dir), "manual_exclusions.csv")
    if os.path.exists(excl_path):
        excl = pd.read_csv(excl_path)
        missing = sorted({"ticker", "date"} - set(excl.columns))
        if missing:
            raise ValueError(
                f"manual_exclusions.csv missing columns: {', '.join(missing)}"
            )
        excl["date"] = pd.to_datetime(excl["date"], errors="raise").dt.normalize()
        if excl.duplicated(subset=["ticker", "date"]).any():
            raise ValueError("manual_exclusions.csv contains duplicate (ticker, date) rows")
        keys = set(zip(excl["ticker"], excl["date"]))
        mask = panel.set_index(["ticker", "date"]).index.isin(keys)
        unmatched = len(keys) - mask.sum()
        if unmatched:
            raise ValueError(
                f"manual_exclusions.csv has {unmatched} (ticker, date) keys absent from the panel"
            )
        panel.loc[mask, "ret_1d"] = float("nan")
        print(f"Nulled {mask.sum()} known-bad returns from manual_exclusions.csv")
    return panel


def main() -> None:
    cfg = load_config()
    candidates = load_candidates(abspath(cfg["data"]["candidates_file"]))
    ticker_by_filename = {
        price_filename(ticker): ticker for ticker in candidates["ticker"]
    }
    panel = build_panel(abspath(cfg["data"]["prices_dir"]), ticker_by_filename)
    out = abspath(cfg["data"]["panel_file"])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    temporary = out + ".tmp"
    try:
        panel.to_parquet(temporary, index=False)
        os.replace(temporary, out)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print(f"Panel: {len(panel):,} rows, {panel['ticker'].nunique()} tickers, "
          f"{panel['date'].min().date()} to {panel['date'].max().date()}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
