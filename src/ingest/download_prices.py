"""Download and safely refresh daily OHLCV files from Yahoo Finance.

Existing files are validated before being treated as complete.  Fresh files
are skipped; stale files receive an overlapping incremental refresh.  A failed
refresh never overwrites a usable local history, and every decision is written
to an append-only provenance ledger.
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utils.common import (
    abspath,
    load_candidates,
    load_config,
    price_filename,
    yahoo_symbol,
)

VENDOR_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
LOCAL_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]


def _normalise_price_frame(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Validate and normalize a vendor/local frame without discarding rows."""
    if df is None or df.empty:
        raise ValueError(f"{source} is empty")
    missing = sorted(set(LOCAL_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"{source} missing columns: {', '.join(missing)}")
    frame = df[LOCAL_COLUMNS].copy()
    try:
        index = pd.to_datetime(frame.index, errors="raise", utc=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source} has invalid dates: {exc}") from exc
    frame.index = index.tz_localize(None).normalize()
    frame.index.name = "date"
    if frame.index.has_duplicates:
        raise ValueError(f"{source} has duplicate dates")
    if frame.index.isna().any():
        raise ValueError(f"{source} has missing dates")
    if not frame.index.is_monotonic_increasing:
        frame = frame.sort_index()
    invalid = (
        frame[["close", "adj_close", "volume"]].isna().any(axis=1)
        | (frame["close"] <= 0)
        | (frame["adj_close"] <= 0)
        | (frame["volume"] < 0)
    )
    if invalid.any():
        raise ValueError(f"{source} has {invalid.sum()} invalid price/volume rows")
    return frame


def read_price_file(path: str) -> pd.DataFrame:
    try:
        frame = pd.read_parquet(path)
    except Exception as exc:
        raise ValueError(f"could not read existing file: {exc}") from exc
    return _normalise_price_frame(frame, os.path.basename(path))


def download_one(ticker: str, start: str, timeout: int = 30) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("yfinance is not installed; run pip install -r requirements.txt") from exc

    frame = yf.download(
        yahoo_symbol(ticker),
        start=start,
        auto_adjust=False,
        progress=False,
        multi_level_index=False,
        timeout=timeout,
    )
    if frame is None or frame.empty:
        raise ValueError("vendor returned no rows")
    missing = sorted(set(VENDOR_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError("vendor response missing columns: " + ", ".join(missing))
    frame = frame[VENDOR_COLUMNS].copy()
    frame.columns = LOCAL_COLUMNS
    return _normalise_price_frame(frame, f"Yahoo response for {ticker}")


def _write_parquet_atomic(frame: pd.DataFrame, path: str) -> None:
    temporary = path + ".tmp"
    try:
        frame.to_parquet(temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _write_csv_atomic(frame: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + ".tmp"
    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _append_provenance(rows: list[dict], path: str) -> None:
    current = pd.DataFrame(rows)
    if os.path.exists(path):
        try:
            prior = pd.read_csv(path)
        except Exception as exc:
            raise ValueError(f"Could not read existing provenance ledger {path}: {exc}") from exc
        current = pd.concat([prior, current], ignore_index=True)
    _write_csv_atomic(current, path)


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    cfg = load_config()
    download_cfg = cfg.get("download", {})
    stale_after = int(download_cfg.get("stale_after_days", 7))
    overlap = int(download_cfg.get("refresh_overlap_days", 14))
    min_rows = int(download_cfg.get("min_rows", 50))
    timeout = int(download_cfg.get("timeout_seconds", 30))
    required_fresh = set(download_cfg.get("required_fresh_statuses", ["current", "benchmark"]))

    prices_dir = abspath(cfg["data"]["prices_dir"])
    candidates_path = abspath(cfg["data"]["candidates_file"])
    os.makedirs(prices_dir, exist_ok=True)
    candidates = load_candidates(candidates_path)

    # Documented vendor unavailability (data/raw/vendor_unavailable.csv):
    # these tickers STAY in the candidate register (the survivorship hole must
    # remain visible) but get no network attempts. Any preserved local file is
    # still used by the panel builder. Never applies to required-fresh
    # statuses, so a wrongly listed active ticker still fails loudly.
    skip_path = os.path.join(os.path.dirname(prices_dir), "vendor_unavailable.csv")
    vendor_unavailable: set[str] = set()
    if os.path.exists(skip_path):
        skip_frame = pd.read_csv(skip_path)
        if "ticker" not in skip_frame.columns:
            raise SystemExit(f"{skip_path} is missing a 'ticker' column")
        vendor_unavailable = set(skip_frame["ticker"].astype(str))

    run_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    candidate_hash = _sha256(candidates_path)
    try:
        yfinance_version = version("yfinance")
    except PackageNotFoundError:
        yfinance_version = "not-installed"

    failures: list[dict] = []
    provenance: list[dict] = []
    hard_failures: list[str] = []
    counts: dict[str, int] = {}

    for i, row in enumerate(candidates.itertuples(index=False), 1):
        ticker, status = row.ticker, row.status
        path = os.path.join(prices_dir, price_filename(ticker))
        existing: pd.DataFrame | None = None
        existing_error = ""
        if os.path.exists(path):
            try:
                existing = read_price_file(path)
                if len(existing) < min_rows:
                    raise ValueError(f"existing file has only {len(existing)} rows (<{min_rows})")
                if existing.index.max() > today + pd.Timedelta(days=1):
                    raise ValueError(f"existing file ends in the future ({existing.index.max().date()})")
            except ValueError as exc:
                existing_error = str(exc)
                existing = None

        is_fresh = (
            existing is not None
            and (today - existing.index.max()).days <= stale_after
        )
        error = ""
        if existing_error:
            # Never replace an unreadable/invalid user file automatically.  It
            # may be the only copy of the raw observation history.
            final = None
            action = "invalid_existing_preserved"
            error = existing_error
            failures.append({
                "run_utc": run_utc,
                "ticker": ticker,
                "status": status,
                "reason": existing_error,
                "usable_existing_preserved": False,
            })
            hard_failures.append(f"{ticker} ({status}): {existing_error}")
        elif is_fresh:
            final = existing
            action = "skipped_fresh"
        elif ticker in vendor_unavailable and status not in required_fresh:
            # Documented dead end: keep whatever local history exists, make
            # no network attempt, and record the skip in provenance.
            final = existing
            action = "skipped_vendor_unavailable"
        else:
            configured_start = pd.Timestamp(cfg["data"]["start_date"])
            if existing is None:
                refresh_start = configured_start
            else:
                refresh_start = max(
                    configured_start, existing.index.max() - pd.Timedelta(days=overlap)
                )
            try:
                update = download_one(ticker, refresh_start.date().isoformat(), timeout)
                final = (
                    update
                    if existing is None
                    else pd.concat([existing, update]).loc[lambda value: ~value.index.duplicated(keep="last")]
                )
                final = _normalise_price_frame(final.sort_index(), f"merged history for {ticker}")
                if len(final) < min_rows:
                    raise ValueError(f"merged history has only {len(final)} rows (<{min_rows})")
                if (
                    status in required_fresh
                    and (today - final.index.max()).days > stale_after
                ):
                    raise ValueError(
                        f"vendor history remains stale at {final.index.max().date()} "
                        f"(required within {stale_after} calendar days)"
                    )
                _write_parquet_atomic(final, path)
                action = "downloaded" if existing is None else "refreshed"
            except Exception as exc:  # network/vendor exceptions vary by release
                error = str(exc).replace("\n", " ")[:500]
                if existing is not None:
                    final = existing
                    action = "refresh_failed_preserved"
                else:
                    final = None
                    action = "failed"
                reason = "; ".join(value for value in (existing_error, error) if value)
                failures.append({
                    "run_utc": run_utc,
                    "ticker": ticker,
                    "status": status,
                    "reason": reason,
                    "usable_existing_preserved": existing is not None,
                })
                if existing_error or status in required_fresh:
                    hard_failures.append(f"{ticker} ({status}): {reason}")

        counts[action] = counts.get(action, 0) + 1
        provenance.append({
            "run_utc": run_utc,
            "source": "Yahoo Finance via yfinance",
            "yfinance_version": yfinance_version,
            "candidates_sha256": candidate_hash,
            "ticker": ticker,
            "vendor_symbol": yahoo_symbol(ticker),
            "status": status,
            "action": action,
            "rows": 0 if final is None else len(final),
            "first_date": "" if final is None else final.index.min().date().isoformat(),
            "last_date": "" if final is None else final.index.max().date().isoformat(),
            "error": error,
        })
        if i % 25 == 0:
            summary = " ".join(f"{key}={value}" for key, value in sorted(counts.items()))
            print(f"[{i}/{len(candidates)}] {summary}")
            time.sleep(1)

    raw_dir = os.path.dirname(prices_dir)
    failures_path = os.path.join(raw_dir, "download_failures.csv")
    failure_columns = ["run_utc", "ticker", "status", "reason", "usable_existing_preserved"]
    _write_csv_atomic(pd.DataFrame(failures, columns=failure_columns), failures_path)
    provenance_path = os.path.join(raw_dir, "download_provenance.csv")
    _append_provenance(provenance, provenance_path)

    summary = " ".join(f"{key}={value}" for key, value in sorted(counts.items()))
    print(f"\nDone. {summary} failures={len(failures)}")
    print(f"Failures: {failures_path}")
    print(f"Provenance: {provenance_path}")
    if hard_failures:
        preview = "\n".join(f"  - {message}" for message in hard_failures[:20])
        more = "" if len(hard_failures) <= 20 else f"\n  ... and {len(hard_failures) - 20} more"
        raise SystemExit(
            f"{len(hard_failures)} required/unusable downloads failed; local files were preserved:\n"
            + preview
            + more
        )


if __name__ == "__main__":
    main()
