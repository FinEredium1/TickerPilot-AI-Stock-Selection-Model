"""Shared helpers for configuration, paths, and candidate metadata."""
import os
import re
from datetime import date

import pandas as pd
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_CONFIG = os.path.join(ROOT, "configs", "default.yaml")

_REQUIRED_DATA_KEYS = {
    "start_date", "candidates_file", "prices_dir", "panel_file", "universe_file",
}
_TICKER_RE = re.compile(r"^[A-Za-z0-9^][A-Za-z0-9.^_=+-]*$")
_STATUS_RE = re.compile(r"^[a-z][a-z0-9_-]*$")


def load_config(path: str | None = None) -> dict:
    """Load and minimally validate the shipped YAML configuration.

    Relative paths inside the configuration are deliberately resolved by
    :func:`abspath`, against ``code/`` rather than the caller's working
    directory.  An explicitly supplied config path remains caller-relative.
    """
    path = os.path.abspath(path or DEFAULT_CONFIG)
    try:
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Configuration file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"Malformed YAML configuration {path}: {exc}") from exc

    if not isinstance(cfg, dict):
        raise ValueError(f"Configuration {path} must contain a YAML mapping")
    for section in ("data", "universe", "validation"):
        if not isinstance(cfg.get(section), dict):
            raise ValueError(f"Configuration {path} is missing mapping section '{section}'")

    missing = sorted(_REQUIRED_DATA_KEYS - set(cfg["data"]))
    if missing:
        raise ValueError(f"Configuration {path} is missing data keys: {', '.join(missing)}")
    for key in _REQUIRED_DATA_KEYS:
        if not isinstance(cfg["data"][key], str) or not cfg["data"][key].strip():
            raise ValueError(f"Configuration data.{key} must be a non-empty string")
    try:
        date.fromisoformat(cfg["data"]["start_date"])
    except ValueError as exc:
        raise ValueError("Configuration data.start_date must use YYYY-MM-DD") from exc

    for key in ("first_year", "top_n", "min_trading_days"):
        value = cfg["universe"].get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"Configuration universe.{key} must be a positive integer")

    coverage = cfg["validation"].get("min_universe_coverage", 0.95)
    if not isinstance(coverage, (int, float)) or isinstance(coverage, bool) or not 0 < coverage <= 1:
        raise ValueError("Configuration validation.min_universe_coverage must be in (0, 1]")
    for key in ("max_abs_daily_return", "min_price"):
        value = cfg["validation"].get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"Configuration validation.{key} must be a positive number")
    stale_validation = cfg["validation"].get("stale_after_days", 30)
    if (
        not isinstance(stale_validation, int)
        or isinstance(stale_validation, bool)
        or stale_validation <= 0
    ):
        raise ValueError("Configuration validation.stale_after_days must be a positive integer")
    calendar_ticker = cfg["validation"].get("calendar_ticker", "SPY")
    if not isinstance(calendar_ticker, str) or not _TICKER_RE.fullmatch(calendar_ticker):
        raise ValueError("Configuration validation.calendar_ticker must be a valid ticker")

    download = cfg.get("download", {})
    if not isinstance(download, dict):
        raise ValueError(f"Configuration {path} section 'download' must be a mapping")
    for key in ("stale_after_days", "refresh_overlap_days", "min_rows", "timeout_seconds"):
        value = download.get(key)
        if value is not None and (
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
        ):
            raise ValueError(f"Configuration download.{key} must be a positive integer")
    statuses = download.get("required_fresh_statuses", [])
    if not isinstance(statuses, list) or any(
        not isinstance(value, str) or not _STATUS_RE.fullmatch(value) for value in statuses
    ):
        raise ValueError(
            "Configuration download.required_fresh_statuses must be a list of lowercase statuses"
        )
    return cfg


def abspath(rel: str) -> str:
    """Resolve a config-relative path against the project root."""
    return rel if os.path.isabs(rel) else os.path.join(ROOT, rel)


def price_filename(ticker: str) -> str:
    """Return the backwards-compatible local filename for a candidate ticker."""
    return f"{ticker.replace('.', '_')}.parquet"


def load_candidates(path: str) -> pd.DataFrame:
    """Read candidate metadata and reject ambiguous or unsafe rows.

    Status is intentionally metadata rather than a hard-coded vendor taxonomy,
    but it must be a lowercase token.  ``benchmark`` is the one status with
    pipeline semantics; every other valid status is considered investable.
    """
    try:
        candidates = pd.read_csv(path, dtype={"ticker": "string", "status": "string"})
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Candidates file not found: {path}") from exc
    except Exception as exc:  # pandas parser errors vary across versions
        raise ValueError(f"Could not parse candidates file {path}: {exc}") from exc

    missing = [name for name in ("ticker", "status") if name not in candidates.columns]
    if missing:
        raise ValueError(f"Candidates file {path} is missing columns: {', '.join(missing)}")
    if candidates.empty:
        raise ValueError(f"Candidates file {path} contains no rows")

    for column in ("ticker", "status"):
        missing_rows = candidates.index[candidates[column].isna()].tolist()
        if missing_rows:
            rows = ", ".join(str(row + 2) for row in missing_rows[:10])
            raise ValueError(f"Candidates file {path} has missing {column} at CSV row(s) {rows}")
        values = candidates[column].astype(str)
        whitespace_rows = candidates.index[values != values.str.strip()].tolist()
        if whitespace_rows:
            rows = ", ".join(str(row + 2) for row in whitespace_rows[:10])
            raise ValueError(
                f"Candidates file {path} has leading/trailing whitespace in {column} "
                f"at CSV row(s) {rows}"
            )
        candidates[column] = values

    invalid_tickers = candidates.loc[
        ~candidates["ticker"].map(lambda value: bool(_TICKER_RE.fullmatch(value))), "ticker"
    ].tolist()
    if invalid_tickers:
        raise ValueError(
            f"Candidates file {path} has malformed/unsafe ticker(s): "
            + ", ".join(invalid_tickers[:10])
        )
    invalid_statuses = sorted({
        value for value in candidates["status"] if not _STATUS_RE.fullmatch(value)
    })
    if invalid_statuses:
        raise ValueError(
            f"Candidates file {path} has malformed status value(s): "
            + ", ".join(invalid_statuses[:10])
            + "; use lowercase letters, digits, '_' or '-'"
        )

    duplicate_tickers = candidates.loc[
        candidates["ticker"].str.upper().duplicated(keep=False), "ticker"
    ].tolist()
    if duplicate_tickers:
        raise ValueError(
            f"Candidates file {path} has duplicate ticker(s): "
            + ", ".join(sorted(set(duplicate_tickers)))
        )

    filenames = candidates["ticker"].map(price_filename)
    collisions = candidates.loc[filenames.duplicated(keep=False), "ticker"].tolist()
    if collisions:
        raise ValueError(
            "Candidate tickers map to the same local price filename: "
            + ", ".join(sorted(collisions))
        )
    return candidates


def yahoo_symbol(ticker: str) -> str:
    """Map index-style tickers to Yahoo format (BRK.B -> BRK-B)."""
    return ticker.replace(".", "-")
