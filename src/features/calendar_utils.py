"""Exchange-session calendar utilities (Stage 0 of external_v1).

Fixes reviewer round-2 P1: rolling windows previously counted each ticker's
*observed rows*, so a genuinely missing session silently stretched a
126-row window across more than 126 sessions. Here every ticker is reindexed
to the canonical session calendar (the configured calendar ticker, SPY), and
a window is VALID only if every session it spans was observed for that
ticker. Invalid windows produce NaN features — "unknown", never a silently
distorted value.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class CalendarError(ValueError):
    """Raised when a session calendar cannot support the requested operation."""


def session_calendar(panel: pd.DataFrame, calendar_ticker: str = "SPY") -> pd.DatetimeIndex:
    """Return the sorted, unique session calendar from the calendar ticker."""
    required = {"date", "ticker"}
    missing = required.difference(panel.columns)
    if missing:
        raise CalendarError(f"panel missing columns: {sorted(missing)}")
    dates = pd.to_datetime(
        panel.loc[panel["ticker"] == calendar_ticker, "date"], errors="raise"
    )
    if dates.empty:
        raise CalendarError(f"calendar ticker {calendar_ticker} absent from panel")
    calendar = pd.DatetimeIndex(dates.unique()).sort_values()
    if calendar.has_duplicates:
        raise CalendarError("session calendar contains duplicates")
    return calendar


def reindex_to_sessions(
    history: pd.DataFrame, calendar: pd.DatetimeIndex
) -> pd.DataFrame:
    """Reindex one ticker's history (indexed by date) onto the full calendar.

    Returns the history with one row per session between the ticker's first
    and last observation (missing sessions become NaN rows) plus a boolean
    ``observed`` column. Sessions outside the ticker's own lifespan are NOT
    included — absence before listing / after delisting is not a "gap".
    """
    if history.index.has_duplicates:
        dupes = history.index[history.index.duplicated()].unique()[:5].tolist()
        raise CalendarError(f"duplicate dates in ticker history: {dupes}")
    idx = pd.DatetimeIndex(pd.to_datetime(history.index)).sort_values()
    off_calendar = idx.difference(calendar)
    if len(off_calendar):
        sample = ", ".join(str(d.date()) for d in off_calendar[:5])
        raise CalendarError(f"ticker has dates absent from the session calendar: {sample}")

    span = calendar[(calendar >= idx.min()) & (calendar <= idx.max())]
    out = history.reindex(span)
    out["observed"] = out.index.isin(idx)
    return out


def valid_window_mask(observed: pd.Series, window: int) -> pd.Series:
    """True where the trailing ``window`` sessions (inclusive) are all observed.

    ``observed`` must be indexed by consecutive calendar sessions (the output
    of :func:`reindex_to_sessions`). The first ``window - 1`` sessions are
    False (insufficient span), matching NaN warm-up semantics.
    """
    if not isinstance(window, (int, np.integer)) or window <= 0:
        raise ValueError("window must be a positive integer")
    obs = observed.astype(bool)
    return obs.rolling(window, min_periods=window).min().fillna(0).astype(bool)


def coverage_report(
    panel: pd.DataFrame, calendar: pd.DatetimeIndex
) -> pd.DataFrame:
    """Per-ticker session coverage: first/last session, observed, missing.

    Missing counts only sessions INSIDE the ticker's own lifespan.
    """
    rows = []
    for ticker, g in panel.groupby("ticker"):
        dates = pd.DatetimeIndex(pd.to_datetime(g["date"]).unique())
        span = calendar[(calendar >= dates.min()) & (calendar <= dates.max())]
        rows.append({
            "ticker": ticker,
            "first_session": dates.min(),
            "last_session": dates.max(),
            "observed": len(dates),
            "span_sessions": len(span),
            "missing_inside_span": len(span) - len(dates),
        })
    return pd.DataFrame(rows).sort_values(
        "missing_inside_span", ascending=False
    ).reset_index(drop=True)
