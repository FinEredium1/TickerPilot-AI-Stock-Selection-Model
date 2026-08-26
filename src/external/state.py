"""Point-in-time state carry-forward for sparse external observations.

Stage 0 of external_v1 (see EXTERNAL_V1_PLAN.md and FEATURES.md §10).

Semantics, frozen here:
  - An observation accepted at timestamp ``a`` becomes AVAILABLE at the first
    session STRICTLY AFTER ``a``'s date (acceptance + 1 session). Weekend /
    after-close acceptances therefore land on the next trading session
    deterministically.
  - Between observations the last available value is carried forward, with an
    ``<col>_age`` companion counting sessions since it became available.
  - Before the first observation, and after ``max_age_sessions`` staleness,
    values are NaN ("unknown"). NaN NEVER means "no event".
  - "Confirmed no event" must arrive as an explicit zero-valued observation
    from the collector; this layer treats it like any other value.
  - Amendments are just later observations: they take effect at their own
    acceptance + 1 session and never rewrite earlier sessions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class StateError(ValueError):
    """Raised when an event table cannot support point-in-time carry-forward."""


def availability_sessions(
    accepted: pd.Series, calendar: pd.DatetimeIndex
) -> pd.Series:
    """Map acceptance timestamps to the first session strictly after them.

    Returns NaT where no such session exists inside the calendar.
    """
    ts = pd.to_datetime(accepted, errors="raise")
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_localize(None)
    # Strictly after the acceptance DATE: an intraday or after-close filing on
    # day d is first tradable at the close of the next session.
    positions = calendar.searchsorted(ts.dt.normalize(), side="right")
    out = pd.Series(pd.NaT, index=ts.index, dtype="datetime64[ns]")
    inside = positions < len(calendar)
    out[inside] = calendar[positions[inside]]
    return out


def carry_forward(
    events: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    value_cols: list[str],
    max_age_sessions: int | None = None,
) -> pd.DataFrame:
    """Expand a sparse event table into a dense per-session state panel.

    ``events`` requires columns: ``ticker``, ``accepted`` (timestamp), and
    ``value_cols``. Output: one row per (session, ticker) from each ticker's
    first availability session to the calendar end, with carried values and
    ``<col>_age`` session counters. Values with age > ``max_age_sessions``
    become NaN (stale state must not masquerade as knowledge).
    """
    required = {"ticker", "accepted", *value_cols}
    missing = required.difference(events.columns)
    if missing:
        raise StateError(f"events missing columns: {sorted(missing)}")
    if events.empty:
        raise StateError("events table is empty")
    if len(calendar) == 0:
        raise StateError("calendar is empty")

    ev = events.copy()
    ev["available"] = availability_sessions(ev["accepted"], calendar)
    dropped_tail = int(ev["available"].isna().sum())
    ev = ev.dropna(subset=["available"])

    frames = []
    for ticker, g in ev.groupby("ticker"):
        # Same availability session: the LAST-accepted observation wins
        # (deterministic; amendments supersede within the day they land).
        g = g.sort_values(["available", "accepted"]).drop_duplicates(
            "available", keep="last"
        )
        first = g["available"].iloc[0]
        span = calendar[calendar >= first]
        state = g.set_index("available")[value_cols].reindex(span)
        fresh = state[value_cols[0]].notna()  # rows where a new obs landed
        # age: sessions since the most recent availability session
        marker = pd.Series(np.where(fresh, np.arange(len(span)), np.nan),
                           index=span).ffill()
        age = pd.Series(np.arange(len(span)), index=span) - marker
        state = state.ffill()
        for col in value_cols:
            state[f"{col}_age"] = age.astype(int)
            if max_age_sessions is not None:
                state.loc[age > max_age_sessions, col] = np.nan
        state["ticker"] = ticker
        frames.append(state.reset_index().rename(columns={"index": "date"}))

    out = pd.concat(frames, ignore_index=True)
    out.attrs["events_dropped_past_calendar_end"] = dropped_tail
    return out
