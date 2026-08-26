"""Phase 2 feature engineering.

Principles (see WORKLOG):
  - ALL price-level / multi-day features derive from the cleaned ret_1d via a
    per-ticker compounded price index -- never from raw adj_close ratios, so
    manual exclusions (botched spin-offs etc.) propagate.
  - Features at date t use data through close of t only.
  - Label: 5-day forward return from close(t+1) to close(t+6) -- one full day
    of execution slack, no same-close trading assumption.
  - Time-series features and labels are built on each ticker's complete
    available history.  Annual-universe membership is applied only afterward;
    otherwise rolling windows and forward shifts can bridge membership gaps.
  - Stage 0 (external_v1): every ticker is aligned to the exchange-session
    calendar; features/labels whose windows span an unobserved session are
    invalidated (reviewer round-2 P1).
  - Cross-sectional: features and labels are z-scored per date across that
    year's universe members, winsorized at +/-3 sigma.
  - Rows with complete features remain prediction-eligible even when their
    forward label has not matured yet.

Run from project root:  python -m src.features.build_features
Output: data/processed/features.parquet
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utils.common import load_config, abspath
from src.features.calendar_utils import reindex_to_sessions, valid_window_mask

HORIZON = 5          # forward-return horizon (trading days)
HORIZON_LONG = 21    # variant V3 horizon
EXEC_LAG = 1         # days between signal date and entry
FEATURES = ["mom_5", "mom_21", "mom_63", "mom_126", "mom_126_skip5", "vol_21",
            "volu_z", "rsi_14", "dist_52w_high", "drawdown_63", "beta_63"]
LABELS = ["label_z", "label_alpha_z", "label_21d_z"]
OUTPUT_COLUMNS = ["date", "ticker"] + FEATURES + LABELS

# Stage 0 (external_v1): trailing sessions each feature's window must have
# OBSERVED for the value to be valid. The clean price index fills missing
# sessions with 0% return for continuity, which would otherwise silently
# bridge gaps (reviewer round-2 P1). Windows are conservative: w price points
# require w+1 trailing sessions; mom_126_skip5 uses the full 127 (slightly
# stricter than its exact [t-126, t-5] span -- simpler and never lenient).
_TRAILING_SESSIONS = {
    "mom_5": 6, "mom_21": 22, "mom_63": 64, "mom_126": 127,
    "mom_126_skip5": 127, "vol_21": 21, "volu_z": 63, "rsi_14": 15,
    "dist_52w_high": 253, "drawdown_63": 64, "beta_63": 63,
}
# Forward sessions (t+1 .. t+span) that must be observed for a label at t.
_FORWARD_SESSIONS = {
    "fwd_ret": EXEC_LAG + HORIZON,
    "fwd_ret_alpha": EXEC_LAG + HORIZON,
    "fwd_ret_21": EXEC_LAG + HORIZON_LONG,
}


def _apply_session_validity(frame: pd.DataFrame, observed: pd.Series) -> pd.DataFrame:
    """NaN any feature/label whose window spans an unobserved session."""
    for col, window in _TRAILING_SESSIONS.items():
        invalid = ~valid_window_mask(observed, window)
        frame.loc[invalid, col] = np.nan
    for col, span in _FORWARD_SESSIONS.items():
        # trailing mask at t+span covers sessions [t+1, t+span]; shift back.
        # .eq(True) maps the shifted-in NaN tail to False without the
        # object-dtype fillna downcasting warning.
        fwd_ok = valid_window_mask(observed, span).shift(-span).eq(True)
        frame.loc[~fwd_ok, col] = np.nan
    return frame


def _per_ticker(df: pd.DataFrame, spy_ret: pd.Series) -> pd.DataFrame:
    """Time-series features for one ticker.

    ``df`` must contain one row per date.  Sorting here makes the helper safe
    for callers other than ``main``; duplicate dates are rejected rather than
    silently giving order-dependent rolling features or labels.
    """
    required = {"ret_1d", "dollar_volume"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"ticker history missing columns: {sorted(missing)}")
    if df.index.has_duplicates:
        dupes = df.index[df.index.duplicated()].unique()[:5].tolist()
        raise ValueError(f"duplicate dates in ticker history: {dupes}")
    if spy_ret.index.has_duplicates:
        dupes = spy_ret.index[spy_ret.index.duplicated()].unique()[:5].tolist()
        raise ValueError(f"duplicate dates in SPY history: {dupes}")

    df = df.sort_index(kind="mergesort")
    spy_ret = spy_ret.sort_index()
    r = df["ret_1d"]
    px = (1 + r.fillna(0)).cumprod()          # clean price index

    out = pd.DataFrame(index=df.index)
    for w in (5, 21, 63, 126):
        out[f"mom_{w}"] = px / px.shift(w) - 1
    out["vol_21"] = r.rolling(21).std()

    ldv = np.log1p(df["dollar_volume"])
    out["volu_z"] = (ldv - ldv.rolling(63).mean()) / ldv.rolling(63).std()

    delta = px.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - 100 / (1 + gain / loss)
    # Conventional boundary behavior: no losses means RSI 100; an entirely
    # flat window has neither gains nor losses and is neutral at 50.
    rsi = rsi.mask((loss == 0) & (gain > 0), 100.0)
    rsi = rsi.mask((loss == 0) & (gain == 0), 50.0)
    out["rsi_14"] = rsi

    out["dist_52w_high"] = px / px.rolling(252).max() - 1
    out["drawdown_63"] = px / px.rolling(63).max() - 1

    # 6m momentum skipping the most recent week (reversal decontamination)
    out["mom_126_skip5"] = px.shift(5) / px.shift(126) - 1

    spy = spy_ret.reindex(df.index)
    cov = r.rolling(63).cov(spy)
    var = spy.rolling(63).var()
    out["beta_63"] = cov / var

    # labels: close(t+EXEC_LAG) -> close(t+EXEC_LAG+H), from clean index
    out["fwd_ret"] = px.shift(-(EXEC_LAG + HORIZON)) / px.shift(-EXEC_LAG) - 1
    out["fwd_ret_21"] = px.shift(-(EXEC_LAG + HORIZON_LONG)) / px.shift(-EXEC_LAG) - 1

    # alpha label: strip beta * market move over the same window (V2)
    spy_px = (1 + spy.fillna(0)).cumprod()
    spy_fwd = spy_px.shift(-(EXEC_LAG + HORIZON)) / spy_px.shift(-EXEC_LAG) - 1
    out["fwd_ret_alpha"] = out["fwd_ret"] - out["beta_63"] * spy_fwd
    return out


def _xsection_z(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Per-date cross-sectional z-score, winsorized at +/-3."""
    df = df.copy()

    def z(g: pd.Series) -> pd.Series:
        sd = g.std()
        return ((g - g.mean()) / (sd if sd and sd > 0 else np.nan)).clip(-3, 3)

    df[cols] = df.groupby("date")[cols].transform(z)
    return df


def build_feature_table(panel: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """Build the model-ready feature table without doing file I/O.

    The ordering here is a correctness invariant: calculate every ticker's
    rolling features and forward labels from its full panel history first
    (aligned to the exchange-session calendar, with windows spanning
    unobserved sessions invalidated), then join annual membership, then
    calculate cross-sectional z-scores. Labels are deliberately *not* part of
    row eligibility, so the most recent dates (and securities near the end of
    their data) can still be scored.
    """
    panel_required = {"date", "ticker", "ret_1d", "dollar_volume"}
    universe_required = {"year", "ticker"}
    missing_panel = panel_required.difference(panel.columns)
    missing_universe = universe_required.difference(universe.columns)
    if missing_panel:
        raise ValueError(f"panel missing columns: {sorted(missing_panel)}")
    if missing_universe:
        raise ValueError(f"universe missing columns: {sorted(missing_universe)}")

    panel = panel.copy()
    universe = universe[["year", "ticker"]].copy()
    panel["date"] = pd.to_datetime(panel["date"], errors="raise")
    if panel["date"].isna().any() or panel["ticker"].isna().any():
        raise ValueError("panel contains missing date or ticker keys")

    duplicate_panel = panel.duplicated(["ticker", "date"], keep=False)
    if duplicate_panel.any():
        sample = (panel.loc[duplicate_panel, ["ticker", "date"]]
                  .head(5).to_dict("records"))
        raise ValueError(f"panel contains duplicate (ticker, date) rows: {sample}")

    years = pd.to_numeric(universe["year"], errors="coerce")
    if years.isna().any() or (years % 1 != 0).any() or universe["ticker"].isna().any():
        raise ValueError("universe contains invalid year or ticker keys")
    universe["year"] = years.astype(int)
    duplicate_universe = universe.duplicated(["year", "ticker"], keep=False)
    if duplicate_universe.any():
        sample = (universe.loc[duplicate_universe, ["year", "ticker"]]
                  .head(5).to_dict("records"))
        raise ValueError(f"universe contains duplicate (year, ticker) rows: {sample}")

    spy_rows = panel.loc[panel["ticker"] == "SPY", ["date", "ret_1d"]]
    if spy_rows.empty:
        raise ValueError("SPY missing from panel -- rerun download")
    spy = spy_rows.sort_values("date").set_index("date")["ret_1d"]
    calendar = pd.DatetimeIndex(spy.index.unique()).sort_values()

    # Restrict computation to potential universe members for efficiency, but
    # retain *all dates* for those tickers.  Filtering by (ticker, year) here
    # would corrupt rolling windows, labels, and re-entries after membership
    # gaps.
    member_tickers = set(universe["ticker"])
    histories = panel.loc[panel["ticker"].isin(member_tickers)]
    histories = histories.sort_values(["ticker", "date"], kind="mergesort")

    frames = []
    for ticker, history in histories.groupby("ticker", sort=False):
        indexed = history.set_index("date")
        # Stage 0: align to the exchange-session calendar so rolling windows
        # count sessions, not observed rows. Missing sessions inside the
        # ticker's lifespan become NaN rows; features/labels whose windows
        # span them are invalidated, and the unobserved rows themselves are
        # dropped (no price -> nothing to predict or trade).
        aligned = reindex_to_sessions(indexed, calendar)
        observed = aligned.pop("observed")
        frame = _per_ticker(aligned, spy)
        frame = _apply_session_validity(frame, observed)
        frame = frame.loc[observed]
        frame.index.name = "date"
        frame["ticker"] = ticker
        frames.append(frame.reset_index())

    if not frames:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    full_history_features = pd.concat(frames, ignore_index=True)
    full_history_features["year"] = full_history_features["date"].dt.year
    feats = full_history_features.merge(
        universe,
        on=["year", "ticker"],
        how="inner",
        validate="many_to_one",
    ).drop(columns="year")

    # Eligibility depends only on information available on the signal date.
    # Forward labels are allowed to be missing and are ignored only at model
    # training/evaluation time.
    feats = feats.dropna(subset=FEATURES).copy()
    feats = _xsection_z(
        feats,
        FEATURES + ["fwd_ret", "fwd_ret_alpha", "fwd_ret_21"],
    )
    feats = feats.rename(columns={
        "fwd_ret": "label_z",
        "fwd_ret_alpha": "label_alpha_z",
        "fwd_ret_21": "label_21d_z",
    })
    return (feats[OUTPUT_COLUMNS]
            .sort_values(["date", "ticker"], kind="mergesort")
            .reset_index(drop=True))


def main() -> None:
    cfg = load_config()
    panel = pd.read_parquet(abspath(cfg["data"]["panel_file"]))
    universe = pd.read_csv(abspath(cfg["data"]["universe_file"]))
    feats = build_feature_table(panel, universe)

    out = abspath("data/processed/features.parquet")
    feats.to_parquet(out, index=False)
    labeled = feats["label_z"].notna().sum()
    print(f"Features: {len(feats):,} rows, {feats['ticker'].nunique()} tickers, "
          f"{feats['date'].min().date()} to {feats['date'].max().date()}")
    print(f"Mature 5d labels: {labeled:,}; prediction-only rows: {len(feats) - labeled:,}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
