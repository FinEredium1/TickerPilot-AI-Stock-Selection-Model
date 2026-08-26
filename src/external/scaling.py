"""Expanding-training-window scaling for sparse external features.

Reviewer §10.7 (FEATURES.md): dense continuous fields may use per-date
cross-sectional z-scores, but SPARSE indicators/counts must be scaled from
the expanding TRAINING window only. Z-scoring a date's cross-section when one
stock has an event and 399 don't manufactures a huge positive exposure for
the event stock and small negatives for everyone else — the scale becomes a
function of event frequency, not information.

Usage inside walk-forward: for each fit window, ``stats = compute_train_stats
(train_df, cols)`` then apply to fit, validation, and test slices alike.
Stats never see any row dated at or after the first prediction date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class ScalingError(ValueError):
    """Raised when scaling statistics cannot be computed safely."""


def compute_train_stats(
    train: pd.DataFrame, cols: list[str], min_observations: int = 50
) -> dict[str, tuple[float, float]]:
    """Robust location/scale (median, MAD-derived sigma) per column from the
    training slice only. Columns with too few finite observations or zero
    dispersion get scale=None, meaning "pass through centered only".
    """
    missing = set(cols).difference(train.columns)
    if missing:
        raise ScalingError(f"train slice missing columns: {sorted(missing)}")
    stats: dict[str, tuple[float, float]] = {}
    for col in cols:
        values = pd.to_numeric(train[col], errors="coerce")
        values = values[np.isfinite(values)]
        if len(values) < min_observations:
            stats[col] = (0.0, np.nan)   # insufficient history: no scaling
            continue
        median = float(values.median())
        mad = float((values - median).abs().median())
        sigma = 1.4826 * mad
        if sigma <= 0:
            # Degenerate (e.g., an indicator that is almost always zero in
            # training): center on the median, do not divide.
            stats[col] = (median, np.nan)
        else:
            stats[col] = (median, sigma)
    return stats


def apply_stats(
    df: pd.DataFrame,
    stats: dict[str, tuple[float, float]],
    clip: float = 5.0,
) -> pd.DataFrame:
    """Apply frozen training stats to any slice. NaN stays NaN (unknown)."""
    out = df.copy()
    for col, (location, scale) in stats.items():
        values = pd.to_numeric(out[col], errors="coerce")
        if np.isfinite(scale):
            out[col] = ((values - location) / scale).clip(-clip, clip)
        else:
            out[col] = (values - location).clip(-clip, clip)
    return out
