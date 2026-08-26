"""Performance metrics for daily return series."""
from __future__ import annotations

import numpy as np
import pandas as pd

TDAYS = 252


def _validated_series(r: pd.Series) -> pd.Series:
    if not isinstance(r, pd.Series):
        r = pd.Series(r, dtype=float)
    out = r.astype(float)
    if out.empty:
        return out
    if out.isna().any() or not np.isfinite(out.to_numpy()).all():
        raise ValueError("return series contains missing or non-finite values")
    if (out < -1.0).any():
        raise ValueError("return series contains a return below -100%")
    return out


def perf_stats(r: pd.Series) -> dict:
    r = _validated_series(r)
    if r.empty:
        return {key: np.nan for key in ("CAGR", "Vol", "Sharpe", "MaxDD", "Total")}

    wealth = (1.0 + r).cumprod()
    years = len(r) / TDAYS
    terminal = float(wealth.iloc[-1])
    if years > 0 and terminal > 0:
        cagr = terminal ** (1.0 / years) - 1.0
    elif terminal == 0:
        cagr = -1.0
    else:
        cagr = np.nan

    std = float(r.std())
    vol = std * np.sqrt(TDAYS) if np.isfinite(std) else np.nan
    sharpe = float(r.mean()) / std * np.sqrt(TDAYS) if std > 0 else np.nan

    # Include the initial $1 of capital.  Without this point an immediate loss
    # incorrectly appears to have zero drawdown because the first lower NAV is
    # treated as the historical peak.
    wealth_with_initial = np.concatenate(([1.0], wealth.to_numpy(dtype=float)))
    running_peak = np.maximum.accumulate(wealth_with_initial)
    drawdowns = wealth_with_initial / running_peak - 1.0
    max_drawdown = float(drawdowns.min())
    return {
        "CAGR": cagr,
        "Vol": vol,
        "Sharpe": sharpe,
        "MaxDD": max_drawdown,
        "Total": terminal - 1.0,
    }


def by_year(r: pd.Series) -> pd.Series:
    r = _validated_series(r)
    if r.empty:
        return pd.Series(dtype=float)
    if not isinstance(r.index, pd.DatetimeIndex):
        raise ValueError("by_year requires a DatetimeIndex")
    return r.groupby(r.index.year).apply(lambda g: (1.0 + g).prod() - 1.0)


def report_line(name: str, r: pd.Series) -> str:
    s = perf_stats(r)
    return (f"{name:<28} CAGR {s['CAGR']:+7.2%}  Vol {s['Vol']:6.2%}  "
            f"Sharpe {s['Sharpe']:+5.2f}  MaxDD {s['MaxDD']:+7.2%}  "
            f"Total {s['Total']:+8.2%}")


def hac_mean_t(r: pd.Series, max_lag: int = 5) -> float:
    """Newey-West t-statistic for the mean of serially dependent returns."""
    r = _validated_series(r)
    if not isinstance(max_lag, (int, np.integer)) or max_lag < 0:
        raise ValueError("max_lag must be a non-negative integer")
    if len(r) < 2:
        return np.nan

    values = r.to_numpy(dtype=float)
    demeaned = values - values.mean()
    n_obs = len(values)
    lag_limit = min(max_lag, n_obs - 1)
    long_run_variance = float(demeaned @ demeaned / n_obs)
    for lag in range(1, lag_limit + 1):
        weight = 1.0 - lag / (lag_limit + 1.0)
        autocovariance = float(demeaned[lag:] @ demeaned[:-lag] / n_obs)
        long_run_variance += 2.0 * weight * autocovariance

    variance_of_mean = long_run_variance / n_obs
    if not np.isfinite(variance_of_mean) or variance_of_mean <= 0:
        return np.nan
    return float(values.mean() / np.sqrt(variance_of_mean))


def active_stats(
    strategy: pd.Series, benchmark: pd.Series, hac_lag: int = 5
) -> dict[str, float]:
    """Return paired benchmark-relative statistics on one exact date index."""
    strategy = _validated_series(strategy)
    benchmark = _validated_series(benchmark)
    if not strategy.index.equals(benchmark.index):
        raise ValueError("strategy and benchmark must have identical indexes")
    if strategy.empty:
        return {
            key: np.nan
            for key in ("ActiveAnn", "TrackingError", "InformationRatio", "HACMeanT")
        }

    active = strategy - benchmark
    std = float(active.std())
    tracking_error = std * np.sqrt(TDAYS) if np.isfinite(std) else np.nan
    active_annual = float(active.mean()) * TDAYS
    information_ratio = active_annual / tracking_error if tracking_error > 0 else np.nan
    return {
        "ActiveAnn": active_annual,
        "TrackingError": tracking_error,
        "InformationRatio": information_ratio,
        "HACMeanT": hac_mean_t(active, hac_lag),
    }


def active_report_line(
    name: str,
    strategy: pd.Series,
    benchmark: pd.Series,
    hac_lag: int = 5,
) -> str:
    """Format paired active-return statistics for the Phase 3 report."""
    stats = active_stats(strategy, benchmark, hac_lag)
    return (
        f"{name:<32} active ann {stats['ActiveAnn']:+7.2%}  "
        f"tracking err {stats['TrackingError']:6.2%}  "
        f"IR {stats['InformationRatio']:+5.2f}  "
        f"HAC({hac_lag}) mean-t {stats['HACMeanT']:+5.2f}"
    )


def year_table(series: dict[str, pd.Series]) -> str:
    df = pd.DataFrame({key: by_year(value) for key, value in series.items()})
    formatted = df.apply(
        lambda column: column.map(
            lambda value: f"{value:+.1%}" if pd.notna(value) else "n/a"
        )
    )
    return formatted.to_string()
