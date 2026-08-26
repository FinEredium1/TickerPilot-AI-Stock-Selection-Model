"""Walk-forward ridge: baseline + pre-registered variants.

Variants (pre-registered 2026-06-10 after feature-IC diagnostics, BEFORE
seeing any variant results -- see WORKLOG):

  BASE  all 11 original features, 5d label            (already run: IC -0.005)
  V1    focused features [mom_126_skip5, mom_5, vol_21, beta_63], 5d label
  V2    focused features, beta-stripped alpha label, 5d horizon
  V3    focused features, 21d label

Scheme per variant: train trailing 756d, refit every 21d, GAP between train
end and prediction start = label horizon + exec lag (no label overlap).
Lambda picked by rank IC on last 126d of train window (inner validation),
with the same label-horizon purge between the inner fit and validation sets.

Outputs per variant:
  data/processed/predictions_<name>.parquet
  appended block in data/processed/ic_report.txt

Run from project root:  python -m src.models.baseline
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utils.common import load_config, abspath
from src.features.build_features import FEATURES, HORIZON, HORIZON_LONG, EXEC_LAG

TRAIN_DAYS = 756
STEP_DAYS = 21
VAL_DAYS = 126
LAMBDAS = [0.1, 1.0, 10.0, 100.0, 1000.0]

FOCUSED = ["mom_126_skip5", "mom_5", "vol_21", "beta_63"]
VARIANTS = {
    "base": {"features": FEATURES, "label": "label_z", "gap": HORIZON + EXEC_LAG},
    "v1_focused": {"features": FOCUSED, "label": "label_z", "gap": HORIZON + EXEC_LAG},
    "v2_alpha": {"features": FOCUSED, "label": "label_alpha_z", "gap": HORIZON + EXEC_LAG},
    "v3_21d": {"features": FOCUSED, "label": "label_21d_z", "gap": HORIZON_LONG + EXEC_LAG},
}


def ridge_fit(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    d = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ y)


def daily_ic(df: pd.DataFrame, label: str) -> pd.Series:
    """Spearman-like daily rank IC using at least 20 observed pairs.

    Prediction output intentionally contains rows whose labels have not yet
    matured.  Count complete score/label pairs, not total group rows, so those
    rows cannot accidentally satisfy the minimum cross-section requirement.
    """
    required = {"date", "score", label}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"daily_ic missing columns: {sorted(missing)}")

    values = {}
    for date, group in df.groupby("date", sort=True):
        paired = (group[["score", label]]
                  .replace([np.inf, -np.inf], np.nan)
                  .dropna())
        if len(paired) < 20:
            continue
        score_rank = paired["score"].rank()
        label_rank = paired[label].rank()
        if score_rank.nunique() < 2 or label_rank.nunique() < 2:
            continue
        corr = score_rank.corr(label_rank)
        if pd.notna(corr):
            values[date] = corr

    if not values:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], name="date"), name="ic")
    result = pd.Series(values, dtype=float, name="ic")
    result.index = pd.DatetimeIndex(pd.to_datetime(result.index), name="date")
    return result.sort_index()


def walk_forward(feats: pd.DataFrame, features: list[str], label: str,
                 gap: int) -> pd.DataFrame:
    """Fit only on matured labels and score every feature-eligible test row."""
    required = {"date", "ticker", label, *features}
    missing = required.difference(feats.columns)
    if missing:
        raise ValueError(f"walk_forward missing columns: {sorted(missing)}")
    if gap < 0:
        raise ValueError("gap must be non-negative")
    if TRAIN_DAYS <= VAL_DAYS + gap:
        raise ValueError("TRAIN_DAYS must exceed VAL_DAYS + gap for inner purging")

    feats = feats.copy()
    feats["date"] = pd.to_datetime(feats["date"], errors="raise")
    duplicate_rows = feats.duplicated(["date", "ticker"], keep=False)
    if duplicate_rows.any():
        sample = (feats.loc[duplicate_rows, ["date", "ticker"]]
                  .head(5).to_dict("records"))
        raise ValueError(f"duplicate feature (date, ticker) rows: {sample}")

    # Feature availability determines prediction eligibility.  Label
    # availability is applied only to each historical training slice.
    feats[features + [label]] = feats[features + [label]].replace(
        [np.inf, -np.inf], np.nan
    )
    eligible = feats.dropna(subset=features).copy()
    dates = np.sort(eligible["date"].dropna().unique())
    preds = []
    i = TRAIN_DAYS + gap
    while i < len(dates):
        train_dates = dates[i - TRAIN_DAYS - gap: i - gap]
        test_dates = dates[i: i + STEP_DAYS]
        tr = eligible[eligible["date"].isin(train_dates)].dropna(subset=[label])
        te = eligible[eligible["date"].isin(test_dates)]
        if te.empty:
            break
        if tr.empty:
            i += STEP_DAYS
            continue

        val_dates = train_dates[-VAL_DAYS:]
        # Purge observations whose forward labels can overlap the first inner
        # validation date.  The purged dates remain usable in the final outer
        # fit because that fit is separately purged from the test period.
        fit_dates = train_dates[:-(VAL_DAYS + gap)]
        fit = tr[tr["date"].isin(fit_dates)]
        val = tr[tr["date"].isin(val_dates)].copy()
        if fit.empty:
            i += STEP_DAYS
            continue

        best_lam, best_ic = LAMBDAS[0], -np.inf
        for lam in LAMBDAS:
            w = ridge_fit(fit[features].values, fit[label].values, lam)
            val["score"] = val[features].values @ w
            ic = daily_ic(val, label).mean()
            if np.isfinite(ic) and ic > best_ic:
                best_ic, best_lam = ic, lam

        w = ridge_fit(tr[features].values, tr[label].values, best_lam)
        te = te.copy()
        te["score"] = te[features].values @ w
        te["lambda"] = best_lam
        preds.append(te[["date", "ticker", "score", label, "lambda"]]
                     .rename(columns={label: "label"}))
        i += STEP_DAYS

    if not preds:
        return pd.DataFrame(columns=["date", "ticker", "score", "label", "lambda"])
    return pd.concat(preds, ignore_index=True)


def _t_stat(values: pd.Series) -> float:
    """Return a conventional one-sample t-stat, or NaN when undefined."""
    if len(values) < 2:
        return float("nan")
    sd = values.std()
    if not np.isfinite(sd) or sd <= 0:
        return float("nan")
    return float(values.mean() / sd * np.sqrt(len(values)))


def _fmt_number(value: float, digits: int = 2) -> str:
    return f"{value:+.{digits}f}" if np.isfinite(value) else "n/a"


def report_block(name: str, preds: pd.DataFrame, stride: int = 5) -> str:
    if stride <= 0:
        raise ValueError("stride must be positive")
    if preds.empty:
        return "\n".join([f"--- {name} ---", "no predictions", ""])

    preds = preds.rename(columns={"label": "label_z"})
    ic = daily_ic(preds, "label_z")
    t_stat = _t_stat(ic)

    # Honest t-stat: overlapping labels autocorrelate daily ICs and inflate
    # the naive t.  Report every possible non-overlapping offset rather than
    # choosing whichever weekday/offset happens to occupy position zero.
    offset_samples = [ic.iloc[offset::stride] for offset in range(stride)]
    offset_t = np.array([_t_stat(sample) for sample in offset_samples])
    finite_offset_t = offset_t[np.isfinite(offset_t)]
    if len(finite_offset_t):
        offset_summary = (
            f"median {_fmt_number(float(np.median(finite_offset_t)))}   "
            f"range [{_fmt_number(float(finite_offset_t.min()))}, "
            f"{_fmt_number(float(finite_offset_t.max()))}]"
        )
    else:
        offset_summary = "n/a"

    mean_ic = float(ic.mean()) if len(ic) else float("nan")
    positive_share = float((ic > 0).mean()) if len(ic) else float("nan")
    mean_ic_text = _fmt_number(mean_ic, 4)
    positive_text = f"{positive_share:.1%}" if np.isfinite(positive_share) else "n/a"
    by_year = "  ".join(
        f"{year}:{group.mean():+.3f}" for year, group in ic.groupby(ic.index.year)
    ) or "n/a"

    lines = [
        f"--- {name} ---",
        f"period {preds['date'].min().date()} to {preds['date'].max().date()}, {len(ic)} days",
        f"mean IC {mean_ic_text}   t-stat(naive) {_fmt_number(t_stat)}   "
        f"%IC>0 {positive_text}",
        f"t-stat(non-overlap, all {stride} offsets): {offset_summary}",
        "by year: " + by_year,
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    load_config()
    feats = pd.read_parquet(abspath("data/processed/features.parquet"))
    feats["date"] = pd.to_datetime(feats["date"])

    blocks = []
    for name, v in VARIANTS.items():
        print(f"\n=== {name}: features={v['features']} label={v['label']} ===")
        preds = walk_forward(feats, v["features"], v["label"], v["gap"])
        preds.to_parquet(abspath(f"data/processed/predictions_{name}.parquet"), index=False)
        stride = HORIZON_LONG if v["label"] == "label_21d_z" else HORIZON
        block = report_block(name, preds, stride)
        print(block)
        blocks.append(block)

    with open(abspath("data/processed/ic_report.txt"), "w") as f:
        f.write("\n".join(blocks))


if __name__ == "__main__":
    main()
