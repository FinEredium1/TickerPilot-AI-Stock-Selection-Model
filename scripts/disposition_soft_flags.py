"""Machine-readable disposition of validation soft flags (Stage 0 gate).

Reviewer round-2 finding: soft flags (e.g., same-day CRWD -76%, DD +189%,
KLAC -90%) were never dispositioned. This tool classifies every extreme-return
flag with evidence and writes data/raw/soft_flag_dispositions.csv.

Classification logic per (ticker, date) extreme return:
  raw close move = close_t / close_{t-1} - 1   (unadjusted)
  adj move       = adj_close_t / adj_close_{t-1} - 1  (what ret_1d uses)

  - |adj| large but |raw| small  -> ADJUSTMENT_ARTIFACT (bad vendor
    adjustment, like the DHR/Fortive case). Recommended action: add to
    manual_exclusions.csv (use --apply to append automatically).
  - |raw| large and |adj| large, and a same-window re-download from Yahoo
    reproduces the move -> GENUINE_MOVE (documented, no action).
  - |raw| large and |adj| large, but a fresh re-download DISAGREES ->
    VENDOR_ERROR (recommended: refresh that ticker's file).
  - anything else -> NEEDS_REVIEW (manual investigation required).

Run from project root:
    python scripts/disposition_soft_flags.py            # classify + report
    python scripts/disposition_soft_flags.py --apply    # also append
        ADJUSTMENT_ARTIFACT rows to data/raw/manual_exclusions.csv
"""
from __future__ import annotations

import argparse
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils.common import abspath, load_config
from src.utils.manifest import write_manifest

FLAG_RE = re.compile(
    r"extreme return ([+-]\d+(?:\.\d+)?)% (\S+) (\d{4}-\d{2}-\d{2})"
)
BIG = 0.50


def parse_flags(report_path: str) -> list[tuple[str, pd.Timestamp, float]]:
    flags = []
    with open(report_path, encoding="utf-8") as f:
        for line in f:
            m = FLAG_RE.search(line)
            if m:
                flags.append((m.group(2), pd.Timestamp(m.group(3)),
                              float(m.group(1)) / 100.0))
    return flags


def moves(panel: pd.DataFrame, ticker: str, date: pd.Timestamp):
    g = panel[panel["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    i = g.index[g["date"] == date]
    if len(i) == 0 or i[0] == 0:
        return None, None
    i = i[0]
    raw = g.loc[i, "close"] / g.loc[i - 1, "close"] - 1
    adj = g.loc[i, "adj_close"] / g.loc[i - 1, "adj_close"] - 1
    return float(raw), float(adj)


def fresh_check(ticker: str, date: pd.Timestamp) -> float | None:
    """Re-download a short window from Yahoo and return the adj move, or None."""
    try:
        import yfinance as yf
        from src.utils.common import yahoo_symbol
        frame = yf.download(
            yahoo_symbol(ticker),
            start=(date - pd.Timedelta(days=10)).date().isoformat(),
            end=(date + pd.Timedelta(days=6)).date().isoformat(),
            auto_adjust=False, progress=False, multi_level_index=False,
        )
        if frame is None or frame.empty:
            return None
        frame.index = pd.to_datetime(frame.index).tz_localize(None).normalize()
        if date not in frame.index:
            return None
        pos = frame.index.get_loc(date)
        if pos == 0:
            return None
        return float(frame["Adj Close"].iloc[pos] / frame["Adj Close"].iloc[pos - 1] - 1)
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true",
                        help="append ADJUSTMENT_ARTIFACT rows to manual_exclusions.csv")
    args = parser.parse_args()

    cfg = load_config()
    panel = pd.read_parquet(abspath(cfg["data"]["panel_file"]))
    panel["date"] = pd.to_datetime(panel["date"])
    report_path = abspath("data/processed/validation_report.txt")
    flags = parse_flags(report_path)
    if not flags:
        raise SystemExit(f"No extreme-return flags parsed from {report_path}")

    rows = []
    for ticker, date, flagged in flags:
        raw, adj = moves(panel, ticker, date)
        if raw is None:
            rows.append(dict(ticker=ticker, date=date.date(), flagged_ret=flagged,
                             raw_move=None, adj_move=None, fresh_adj_move=None,
                             classification="NEEDS_REVIEW",
                             evidence="no prior row in panel"))
            continue
        if abs(adj) >= BIG and abs(raw) < BIG / 2:
            rows.append(dict(ticker=ticker, date=date.date(), flagged_ret=flagged,
                             raw_move=round(raw, 4), adj_move=round(adj, 4),
                             fresh_adj_move=None,
                             classification="ADJUSTMENT_ARTIFACT",
                             evidence="adjusted move extreme while raw close moved "
                                      "normally -> vendor adjustment error"))
            continue
        fresh = fresh_check(ticker, date)
        if fresh is not None and abs(fresh - adj) < 0.05:
            cls, ev = "GENUINE_MOVE", "fresh Yahoo re-download reproduces the move"
        elif fresh is not None:
            cls, ev = "VENDOR_ERROR", (f"fresh re-download shows {fresh:+.1%} vs "
                                       f"stored {adj:+.1%} -> refresh this ticker")
        else:
            cls, ev = "NEEDS_REVIEW", "fresh re-download unavailable"
        rows.append(dict(ticker=ticker, date=date.date(), flagged_ret=flagged,
                         raw_move=round(raw, 4), adj_move=round(adj, 4),
                         fresh_adj_move=None if fresh is None else round(fresh, 4),
                         classification=cls, evidence=ev))

    out = pd.DataFrame(rows)
    out_path = abspath("data/raw/soft_flag_dispositions.csv")
    out.to_csv(out_path, index=False)
    print(out.to_string(index=False))
    print(f"\nSaved {out_path}")

    artifacts = out[out["classification"] == "ADJUSTMENT_ARTIFACT"]
    if args.apply and not artifacts.empty:
        excl_path = abspath("data/raw/manual_exclusions.csv")
        excl = pd.read_csv(excl_path)
        added = 0
        for _, r in artifacts.iterrows():
            key = (r["ticker"], str(r["date"]))
            existing = set(zip(excl["ticker"], excl["date"].astype(str)))
            if key not in existing:
                excl.loc[len(excl)] = {
                    "ticker": r["ticker"], "date": str(r["date"]),
                    "reason": f"soft-flag disposition {pd.Timestamp.utcnow().date()}: "
                              f"adj move {r['adj_move']:+.1%} vs raw {r['raw_move']:+.1%} "
                              "(vendor adjustment error)",
                }
                added += 1
        excl.to_csv(excl_path, index=False)
        print(f"Appended {added} exclusion(s) to manual_exclusions.csv "
              "-> rerun run_phase1.py to rebuild the panel")
    elif not artifacts.empty:
        print(f"\n{len(artifacts)} ADJUSTMENT_ARTIFACT row(s) found. "
              "Rerun with --apply to add them to manual_exclusions.csv.")

    write_manifest("soft_flag_dispositions",
                   inputs=["data/processed/validation_report.txt",
                           cfg["data"]["panel_file"]],
                   outputs=["data/raw/soft_flag_dispositions.csv"])


if __name__ == "__main__":
    main()
