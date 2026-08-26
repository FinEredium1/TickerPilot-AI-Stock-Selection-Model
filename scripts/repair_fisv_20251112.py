"""One-shot documented repair: insert FISV's missing 2025-11-12 session.

Context (WORKLOG "Corrected-rerun data repairs"): Fiserv transferred its
listing NYSE -> Nasdaq on 2025-11-11 (ticker FI -> FISV). Yahoo's stitched
series permanently drops the 2025-11-12 session; the stock traded normally.

Second source: Robinhood daily historicals (split-adjusted), retrieved
2026-07-07 via connector. Cross-checks performed at retrieval time:
Robinhood closes on 2025-11-10 (63.80), 2025-11-11 (64.26) and 2025-11-13
(64.53) match Yahoo's series to the cent. Stooq was unavailable (403/404).

The inserted bar (Robinhood, regular session):
    2025-11-12  open 64.20  high 64.87  low 63.11  close 64.38  vol 6,244,651

Safety checks (script aborts, changing nothing, if any fails):
  1. Target date absent from the local file.
  2. The reference closes above still match the local file within 0.5%.
  3. Yahoo's close == adj_close in the surrounding window (no adjustment
     factor active), so adj_close := close is exact. FISV pays no dividend.

Run from project root:  python scripts/repair_fisv_20251112.py
Then rerun: python run_phase1.py && python run_phase2.py && python run_phase3.py
"""
import os
import sys
from datetime import datetime, timezone

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils.common import abspath, load_config

TICKER = "FISV"
TARGET = pd.Timestamp("2025-11-12")
BAR = {"open": 64.20, "high": 64.87, "low": 63.11, "close": 64.38,
       "adj_close": 64.38, "volume": 6244651.0}
REFERENCE_CLOSES = {          # Robinhood closes on adjacent sessions
    pd.Timestamp("2025-11-10"): 63.80,
    pd.Timestamp("2025-11-11"): 64.26,
    pd.Timestamp("2025-11-13"): 64.53,
}
SOURCE = "Robinhood daily historicals via connector, retrieved 2026-07-07"
TOLERANCE = 0.005


def main() -> None:
    cfg = load_config()
    path = os.path.join(abspath(cfg["data"]["prices_dir"]), f"{TICKER}.parquet")
    local = pd.read_parquet(path)
    local.index = pd.to_datetime(local.index).tz_localize(None).normalize()

    if TARGET in local.index:
        raise SystemExit(f"{TICKER} already has {TARGET.date()}; nothing to repair.")

    # Check 2: adjacent-session agreement between sources.
    for day, reference_close in REFERENCE_CLOSES.items():
        if day not in local.index:
            raise SystemExit(f"Reference session {day.date()} missing locally; aborting.")
        rel = abs(reference_close / local.loc[day, "close"] - 1)
        if rel > TOLERANCE:
            raise SystemExit(
                f"Source disagreement on {day.date()}: {SOURCE} {reference_close} vs "
                f"local {local.loc[day, 'close']} ({rel:.2%} > {TOLERANCE:.1%}); aborting."
            )

    # Check 3: no adjustment factor active around the gap.
    window = local.loc[TARGET - pd.Timedelta(days=10): TARGET + pd.Timedelta(days=10)]
    if not (window["close"] - window["adj_close"]).abs().le(0.01).all():
        raise SystemExit("close != adj_close near the gap (adjustment active); "
                         "manual review required; aborting.")

    row = pd.DataFrame({k: [float(v)] for k, v in BAR.items()},
                       index=pd.DatetimeIndex([TARGET], name="date"))
    merged = pd.concat([local, row]).sort_index()

    tmp = path + ".tmp"
    try:
        merged.to_parquet(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

    prov_path = os.path.join(os.path.dirname(abspath(cfg["data"]["prices_dir"])),
                             "download_provenance.csv")
    prov = pd.read_csv(prov_path)
    prov.loc[len(prov)] = {
        "run_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "source": SOURCE + " (scripts/repair_fisv_20251112.py)",
        "yfinance_version": "n/a", "candidates_sha256": "n/a",
        "ticker": TICKER, "vendor_symbol": "FISV", "status": "current",
        "action": "manual_row_insert",
        "rows": len(merged),
        "first_date": merged.index.min().date().isoformat(),
        "last_date": merged.index.max().date().isoformat(),
        "error": f"inserted {TARGET.date()} (NYSE->Nasdaq transfer gap); "
                 f"3 neighbor closes agreed within {TOLERANCE:.1%}",
    }
    tmp = prov_path + ".tmp"
    try:
        prov.to_csv(tmp, index=False)
        os.replace(tmp, prov_path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

    print(f"Inserted {TICKER} {TARGET.date()}: close {BAR['close']}, "
          f"volume {int(BAR['volume'])}. Neighbor closes verified against {SOURCE}.")
    print("Provenance logged. Now rerun: python run_phase1.py, run_phase2.py, run_phase3.py")


if __name__ == "__main__":
    main()
