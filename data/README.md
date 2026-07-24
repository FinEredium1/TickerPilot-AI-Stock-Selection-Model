# Data Contract

No real market data is included in this handoff. Do not place synthetic data in
the production paths below.

## `raw/candidates.csv`

Required columns:

```text
ticker,status
```

- `ticker` must be a unique, safe symbol token.
- Exact status `benchmark` is excluded from the investable universe.
- Statuses listed in `download.required_fresh_statuses` in `default.yaml` must
  download or refresh successfully.
- Define and document a fixed status taxonomy before the real run.
- The file needs source/as-of provenance and must represent a genuinely
  historical opportunity set, not only current index constituents and surviving
  former constituents.

## `raw/prices/*.parquet`

One file per candidate, with a DatetimeIndex named `date` and columns:

```text
open,high,low,close,adj_close,volume
```

The downloader writes and refreshes these atomically. Do not manually replace a
failed or stale file without preserving its source and fetch metadata.

## `raw/manual_exclusions.csv`

Optional. Required keys when present:

```text
ticker,date
```

Strongly recommended audit fields:

```text
reason,source,verified_at_utc,verified_by
```

Every key must match a real panel row. An exclusion makes the one-day return
unknown; it is not permission to invent a favorable replacement return.

## Terminal events

The current code intentionally has no generic terminal-return imputation. A
selected-year coverage failure or `MissingReturnError` must be resolved with a
verified delisting return, cash acquisition consideration, or other explicit
economic outcome. Add a versioned terminal-event contract and tests before
automating that integration.

## Generated artifacts

Phases 1–3 generate files under `processed/`, including the panel, universe,
features, predictions, validation report, backtest report, curves, holdings, and
transaction ledger. Artifacts from the pre-repair pipeline must not be reused.

See `../../04_IMPLEMENTATION_HANDOFF.md` for the safe continuation sequence.
