# external_v1 — External-Information Branch Plan

Drafted 2026-07-07. **REVISION 1 (2026-07-18): the reviewer's feature
disposition (FEATURES.md §4–10) is ADOPTED IN FULL and supersedes the family
table and testing protocol below wherever they conflict.** Headline changes:

- **F4 (FINRA short positioning) REMOVED** — public daily short volume is
  off-exchange flow, not short interest; combined fields aren't one family;
  usable common history too short (consolidated NMS Aug 2018, free SI files
  Jun 2021 → a full 756-session window only exists from ~mid-2024).
- **F5 (13F institutional positioning) takes the vacated slot** — 6 exact
  features (IO, ΔIO, Δbreadth, initiation, −exit, conviction) per FEATURES.md
  §5.2; SEC structured 13F data 2013Q2+; 45-day-delay common-snapshot clock.
- **F1 rewritten** (6 accession-level formulas; debt growth and diluted-share
  growth dropped for gross profitability and log split-adjusted issuance).
- **F2 rewritten** — historical non-10b5-1 field is INVALID (checkbox only
  mandatory from 2023-04-01); replaced with Cohen-Malloy-Pomorski
  routine/opportunistic classification + cluster flag, acceptance-clocked.
- **F3 conditional** — 4 exact signed filing-event features (Item 4.02;
  distress items 2.04/2.05/2.06/3.01; NT filings; initial 13D), admitted only
  if label-blind coverage gates pass; generic exec-turnover flag dropped;
  sparse fields scaled from expanding training window, never same-date z.
- **Monthly rebalance is the frozen primary implementation** (not weekly).
- **Primary estimand is paired incremental NET active return vs the focused-4
  baseline** (d_t per §9.1), not IC. IC is a diagnostic only.
- **Multiplicity locked:** α=0.025 to the frozen all-family model (primary
  claim), α=0.025 across the 4 family add-ons via Romano-Wolf max-t (Holm/
  Bonferroni fallback, p<0.00625 each). At most two efficacy looks (after 24
  and 48 non-overlapping monthly cohorts) with alpha spending.
- **Portfolio:** benchmark-relative rank tilt; per-name and industry active
  bands; beta band; entry/exit buffers; hard gross-traded-notional cap
  ≤ 4.0x NAV/yr (≈30bp/yr at 7.5bp). Turnover definition stated everywhere.
- **Stage 2 is blocked** until the §10 point-in-time data audit checklist is
  satisfied and hashed. Filing-text ("Lazy Prices") and PEAD explicitly NOT
  admitted (large-cap/horizon evidence against; overlap with F1).
- All 2019–2026 results remain exploratory forever; effective prior looks
  acknowledged as more than 10.

Budget: **$0** (SEC EDGAR, GDELT, Wikimedia, job boards — free tiers).

This is a NEW branch. It does not reopen or retune the closed price-only V2
branch. New *information*, one shot per family, everything logged. Per the
reviewer's stop rules: this is one of the two forward cohorts; if both fail
their gates, the alpha project ends.

---

## Ground rules (inherited + new)

1. **Immutable pre-registration.** Before any ablation is run, the frozen
   spec (features, label, model, folds, decision rules) is committed and a
   git tag / file hash recorded in WORKLOG. Editable markdown alone no longer
   counts (reviewer round-2 finding #10).
2. **Family ablations, not feature shopping.** Four pre-declared feature
   families, each tested once as a block added to a fixed baseline. No
   selecting individual winners from dozens of columns.
3. **Point-in-time or it doesn't exist.** Every external observation enters
   the panel at its *filing acceptance / publication / first-seen* timestamp
   plus one full session, never at its event or period date.
4. **All results logged whatever they show.** Failures are permanent entries.
5. **The historical run is diagnostic.** Confirmation only comes from the
   forward cohorts.

## Locked design (pre-registration draft — frozen at Stage 2 gate)

- **Label:** 21-day forward return, close(t+1)→close(t+22), beta-stripped
  (same alpha construction as V2's label, 21d window), cross-sectionally
  z-scored. Chosen because filing/positioning information plays out over
  weeks and monthly-scale rebalancing cuts the turnover drag that killed V2.
- **Model:** same walk-forward ridge (756d train / 21d step / purged inner
  CV). Deliberately unchanged so any improvement is attributable to the
  information, not the model.
- **Baseline for ablation:** the frozen focused-4 price features. Each family
  is evaluated as: IC(baseline + family) − IC(baseline), plus family-only IC.
- **Universe, calendar, costs:** unchanged (top-400 by prior-year dollar
  volume; SPY session calendar; 7.5bps/side with 5/15/25bps stress grid).
- **Portfolio for the Phase-3-style diagnostic:** rank-weighted tilt over the
  full universe with a fixed turnover budget (reviewer's design), NOT a
  top-10 cliff. Exact spec frozen at Stage 2 gate, chosen from first
  principles before results.

## The four pre-declared families

| # | Family | Features (fixed count) | Source | History |
|---|--------|------------------------|--------|---------|
| F1 | XBRL fundamentals (6) | revenue growth acceleration; operating-margin change; CFO/assets; accruals (NI−CFO)/assets; debt growth; diluted-share growth | SEC companyfacts API + nightly bulk | 2009+ |
| F2 | Form 4 insider (3) | net open-market buy value / mktcap; distinct-buyer count (cluster flag); non-10b5-1 purchase intensity | SEC structured insider sets | 2006+ |
| F3 | Filing events (3+1) | adverse 8-K item flag (restatement/impairment/auditor/listing/cyber); executive-turnover flag; NT late-filing flag; 13D new-stake flag | EDGAR full-text index + 8-K items | 2004+ |
| F4 | FINRA positioning (4) | 5d short-volume ratio; 20d SVR z-score; short-interest change / shares out; days-to-cover | FINRA daily short volume + bimonthly SI | Aug 2018+ |

Feature definitions are frozen here at the named level; exact formulas frozen
at the Stage 2 gate before any label is joined.

## Stages

### Stage 0 — Feature-builder rework (prerequisite, no new data)
- Sparse-aware feature pipeline: last-known-value carry-forward with
  `age_days` companion columns; explicit zero for confirmed "no event";
  NaN reserved for "collector failed / unknown" and handled by masking, not
  row-dropping. Global date z-scoring must tolerate constant columns.
- Exchange-calendar reindexing of every ticker (reviewer round-2 P1): rolling
  windows count sessions, not observed rows; windows crossing unresolved gaps
  invalidated.
- Disposition the 18 outstanding validation soft flags machine-readably
  (CRWD −76%, DD +189%, KLAC −90% same-day extremes first).
- Run-manifest + hashing: every generated artifact gets a SHA-256 recorded.
- **Exit gate:** all 29 existing tests still pass + new tests for sparse
  carry-forward, age fields, and calendar reindexing.

### Stage 1 — Ingestion spines (historical, point-in-time)
- `src/external/edgar_xbrl.py`, `edgar_form4.py`, `edgar_events.py`,
  `finra_short.py` — each writes raw archives + a normalized point-in-time
  event table keyed by (ticker, acceptance_ts) with provenance rows.
- Rate limits respected (SEC ≤10 req/s with UA header; FINRA bulk files).
- Coverage report per family: % of universe-years with data, latency
  distributions (acceptance → availability).
- **Exit gate:** spot-check 10 known filings per family against EDGAR web UI;
  zero future-dated joins in an automated audit; coverage documented.

### Stage 2 — Freeze + pre-register (the point of no return)
- Finalize exact feature formulas, the tilt-portfolio spec, and decision
  rules. Commit, tag, hash into WORKLOG.
- **Pre-registered decision rules (draft, to finalize at tag time):**
  - Family PASSES if added-IC over baseline > 0 with non-overlap median
    t ≥ 2 across all 21 offsets AND positive in ≥ 60% of years.
  - The combined model (baseline + all passing families) must beat the
    frozen naive-momentum benchmark AND costed EW on paired active returns
    at base costs, and stay positive at 2x costs, in the Phase-3-style
    diagnostic — else external_v1 does not advance to its forward cohort.
  - No formula edits, family swaps, or horizon changes after the tag.
- **Exit gate:** tag exists; reviewer AI given a chance to audit the frozen
  spec BEFORE results (round 3, pre-results this time).

### Stage 3 — One historical diagnostic run
- Four family ablations + one combined run. All results (pass or fail) into
  WORKLOG + ic_report. Cost stress grid. Turnover diagnostics the reviewer
  specified (rank autocorrelation, Jaccard overlap, coefficients per fit).
- **Exit gate:** decision per the Stage 2 rules, applied mechanically.

### Stage 4 — Forward cohort (only if Stage 3 passes)
- Freeze the combined model; weekly signal generation, timestamped; paper
  ledger. 26 weeks = operations check; 104+ weekly observations before any
  capital conversation (reviewer's bar).

## Parallel track A — Forward collectors (start immediately, independent)
- `src/collectors/gdelt_news.py` — GDELT update stream, dedup clusters,
  first-seen timestamps, coverage/novelty/tone metadata. Full field spec per
  the reviewer's §6 answer (raw payloads, hashes, revision history, no-news
  records, entity-mapping versions).
- `src/collectors/wiki_attention.py` — daily pageviews per company.
- `src/collectors/job_postings.py` — daily Greenhouse/Lever snapshots.
- These build archives only. No features, no model, no evaluation until
  12–18 months of history exists, then ONE prespecified evaluation.
- Needs a daily scheduled run on the owner's machine (Task Scheduler) or a
  cheap always-on host — to decide during build.

## Parallel track B — Momentum shadow cohort (start immediately)
- Freeze mom_126_skip5 top-10/buffer-15 weekly exactly as benchmarked,
  labeled a *post-selection forward hypothesis* (not validated).
- Paper-only ledger: timestamped signals, simulated fills, costs, vs declared
  EW benchmark (primary) and SPY (secondary).
- Gates per reviewer: 26w extreme-futility check; ≥104 weekly outcomes,
  positive paired after-tax active return with predeclared uncertainty bar,
  survival at 2x costs, no single-name/year domination — before any capital.

## What could kill this branch (named in advance)
- SEC coverage too thin for the top-400 before ~2012 → shorter sample.
- FINRA history starts Aug 2018 → F4 evaluated on 2019+ only (already true
  of our prediction window).
- Fundamentals mostly priced in within hours for mega-caps → families test
  dead. That outcome is informative and final for this branch.
- Owner time: Stage 0+1 is the real cost (~weeks of careful plumbing).

## Parked for future pre-registered cohorts (NOT external_v1)
- **XGBoost model swap ("external_v2" candidate, owner idea 2026-07-19):**
  if any family passes Stage 3 under ridge, a follow-on cohort may
  pre-register gradient boosting on the SAME frozen features/label to test
  whether nonlinearity/interactions add anything. Never mixed into
  external_v1 — a model swap after seeing results is a new experiment
  against a fresh sample or forward data. TSMixer/deep sequence models
  rejected: designed for dense multivariate series, wrong fit for sparse
  event-driven cross-sectional features at our sample size.

## Order of execution
1. Stage 0 (feature-builder rework + soft-flag dispositions)
2. Track A collectors (small, deploy early) + Track B momentum ledger
3. Stage 1 spines: F2 Form 4 → F4 FINRA → F3 events → F1 XBRL
4. Stage 2 freeze + external audit of the spec
5. Stage 3 single diagnostic run
6. Stage 4 forward cohort or documented burial
