# HANDOFF — read this first (written 2026-07-19)

Orientation for any AI/agent session picking up this project cold. Read
this, then skim WORKLOG.md's last ~200 lines. Do NOT re-derive decisions
that are already frozen — this project's value is its audit trail.

## What this is

Retail quant research by "J" (owner). Broker: Robinhood → **long-only, no
shorting, never place trades** (the Robinhood connector is READ-ONLY, used
twice for repairing missing price bars). Honest framing agreed with owner:
~2% probability of durable after-tax alpha; the system doubles as a
decision-support ranker ("I'm choosing among 5 stocks I already like —
which has the best odds?") and a rigorous-methods learning project. Real
money stays in boring index funds.

## The story so far (5 sentences)

1. Built a price/volume ranking model (walk-forward ridge, 400 large-caps,
   weekly top-10); an external reviewer AI found lookahead leaks; we adopted
   the reviewer's full rewrite.
2. After fixes, the v2_alpha variant (4 features, 5d beta-stripped label)
   had real ranking skill (IC +0.0243, non-overlap t +2.09)…
3. …but the Phase 3 backtest failed the PRE-REGISTERED stop rule (Sharpe
   0.55 vs momentum 1.30 / SPY 0.90; gross active vs EW ≈ 0) → **price-only
   branch permanently CLOSED 2026-07-07. Never re-tune it on 2019–2026.**
4. Pivot: external_v1 branch — four families of SEC-filing features (F1
   XBRL fundamentals, F2 Form 4 insider buys, F3 filing events, F5 13F
   institutional positioning; F4 FINRA was removed by the reviewer), 21d
   beta-stripped label, monthly rebalance, paired NET active return vs
   focused-4 as primary estimand.
5. Stage 0 infrastructure + 3 of 4 ingestion spines are built, tested
   (55-test suite), and have run on real data.

## Binding governance (do not violate)

- **WORKLOG.md is the canonical append-only record.** Every decision,
  incident, and result goes there, dated. Append, never rewrite history.
- **FEATURES.md §4–10 (reviewer disposition) is the binding spec** for
  external_v1 families. §2's table is superseded — do not implement it.
- **EXTERNAL_V1_PLAN.md** = stages, estimand, multiplicity, stop rules.
- Test budget is nearly spent (~10 adaptive looks). No new looks at
  2019–2026 outside the pre-registered Stage 3 run.
- Plumbing changes are only free while NO label/return data has touched
  external features — that window is still open but closes at Stage 2.
- Stage 2 = git-tag freeze of exact formulas + portfolio spec + decision
  rules, blocked on the §10 PIT audit checklist and a PRE-RESULTS
  reviewer audit (round 3, via work_so_far/ bundle).
- Never delete troublesome tickers from the register (survivorship must
  stay visible). Dead vendors go in `data/raw/vendor_unavailable.csv`.

## Current state (2026-07-19)

DONE and verified:
- Stage 0: session-calendar validity masks wired into build_features;
  sparse PIT carry-forward (`src/external/state.py`); expanding robust
  scaler (`src/external/scaling.py`); SHA-256 run manifests
  (`src/utils/manifest.py`, outputs in `data/manifests/`).
- F2 Form 4 spine (`src/external/edgar_form4.py`): RAN — 37,618 open-market
  buy events, 548 tickers. Known-answer test passed: Dimon's 2016-02-11
  JPM 500,000-share purchase reproduced exactly.
- F5 CUSIP↔ticker bridge (`src/external/cusip_bridge.py`, from SEC FTD
  files): RAN — 208 half-months, 0 failures.
- F5 13F ingester (`src/external/edgar_13f.py`): RAN — 26,176,125
  manager-position rows, 570/573 tickers, 11,821 managers. Known anomaly:
  PERIODOFREPORT typos back to 1987 → frozen validity filter
  (2013Q2 ≤ period ≤ filed) applied at Stage 2, counted not silently dropped.
- F3 filing events (`src/external/edgar_events.py`): RAN — 4,526 events,
  506 tickers (sc13d 1,847; distress items ~2,144; NT 374; 4.02 161).

VERIFIED (2026-07-19, logs/verify_stage1.log): Berkshire AAPL 2023Q4
known-answer EXACT (905,560,000 shares); events rerun 4,535 events / 0
failures (TPL trust-CIK era restored, FAST recovered); 0 ambiguous
CUSIPs (step A below already clear — re-check at Stage 2 freeze);
period typos 56,381 rows (0.2%), handled by the frozen Stage 2 filter.

**STAGE 1 COMPLETE (2026-07-19).** All four spines (F1/F2/F3/F5) built,
tested (63-test suite), run on real data, verified against public known
answers: Dimon's JPM Form 4, Berkshire's AAPL 13F (905.56M sh exact),
Apple's FY2023 10-K (revenue + assets exact). Two F1 first-run bugs were
caught by verification and fixed (2009 acceptance format; dimensional
`segments` leak — see WORKLOG). 0 ambiguous CUSIPs. No label/return data
has touched any external feature.

**2026-07-24:** repo now under git (`git init`, first commit `54281c9`;
data artifacts gitignored, manifests/provenance committed) — this was a
hard Stage 2 prerequisite that had never been done. **Track B built**
(`src/shadow/momentum_ledger.py`, 21 tests; suites 63/63): append-only
two-phase paper ledger, frozen spec, `capital_authorized` hardcoded
False. Owner's first run pending.

REMAINING (ordered — steps B→G below):
1. Track B: owner runs `python -m src.shadow.momentum_ledger` weekly
   (idempotent; consider Task Scheduler). Ledger is BUILT — nothing to
   code unless the first run surfaces a defect.
2. Track A forward collectors (GDELT/Wikipedia/jobs — archive only).
3. §10 PIT audit checklist (FEATURES.md §10) → Stage 2 freeze (git tag)
   + reviewer round 3 via a rebuilt work_so_far/ bundle (the old folder
   was deleted; rebuild from committed sources).
4. (Offered, never requested: a `rank_check.py` decision-support tool.)
5. Open pre-declaration: the after-tax marginal rate for Track B's
   104-week gate must be declared before outcomes accrue (WORKLOG
   2026-07-24).

## Step-by-step: building the F1 XBRL spine (the next big task)

Follow the pattern of the three existing spines (edgar_form4 → simplest
reference; edgar_13f → streaming-zip reference). Binding formulas: the 6
features in FEATURES.md §6.1. Steps:

1. **Source:** SEC "Financial Statement Data Sets"
   (https://www.sec.gov/dera/data/financial-statement-data-sets) —
   quarterly zips (num.txt, sub.txt, pre.txt) with acceptance dates in
   sub.txt. Same UA + pacing rules as other spines. Do NOT use the
   companyfacts API for history (no acceptance timestamps per vintage);
   data sets are accession-keyed = point-in-time safe.
2. **CIK mapping:** reuse `cik_bridge_from_form4` from edgar_events
   (import it — do not fork the logic; it now includes the ≥50-event
   absolute override).
3. **Extract per accession** (10-K/10-Q + /A) the raw tags needed by the
   §6.1 formulas: Revenues, OperatingIncomeLoss, NetCashProvidedBy…
   OperatingActivities, NetIncomeLoss, Assets, GrossProfit,
   WeightedAverageNumberOfDilutedSharesOutstanding (+ fallbacks). Freeze
   the exact tag-fallback lists IN CODE with a comment block — they are
   part of the Stage 2 spec.
4. **YTD→standalone quarters:** cash-flow (and some income) tags are
   year-to-date in Q2/Q3; standalone quarter = YTD(q) − YTD(q−1) within
   the same fiscal year; Q1 and full-year need no differencing (Q4 =
   FY − Q3 YTD). Keep both raw YTD and derived standalone columns;
   validation test: derived quarters must sum back to FY within 1%.
5. **Output contract** (match the other spines): one row per
   (ticker, accession) with `accepted` timestamp, raw tag values, fiscal
   period metadata, amendment flag → `data/external/xbrl_fundamentals.parquet`
   + provenance CSV + manifest via `write_manifest`. NO feature ratios
   yet — formulas are computed at Stage 2 behind the frozen spec.
6. **Known-answer test before trusting it:** pick 2 issuers, e.g. AAPL
   FY2023 Q4 revenue $89,498M (10-K accepted 2023-11-02) and a Q2/Q3
   YTD-differencing case; assert exact match to the public filing.
7. **Unit tests** (synthetic num/sub fixtures, no network): tag fallback
   order, YTD differencing incl. fiscal-year boundaries, amendment
   handling (never rewrite earlier vintages), misaligned files fail
   closed. Add to `tests/`, keep the whole suite green.
8. Write critical files via the bash-heredoc procedure (see gremlin note
   below), have the owner run the real ingestion with Tee-Object, read
   the log, run a known-answer check, append results to WORKLOG.

## Step-by-step: everything after F1 (in order, to project completion)

**A. Resolve CUSIP ambiguities (30 min).** verify_stage1.py lists
ambiguous-overlap CUSIPs. For each touching a register ticker: check the
FTD windows in `data/external/cusip_bridge.parquet`, determine the true
issuer per period (EDGAR company search), and either extend the bridge's
lookup rules or add a small frozen override table in the bridge module
(documented in WORKLOG). Zero unresolved ambiguities is a Stage 2 gate.

**B. Track B — momentum shadow ledger (half a day).** Spec:
EXTERNAL_V1_PLAN.md "Parallel track B". Build `src/shadow/momentum_ledger.py`:
each Friday close, rank register by frozen mom_126_skip5, top-10 with
buffer-15, log timestamped hypothetical fills at next open ±costs into an
append-only CSV + manifest. Owner runs it weekly (or Task Scheduler).
Paper only; ≥104 weekly outcomes + reviewer gates before any capital talk.

**C. Track A — forward collectors (1–2 days).** Spec: plan file
"Parallel track A". Three small scripts (GDELT, Wikipedia pageviews, job
postings) that append raw timestamped payloads + hashes to archives.
No features, no evaluation — storage only, 12–18 months. Decide with the
owner: local Task Scheduler vs a cheap always-on host.

**D. §10 PIT audit checklist (1 day).** FEATURES.md §10 lists the checks
(availability timestamps, staleness, no future-dated joins, amendment
handling…). Write `scripts/audit_pit.py` that runs each check
automatically over all four family tables + writes a pass/fail report.
Every item must pass. Append report to WORKLOG.

**E. Stage 2 freeze (1–2 days, the point of no return).** Write the exact
feature formulas (FEATURES.md §5–6 made executable), scaling, label,
rank-tilt portfolio spec (≤4.0x gross-traded-notional cap), estimand
(paired net active vs focused-4), α split 0.025/0.025 Romano-Wolf, ≤2
efficacy looks — into a single frozen spec file. `git tag external-v1-freeze`.
Rebuild work_so_far/ bundle → reviewer round 3 audit BEFORE any results
are computed. Fix only what the reviewer flags; re-tag.

**F. Stage 3 — the single diagnostic run.** Build features per frozen
spec, run the pre-registered evaluation ONCE, write the report. Outcomes
per plan: a family passes → Stage 4 forward cohort; all dead → document
burial honestly (that is a valid, expected ending — prior ~2%).

**G. Stage 4 (only if something passed).** Weekly frozen signal, paper
ledger, 26-week ops check, 104+ weeks before capital. XGBoost swap =
separate future cohort (see plan "Parked" section).

Rules that survive all steps: WORKLOG append-only; no peeking at
2019–2026 outside Stage 3; owner runs real-data jobs; never trade.

## Operating procedures (hard-won, follow them)

- **Owner runs all real-data jobs locally** (sandbox blocks vendor APIs,
  and has no pyarrow → parquet unreadable there). Give PowerShell commands
  with `2>&1 | Tee-Object logs\<name>.log`; owner says "done"; you read the
  logs/provenance CSVs/manifests from the project folder yourself.
- **Mount-sync gremlin:** the Linux-sandbox view of the project folder can
  serve stale/truncated bytes. Write critical source files via bash
  heredoc, then `python3 -c "import ast; ast.parse(...)"`, then `touch`
  the file (stale-bytecode invalidation). Verify true file state with the
  Read/Grep tools on the Windows path, not via the mount.
- **Git from the sandbox leaves stale locks.** The mount can create files
  but not unlink them, so each `git add`/`git commit` may leave
  `.git/index.lock` or `.git/HEAD.lock` behind and the next git call
  aborts. `rm` fails; `mv` works. Before each git call:
  `for l in HEAD.lock index.lock; do [ -e ".git/$l" ] && mv ".git/$l" ".git/trash_$l.$$"; done`
  (harmless `.git/trash_*` files accumulate; they are inside .git so
  nothing is tracked). Run one git command per bash call. Simpler
  alternative: have the owner run git in PowerShell, where locks behave.
- **SEC fair access:** every EDGAR/data.sec.gov request uses User-Agent
  "stock_ranker research fahmed71@gatech.edu", paced ~0.12s.
- Suspicious vendor prices: `scripts/disposition_soft_flags.py`
  classifies; genuine moves get annotated (e.g., SATS +70% = real
  EchoStar/AT&T spectrum 8-K), never excluded silently.
- Tests: the external + Stage 0 + Track B suites run fast and are the
  ones that matter for current work — 63 green as of 2026-07-24:
  `python -m unittest tests.test_momentum_ledger tests.test_xbrl_spine tests.test_events_spine tests.test_form4_spine tests.test_f13_spine tests.test_stage0_external tests.test_calendar_features`
  Full `discover -s tests` also pulls the slow price-branch suites
  (pipeline smoke etc.) and can exceed a sandbox timeout; run it locally.

## Owner communication style

Concise; plain-language explanations of stats on request (IC, beta, etc.
have all been explained — see transcript summaries in WORKLOG context);
answers "ya/go ahead" to proposals; values honesty about the ~2% odds over
hype. Never suggest placing trades.
