# Feature Register — Tried, Planned, and Requested

Date: 2026-07-07. Single reference for every feature this project has tested,
what happened, what is queued for the external_v1 branch, and a request to
the reviewer for further paper-backed candidates.

---

## 1. Features tried (price-only branch, now CLOSED)

All computed from Yahoo daily OHLCV over the top-400-by-liquidity universe,
cross-sectionally z-scored per date, winsorized ±3σ. Tested via walk-forward
ridge (756d train / 21d refit / purged inner CV), 2019-01 to 2026-07.

### 1a. The 11 price/volume features

| Feature | Definition | Fate |
|---|---|---|
| mom_5 | 1-week return | Kept in focused set (short-term reversal literature) |
| mom_21 | 1-month return | Dropped after per-feature IC screening — weak standalone |
| mom_63 | 3-month return | Dropped — weak, redundant with mom_126 |
| mom_126 | 6-month return | Dropped in favor of skip-week version |
| mom_126_skip5 | 6-month return excluding most recent week | Kept — strongest prior (Jegadeesh-Titman momentum, reversal-decontaminated) |
| vol_21 | 21d std of daily returns | Kept (low-volatility anomaly) |
| volu_z | log dollar-volume vs own 63d mean/std | Dropped — weak standalone IC; universe pre-filtered by dollar volume compresses its variation. Volume×momentum interactions never tested (would now require a forward cohort — branch closed) |
| rsi_14 | 14d RSI | Dropped — weak |
| dist_52w_high | price / 252d max − 1 | Dropped — weak in our screening despite 52w-high literature |
| drawdown_63 | price / 63d max − 1 | Dropped — weak |
| beta_63 | 63d rolling beta vs SPY | Kept (low-beta anomaly + required for alpha label) |

*Caveat on the screening: per-feature IC diagnostics were one adaptive look
at the sample and count against the test budget. "Weak" = weak in this
sample, not proven dead universally.*

### 1b. The variant (recipe) outcomes — corrected pipeline, final

| Variant | Features | Label | Mean IC | Non-overlap t (median) | Verdict |
|---|---|---|---|---|---|
| base | all 11 | 5d raw return | +0.0050 | +0.39 | Dead |
| v1_focused | focused 4 | 5d raw return | +0.0064 | +0.59 | Dead |
| v2_alpha | focused 4 | 5d beta-stripped | **+0.0243** | **+2.09** | Ranking signal, but failed economically |
| v3_21d | focused 4 | 21d raw return | +0.0056 | +0.21 | Dead |

### 1c. Why v2_alpha still failed (Phase 3, audited)

Long-only top-10 at 7.5bps/side: Sharpe 0.55 vs naive momentum 1.30, EW 0.87,
SPY 0.90. Gross active vs EW ≈ −0.5%/yr (t −0.07): no monetizable edge even
before costs. ~52x NAV/yr turnover added ~3.9%/yr cost drag. Classification
(reviewer-corrected): *unvalidated residual-ranking hypothesis whose first
portfolio implementation failed.* Price-only branch closed 2026-07-07; no new
price/volume variants may be tested on the 2019–2026 sample.

### 1d. Labels tried

| Label | Construction | Outcome |
|---|---|---|
| 5d raw | close(t+1)→close(t+6), z-scored | Signal-free for our features |
| 5d alpha | 5d raw − beta_63 × SPY 5d | Only label with a pulse |
| 21d raw | close(t+1)→close(t+22) | Signal-free for our features |

---

## 2. Features queued (external_v1 branch — see EXTERNAL_V1_PLAN.md)

Frozen at the named level; exact formulas locked at the Stage 2 git-tag gate.
Label: **21d beta-stripped alpha**. One block-ablation per family over the
focused-4 baseline. All free sources, point-in-time acceptance timestamps
+ 1 session.

| Family | Features | Rationale / literature anchor |
|---|---|---|
| F1 XBRL fundamentals (6) | revenue growth acceleration; operating-margin change; CFO/assets; accruals (NI−CFO)/assets; debt growth; diluted-share growth | Sloan (1996) accruals; Novy-Marx (2013) profitability; net-issuance literature |
| F2 Form 4 insider (3) | net open-market buy value/mktcap; distinct-buyer cluster count; non-10b5-1 purchase intensity | Insider-trading predictability (Lakonishok-Lee 2001; Cohen-Malloy-Pomorski 2012 "routine vs opportunistic") |
| F3 Filing events (3+1) | adverse 8-K flag; executive-turnover flag; NT late-filing flag; 13D new-stake flag | Event-study literature; activist stakes (Brav et al. 2008) |
| F4 FINRA positioning (4) | 5d short-volume ratio; 20d SVR z-score; short-interest Δ/shares out; days-to-cover | Short-interest predictability (Boehmer-Jones-Zhang 2008; Rapach et al. 2016) |

> **Reviewer disposition:** this is the pre-review queue. Sections 4–10
> supersede it: F1–F3 are rewritten, F4 is removed, and F5 occupies the vacated
> fourth slot. Do not implement this table verbatim.

Forward-only archives (no features until 12–18 months collected, then one
prespecified evaluation): GDELT news coverage/novelty/tone, Wikipedia
attention, job-posting activity.

---

## 3. Request to the reviewer: additional paper-backed feature candidates

We ask for further candidate *families* (not individual features) meeting ALL
of these constraints:

1. **Peer-reviewed or widely replicated anchor.** Named paper(s) with journal
   and year; note post-publication decay evidence (McLean-Pontiff style) if
   known.
2. **Point-in-time reconstructable at $0–low cost by a retail researcher.**
   Public timestamped source; no CRSP/Compustat/paid-vendor dependency. State
   the earliest usable history.
3. **Plausible at our spec:** ~400 US large/mid-caps, 21-day beta-stripped
   horizon, long-only monetization via rank-tilt with a turnover budget.
   Signals that only pay in small-caps, at intraday horizons, or short-side
   only should be flagged as such (and will likely be rejected).
4. **Groupable into a coherent block** of 3–6 features testable as ONE
   ablation.

For each suggestion, please provide: family name, 3–6 concrete features with
formulas, the paper anchor(s), the free data source and its history start,
expected IC magnitude and horizon per the literature, known decay/crowding
evidence, and the biggest point-in-time pitfall when reconstructing it.

Timing constraint: suggestions can only be incorporated **before our Stage 2
freeze**. Anything arriving later goes to a future pre-registered cohort, not
into external_v1. Also welcome: arguments for REMOVING any of F1–F4 before
the freeze, and your view on the maximum defensible number of families given
the test budget already spent (~10 adaptive looks at 2019–2026).

Candidates we already considered and parked (comment if you disagree):
options-implied features (history too short — Feb 2024+), macro/regime
variables (cross-sectionally degenerate without exposure interactions),
Wikipedia/jobs/news (no trustworthy history — forward-only), volume×momentum
interactions (price-only branch closed).

---

## 4. Independent review and Stage 2 recommendation

**Review date:** 2026-07-18  
**Decision:** do not expand this into an open-ended feature search. Test at most
four external families. Keep F1–F3 only after the definitions below are frozen,
remove F4, and use its one vacated slot for F5 (13F institutional positioning).
The numbering is deliberately not recycled so that the audit trail remains clear.

This conclusion is narrower than the original request. The literature does not
support five or six simultaneous family searches after the price branch has
already been adaptively inspected. Nor does it support describing every
published portfolio spread as an expected rank IC in this liquid universe.

### 4.1 Decision table

| Family | Decision before freeze | Reason |
|---|---|---|
| F1 — XBRL accounting updates | **Keep, rewrite** | Free, long history, coherent, and auditable, but the current ratios need accession-level formulas and several cited effects are longer-horizon than 21 days. |
| F2 — Form 4 insider purchases | **Keep, rewrite** | Purchase signals have a direct literature anchor. The historical non-10b5-1 feature is invalid because the checkbox did not become mandatory until April 2023. |
| F3 — discrete SEC filing events | **Conditional keep** | Exact filing/item events are point-in-time, but the block is sparse. It is admitted only if the label-blind coverage gate below passes. |
| F4 — FINRA short positioning | **Remove** | It mixes off-exchange transaction flow with twice-monthly positions; the public flow is neither consolidated short volume nor short interest. Common usable history for the position fields is too short. |
| F5 — 13F institutional positioning | **Add in F4's slot** | A recent paper reports next-month predictability using public, delayed 13F information, and breadth has an older independent anchor. The transparent formulas below are proxies, not a claimed replication of the paper's characteristic-based residual model. |

**Maximum defensible count:** four family ablations in total, not four
additional families. If F3 fails its coverage gate, run three; do not refill its
slot after looking at returns.

### 4.2 Changes to the experiment, not just the feature list

1. Treat all results from 2019–2026 as **exploratory forever**. The 11-feature
   screen, three label/recipe variants, benchmark choices, top-10 construction,
   and the proposed 21-day beta-stripped hybrid are more than “about 10” effective
   looks. The hybrid is a reasonable new hypothesis, but v2 tested 5-day
   beta-stripped returns and v3 tested 21-day raw returns; neither confirms it.
2. Freeze **monthly** rebalancing as the primary implementation. Weekly and
   monthly trading are separate hypotheses. A 21-session target with weekly
   rebalancing produces overlapping bets and a materially different turnover
   process.
3. Keep the registered, lagged-liquidity top-400 universe for external_v1.
   Expanding to 500 is a future experiment unless it is done before the freeze
   without viewing any new returns. Eligibility must be formed at each date from
   lagged data and must retain delisted names and historical identifiers.
4. Use one fixed prediction target:

   \[
   y_{i,t} = R_{i,t+1:t+21}
             - \widehat{\beta}_{i,t}R_{m,t+1:t+21},
   \]

   where \(\widehat{\beta}_{i,t}\) uses information through \(t\) only. Purge
   overlapping labels from validation folds and embargo the next 21 sessions.
5. Pre-register the all-family model as the primary model. Family add-on tests
   are multiplicity-adjusted diagnostics, not a menu from which to assemble a
   same-sample “union of winners.”

## 5. Recommended replacement family: F5 — 13F institutional positioning

### 5.1 Economic claim and paper anchors

The claim is modest: after managers' quarterly long-equity holdings become
public, unusually broad or strong institutional ownership may predict the next
month's cross-section. This is not a claim that quarterly holdings reveal
real-time institutional trading.

- Marcus Kirk, “Abnormal Institutional Ownership and Expected Returns,”
  *Journal of Accounting, Auditing & Finance* 41(2), 2026 (online 2025), studies
  2,287,907 firm-months from 1984–2022 and reports that the highest abnormal
  institutional-ownership portfolio beats the lowest by 76 bp in the following
  month, using information after the 45-day reporting delay
  ([paper](https://journals.sagepub.com/doi/10.1177/0148558X251319189)).
- Chen, Hong, and Stein, “Breadth of Ownership and Stock Returns,” *Journal of
  Financial Economics* 66, 2002, report a 6.38% low-to-high breadth-change spread
  over the following 12 months, 4.95% after their adjustments
  ([paper](https://doi.org/10.1016/S0304-405X(02)00223-4)).
- Dasgupta, Prat, and Verardo, “Institutional Trade Persistence and Long-Term
  Equity Returns,” *Journal of Finance* 66, 2011, show that persistent
  institutional trading can be followed by longer-run reversal
  ([paper](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.2010.01644.x)).

Kirk's full expected-ownership residual model must be obtained and frozen before
calling any implementation a replication. The following is instead a transparent
six-feature **institutional-positioning block**.

### 5.2 Exact candidate features

For issuer \(i\), manager \(m\), and calendar quarter \(q\), let:

- \(H_{m,i,q}\) be split-adjusted common shares reported by manager \(m\);
- \(V_{m,i,q}\) be the reported position value after a schema/unit audit;
- \(SO_{i,q}\) be point-in-time common shares outstanding;
- \(M_q\) be managers whose quarter-\(q\) filing is publicly available by the
  frozen common-snapshot cutoff, using no later filing information; and
- \(I_{m,i,q}=1[H_{m,i,q}>0]\).

Use only common-share rows with a blank put/call field. After removing duplicate
and delegated “other manager” rows, calculate:

1. **Institutional ownership**

   \[
   IO_{i,q} =
   \frac{\sum_m H_{m,i,q}}{SO_{i,q}}.
   \]

   Cap only impossible values caused by a documented data error; do not silently
   winsorize ownership above 100%, which can expose mapping or duplication
   problems.

2. **Quarterly ownership change**

   \[
   \Delta IO_{i,q}=IO_{i,q}-IO_{i,q-1}.
   \]

3. **Change in breadth**

   \[
   \Delta B_{i,q} =
   \frac{\sum_{m\in M_q}I_{m,i,q}}{|M_q|}
   -
   \frac{\sum_{m\in M_{q-1}}I_{m,i,q-1}}{|M_{q-1}|}.
   \]

4. **Initiation rate**

   \[
   Init_{i,q} =
   \frac{\sum_{m\in M_q\cap M_{q-1}}
   1[I_{m,i,q}=1,\ I_{m,i,q-1}=0]}
   {|M_q\cap M_{q-1}|}.
   \]

5. **Exit rate, signed higher-is-better**

   \[
   Exit^{-}_{i,q} =
   -\frac{\sum_{m\in M_q\cap M_{q-1}}
   1[I_{m,i,q}=0,\ I_{m,i,q-1}=1]}
   {|M_q\cap M_{q-1}|}.
   \]

6. **Within-manager conviction**

   \[
   Conv_{i,q} =
   \operatorname{mean}_{m:I_{m,i,q}=1}
   \left[
   \operatorname{pctRank}_{j\in portfolio(m,q)}
   \left(\frac{V_{m,j,q}}{\sum_k V_{m,k,q}}\right)
   \right].
   \]

Each feature is cross-sectionally winsorized and standardized only after the
raw-data checks below. Ridge handles the intended collinearity; do not choose a
subset after viewing returns.

### 5.3 Free source, history, clock, and expected magnitude

- **Source:** SEC EDGAR Form 13F filings and the SEC's free structured data sets
  ([data sets](https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets)).
- **History:** mandatory electronic filing began April 1999
  ([SEC rule](https://www.sec.gov/rules-regulations/1999/01/rulemaking-edgar-system)).
  The SEC's convenient structured quarterly data begin in 2013 Q2, and XML
  information tables began in May 2013. The normal filing deadline is 45 days
  after quarter end
  ([SEC FAQ](https://www.sec.gov/rules-regulations/staff-guidance/division-investment-management-frequently-asked-questions/frequently-asked-questions-about-form-13f)).
  Use 2013 Q2 onward unless a historical filing parser is separately validated.
- **Availability clock:** build a conservative common snapshot after the
  statutory deadline and make it tradable on the next session. Late filings enter
  only after acceptance. An alternative staggered-filing design is a different
  pre-registered experiment.
- **Published rank IC:** not reported. A 76 bp next-month extreme-portfolio
  spread cannot be converted honestly into an IC. It is an upper-bound prior for
  Kirk's residual model, not for each raw feature above. The breadth result is a
  12-month spread, not evidence of a 21-day IC.
- **Pre-registered expectation here:** positive but small 21-day IC, with no
  numeric target inferred from the papers. Success is defined by net active
  return and the multiplicity-adjusted confidence interval in Section 9, not by
  matching 76 bp.

### 5.4 Decay, crowding, and point-in-time traps

Kirk's sample ends in 2022 and the paper was first published online in 2025, so
there is not yet a meaningful post-publication record. Treat its spread as
in-sample literature evidence. Institutional persistence can reverse at longer
horizons, and broad 13F signals are now easy to reproduce.

The largest reconstruction risks are confidential-treatment omissions,
amendments, late filings, put/call rows, convertible or non-common securities,
delegated-discretion duplicates, value-unit changes, manager mergers, CUSIP
changes, stock splits, stale shares outstanding, and survivorship in the manager
panel. A corrected amendment must become visible only on its own acceptance
date; it must never rewrite an earlier snapshot.

## 6. Audit and locked definitions for F1–F3

### 6.1 F1 — XBRL accounting update and quality

**Decision: keep, with six frozen features.** Let standalone quarter values be
subscripted \(q\), let TTM be the sum of the last four valid standalone quarters,
and let

\[
\overline{A}_q=(Assets_q+Assets_{q-4})/2.
\]

The block is:

1. Revenue-growth acceleration

   \[
   \left(\frac{Revenue_q}{Revenue_{q-4}}-1\right)
   -
   \left(\frac{Revenue_{q-1}}{Revenue_{q-5}}-1\right).
   \]

2. Year-over-year operating-margin change

   \[
   \frac{OperatingIncome_q}{Revenue_q}
   -
   \frac{OperatingIncome_{q-4}}{Revenue_{q-4}}.
   \]

3. Cash profitability

   \[
   \frac{CFO_{TTM}}{\overline{A}_q}.
   \]

4. Accrual quality, signed higher-is-better

   \[
   -\frac{NI_{TTM}-CFO_{TTM}}{\overline{A}_q}.
   \]

5. Split-adjusted net share issuance, signed higher-is-better

   \[
   -\log\left(\frac{CommonSharesOutstanding_q}
   {CommonSharesOutstanding_{q-4}}\right).
   \]

6. Gross profitability

   \[
   \frac{GrossProfit_{TTM}}{\overline{A}_q}.
   \]

Drop generic debt growth: “total debt” is taxonomy-dependent and economically
incomparable for banks, insurers, and many REITs. Replace diluted weighted-average
share growth: it is an EPS denominator affected by options and convertibles, not
a clean issuance measure.

**Anchors and horizon.** Sloan, *The Accounting Review* 71, 1996, anchors the
long-horizon accrual effect
([paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2598)).
Novy-Marx, *Journal of Financial Economics* 110, 2013, anchors gross
profit/assets
([paper](https://doi.org/10.1016/j.jfineco.2013.01.003)).
Ball et al., *Journal of Financial Economics* 120, 2016, support cash-based
operating profitability
([paper](https://doi.org/10.1016/j.jfineco.2016.03.002)).
Jegadeesh and Livnat, *Journal of Accounting and Economics* 41, 2006, support
revenue surprise
([paper](https://doi.org/10.1016/j.jacceco.2005.10.003)).
These papers do not report a comparable large/mid-cap 21-day rank IC. Their
primary effects are quarterly-to-annual; therefore the honest 21-day prior is
“weak positive or zero,” not a borrowed portfolio-spread number. Accrual returns
are also concentrated in lower-price and less-liquid stocks
([Mashruwala, Rajgopal, and Shevlin, JAE 2006](https://doi.org/10.1016/j.jacceco.2006.04.004)).

**Source and clock.** Use the free SEC submissions and companyfacts APIs
([SEC API documentation](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)).
XBRL phase-in began in 2009; broad large/mid-cap coverage is safer from
2011/2012. Key every fact to its original accession's acceptance timestamp and
trade no earlier than the next session. Never reconstruct historical state from
the SEC frames endpoint or from the currently “latest” companyfact. Amendments
enter only on their own acceptance date.

Cash-flow values in 10-Qs are often year-to-date. Derive standalone quarters only
from contexts in the same accession, freeze tag fallbacks without returns,
exclude invalid units/periods, require positive assets and revenue denominators,
and separate financial-company applicability. Missing coverage is missing, not
zero.

### 6.2 F2 — Form 4 insider purchase intensity

**Decision: keep, but remove the historical non-10b5-1 field.** For reports
accepted in the last \(L\) sessions, retain transaction code P only for
nonderivative common equity with an exact share count and price. Code P means an
open-market **or private** purchase, so call these qualifying purchases unless
footnotes prove otherwise.

At rebalance \(t\), let \(W_{i,L,t}\) be qualifying transactions whose reports
were accepted in the preceding \(L\) sessions. For transaction \(k\), let
\(v_k=shares_k\times price_k\), \(a_k\) be its report's acceptance, and
\(MCAP_{i,a_k^-}\) be issuer market cap at the immediately prior close. Let
\(Owners_{i,L,t}\) be unique reporting-owner CIKs in \(W_{i,L,t}\). Freeze:

1. \(\log(1+\sum_{k\in W_{i,21,t}}v_k/MCAP_{i,a_k^-})\);
2. \(\log(1+|Owners_{i,21,t}|)\);
3. \(1[|Owners_{i,10,t}|\ge 2]\), the purchase-cluster flag; and
4. \(\log(1+\sum_{k\in W_{i,63,t}:\ opportunistic}
   v_k/MCAP_{i,a_k^-})\),
   opportunistic purchase intensity.

Classify owner \(o\) at the start of year \(Y\), using history available then:
routine if the owner made a qualifying trade in each of \(Y-1,Y-2,Y-3\) and at
least one calendar month is common to all three years; opportunistic if all three
years are observable but that rule fails; otherwise unclassified. Only
opportunistic purchase value enters feature 4. Freeze how ownership entities,
joint filers, corrections, price ranges, indirect holdings, and Form 4/A reports
are de-duplicated.

Lakonishok and Lee, *Review of Financial Studies* 14, 2001, find that purchases,
not sales, contain most of the predictability and warn that much of it comes from
smaller firms
([paper](https://doi.org/10.1093/rfs/14.1.79)).
Cohen, Malloy, and Pomorski, *Journal of Finance* 67, 2012, report about 82 bp per
month for value-weighted opportunistic trades and approximately zero for routine
trades
([paper](https://doi.org/10.1111/j.1540-6261.2012.01740.x)).
Neither paper supplies a directly comparable rank IC; expect a materially smaller
effect in this liquid universe and treat one month as the primary horizon.

Mandatory electronic Form 4 filing began June 30, 2003
([SEC rule](https://www.sec.gov/rule-release/33-8230)).
Use actual EDGAR acceptance plus one session, never transaction date or the
two-business-day due date. The Rule 10b5-1 checkbox applies only to reports filed
from April 1, 2023
([SEC rule summary](https://www.sec.gov/newsroom/modernizing-rule-10b5-1-insider-trading-plans));
historical blanks do not mean non-plan trades. This is the decisive reason to
remove the current non-10b5-1 feature.
The SEC's Form 4 instructions confirm that code P covers an open-market or
private purchase
([instructions](https://www.sec.gov/files/form4data%2C0.pdf)).

### 6.3 F3 — exact, signed SEC filing events

**Decision: keep only if a label-blind coverage gate passes.** Replace generic
NLP labels with four exact features:

1. \(-1[\text{8-K Item 4.02 accepted in the last 63 sessions}]\);
2. \(-\min(2,\text{count of Items 2.04, 2.05, 2.06, or 3.01 in 63 sessions})\);
3. \(-1[\text{NT 10-K or NT 10-Q accepted in the last 21 sessions}]\); and
4. \(+1[\text{initial Schedule 13D accepted in the last 21 sessions}]\).

Count each accession/item combination once, and exclude 13D/A amendments from
feature 4.

Do not include a generic Item 5.02 “executive turnover” flag. It mixes departures,
appointments, planned retirements, deaths, internal promotions, and forced
exits. It may enter only in a future cohort after a frozen parser distinguishes
those cases without seeing returns.

Before attaching returns, require for every feature at least 100 unique
issuer-events overall, at least 20 in each chronological half, at least 95%
identifier-match success, and nonzero coverage in at least 75% of monthly
cross-sections. These are engineering gates, not evidence of alpha. If any field
fails, park that field; if fewer than three remain, park F3 as a family.

Keep these sparse fields as signed indicators/counts. Scale them from the
expanding training window; do not cross-sectionally z-score a date with one event,
which would manufacture a large positive exposure and small negative exposures
for every non-event. Spearman IC with many ties is only a secondary diagnostic;
also report an acceptance-date event study with the same frozen clock.

Brav et al., *Journal of Finance* 63, 2008, document a roughly 7% activist
announcement-window return and continued price response around initial 13D
activism, but also substantial decline in the effect during their own sample
([paper](https://doi.org/10.1111/j.1540-6261.2008.01373.x)).
The distress and late-filing fields have event-specific literature but no
credible common 21-day rank-IC estimate. Published IC is therefore unavailable;
F3 is an event-risk block, not a calibrated return forecast.

The modern 8-K item taxonomy began August 23, 2004
([SEC 8-K rule](https://www.sec.gov/rules-regulations/2004/03/additional-form-8-k-disclosure-requirements-acceleration-filing-date)).
EDGAR itself has broad electronic history from the mid-1990s
([SEC history](https://www.sec.gov/info/edgar/regoverview.htm)).
Schedule 13D's filing deadline changed from 10 calendar days to five business
days on February 5, 2024, and machine-readable filing became mandatory only on
December 18, 2024
([SEC rule](https://www.sec.gov/rules-regulations/2023/10/33-11180)).
Historical 13D therefore requires deterministic HTML/text parsing and a regime
flag. Every signal uses acceptance plus one session; never use the ownership
threshold-crossing date.

## 7. Removal decision for F4 — FINRA short data

Remove the entire block from external_v1.

1. FINRA states explicitly that daily short-sale volume is off-exchange
   transaction flow, is not consolidated with exchange activity, excludes
   nonpublic transactions, and is not short interest
   ([FINRA notice](https://www.finra.org/rules-guidance/notices/information-notice-051019)).
   A market maker can also mark a facilitation trade short without expressing a
   bearish position.
2. The two short-volume-ratio fields are transformations of that same flow. The
   short-interest change and days-to-cover fields instead use a twice-monthly
   position data set. Combining them does not create one coherent family.
3. Boehmer, Jones, and Zhang, *Journal of Finance* 63, 2008, use proprietary NYSE
   system-order data, not the public FINRA off-exchange ratio
   ([paper](https://doi.org/10.1111/j.1540-6261.2008.01324.x)).
   Rapach, Ringgenberg, and Zhou, *Journal of Financial Economics* 121, 2016,
   study aggregate short interest as an aggregate-market predictor, not this
   stock-level construction
   ([paper](https://doi.org/10.1016/j.jfineco.2016.03.004)).
4. Daily facility files begin in November 2009, but consolidated NMS files begin
   only in August 2018. The current free exchange-listed short-interest files
   begin in June 2021
   ([FINRA catalog](https://www.finra.org/finra-data/browse-catalog/equity-short-interest/files)).
   A 756-session complete window first becomes available around mid-2024.

If revisited later, short interest keyed to its publication date and
off-exchange short-sale flow must be two separate, forward-registered families.
Neither should be called institutional positioning.

## 8. Other candidates reviewed and not admitted

### Filing-text change

This was the closest alternative. Cohen, Malloy, and Nguyen, “Lazy Prices,”
*Journal of Finance* 75, 2020, use 1995–2014 filings and report spreads as high
as 188 bp per month for textual change
([paper](https://doi.org/10.1111/jofi.12885)).
However, newer evidence is a direct universe/horizon warning: a 2026 *Journal of
Financial and Quantitative Analysis* study finds no significant large-cap
high-minus-low similarity spread, and standalone cosine similarity is not
significant at one- or three-month horizons
([paper](https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/attentive-options-traders-textual-changes-to-10ks-and-option-volatility-smirk/77A7F2CC90308A364825BA07B4D8CC02)).
The stronger results are small-cap/non-S&P and longer-horizon. Park filing text
for a separately registered 6–9 month study; do not use it to fill a 21-day
large/mid-cap slot.

### Post-earnings-announcement drift

It is economically coherent and free XBRL can approximate surprises, but this
would overlap F1 and create another earnings-feature search. In the most liquid
stocks, Chordia et al., *Financial Analysts Journal* 65, 2009, report only 0.04%
per month for the value-weighted drift strategy versus 2.43% in illiquid stocks,
with transaction costs absorbing most returns
([paper](https://doi.org/10.2469/faj.v65.n4.4)).
Keep any frozen revenue acceleration inside F1; do not open F6.

### Analyst revisions, patents, jobs, news, and options

Analyst estimate histories with reliable as-of vintages are not available from a
comparable free source. Patents have a much longer economic horizon and difficult
issuer mapping. Jobs and news lack a trustworthy free historical archive.
Options-derived history in the proposed source begins only in 2024. These remain
future-only ideas.

## 9. Locked testing and portfolio protocol

### 9.1 Primary estimand

IC is a model diagnostic. The investment question is the paired incremental net
return of a family or the frozen all-family model relative to focused-4:

\[
d_{j,t}=
\left(R_{j,t}-c\,TO_{j,t}\right)
-
\left(R_{base,t}-c\,TO_{base,t}\right), \qquad c=7.5\text{ bp}.
\]

Use one nonoverlapping observation per monthly rebalance. Report the Spearman IC
series, gross active return, net active return, active risk, maximum drawdown,
beta, sector exposures, turnover, capacity proxy, and break-even cost, but do not
let a favorable secondary metric rescue a failed primary net result.

### 9.2 Multiplicity and future evidence

1. Freeze one all-family model before the next unseen cohort. Its paired net
   result versus focused-4 is the primary claim. Allocate two-sided
   \(\alpha=0.025\) to it.
2. Allocate the other \(\alpha=0.025\) to the four secondary family add-on
   comparisons and control that familywise error with a
   time-block Romano–Wolf max-t/stepdown procedure
   ([Romano and Wolf, Econometrica 2005](https://onlinelibrary.wiley.com/doi/10.1111/j.1468-0262.2005.00615.x)).
   A simpler conservative fallback is Holm/Bonferroni; under this alpha split,
   Bonferroni requires \(p<0.00625\) for each of four comparisons.
3. Resample complete cross-sections together and time in blocks. Four hundred
   stocks on one date are not 400 independent trials.
4. Predeclare at most two efficacy looks, for example after 24 and 48
   nonoverlapping monthly cohorts, with an alpha-spending rule. Twelve to
   eighteen months is a data-quality/futility checkpoint, not strong
   confirmation.
5. No feature salvage, sign flip, new interaction, alternate horizon, weekly
   version, cost change, or “winner union” after seeing a cohort. A redesign
   starts a new future cohort.

Harvey, Liu, and Zhu, *Review of Financial Studies* 29, 2016, argue that a newly
mined factor generally needs a t-statistic above 3
([paper](https://doi.org/10.1093/rfs/hhv059)).
McLean and Pontiff, *Journal of Finance* 71, 2016, find average anomaly returns
26% lower out of sample and 58% lower after publication
([paper](https://doi.org/10.1111/jofi.12365)).
These are reasons to use a high hurdle, not formulas for “adjusting” the old
sample into a holdout.

### 9.3 Turnover-constrained implementation

Replace the top-10 long-only rule with a benchmark-relative rank tilt:

- long-only, fully invested;
- per-name active-weight cap;
- broad-industry active-weight bands;
- portfolio-beta band around the benchmark;
- score-entry and score-exit buffers fixed before testing; and
- hard annual gross-traded-notional cap
  \(\sum_t\sum_i|w_{i,t}-w_{i,t-1}|\le4.0\).

At 7.5 bp per traded dollar, that cap costs approximately 30 bp/year. The
register's 52× turnover must be gross traded notional because
\(52\times7.5\text{ bp}=3.9\%\). If conventional one-way turnover
\(\frac12\sum|\Delta w|\) is used instead, the equivalent cap is 2×. State the
definition everywhere.

A family succeeds only if the multiplicity-adjusted lower confidence bound for
mean \(d_{j,t}\) is positive, the turnover cap is respected, and exposures stay
inside their frozen bands. A lower gross IC with materially better net utility is
acceptable; a high IC that recreates 52× turnover is not.

## 10. Required point-in-time data audit before Stage 2

Stage 2 must not start until this checklist is saved with code and data hashes:

1. **Universe:** date-specific eligibility uses lagged liquidity; delisted names,
   bankruptcies, ticker changes, and historical constituents are retained.
2. **Identifier bridge:** every ticker–CIK–CUSIP mapping has effective dates.
   Report match rates by source, year, sector, and market-cap bucket.
3. **Availability:** store source acceptance/publication timestamp, ingestion
   timestamp, and first tradable session separately. Weekend and after-close
   rules are deterministic.
4. **Revision lineage:** original filing and every amendment are immutable
   versions. No restatement, amended Form 4, amended 13F, or corrected vendor
   record rewrites history.
5. **Market data:** returns use total-return-adjusted prices; PIT market cap,
   volume, shares, and split handling do not use a future adjustment state.
6. **Coverage:** missing, inapplicable, parser failure, and true zero are distinct.
   Missingness indicators are frozen and sector/source coverage is reported.
7. **Feature construction:** XBRL tag fallbacks, event taxonomies, winsor limits,
   scaling, ridge penalty grid, and imputation are learned or fixed within the
   walk-forward process only. Dense continuous fields may use each date's
   cross-section; sparse F2/F3 indicators use expanding-training-window scales,
   not same-date z-scores. Ridge tuning uses inner training folds only and is
   fixed before each held-out prediction.
8. **Validation:** label overlap is purged; monthly cohorts are nonoverlapping;
   all stocks for a date remain in the same resampling unit.
9. **Audit artifact:** persist raw accession/file IDs, source checksums, parser
   version, feature manifest, universe snapshot, model configuration, and
   portfolio-constraint configuration for every rebalance.

### Final recommendation

Proceed with **F1 + F2 + conditional F3 + F5**, alongside the focused-4 price
baseline, in one frozen monthly, turnover-constrained design. Remove F4. Do not
add filing text or PEAD to external_v1. Regard the next 12–18 months primarily as
a pipeline and effect-size checkpoint; durable evidence requires a longer
unseen cohort.
