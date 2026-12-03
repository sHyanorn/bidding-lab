# Pre-registration: CTCVR models, bids and daily budget pacing on the Criteo Attribution dataset

Figures from the data were filled in from the per-day counts (Section 10) and the conversion counts (Section 3) before this file was committed; nothing else of the data was read before that commit. "The paper" is Diemert et al. (2017), arXiv 1707.06409 version 2. Page numbers of arXiv papers are PDF pages (Gaitonde et al.'s PDF page 10 is printed 9); those of Hanley and McNeil are journal pages. Section 5 states every definition the rules below use; `docs/METHODS.md` at the commit of this file gives the full formulas and settings ("METHODS n" is its Section n).

## 1. Questions

A bidder in a second-price auction bids the value of a conversion times its predicted probability (the paper, Eq. 4, page 5). The paper replays logged auctions with logistic-regression bidders and compares them by utility (Tables 1 and 2, pages 11 and 12); its offline replay has no budget. Multi-task models such as ESMM report AUC gains on conversion prediction (ESMM, Table 2, page 4) but not what the gains are worth in bids. This study asks:

- Q0. On the released file, does this implementation reproduce Table 1 of the paper: the attribution bidder AB over the last-click bidder LCB, +12.32% in `U_A` and -14.15% in `U_LC`, at β = 1000?
- Q1. On the test days, how do a logistic regression (LR), the product of two single-task DeepFM models (PROD) and ESMM differ in CTCVR AUC? Is ESMM's conversion-rate estimate above the observed post-click rate, as ESCM² Theorem 1 implies under its assumptions (page 3) and its Section 5.3 tests (page 8)?
- Q2. Do the AUC differences carry into the utility of the bids `cpo x pCTCVR` on the logged auctions?
- Q3. Under a daily budget per campaign of a fraction `r` of its logged spend, how do no pacing, PID pacing and dual-gradient pacing compare in utility, and does the order of the models from Q2 hold under a budget?

"Cannot be told apart" is an answer to Q1 to Q3; each such result states the smallest difference the test days could have detected.

## 2. Data and fixed inputs

| File | Source | Bytes | SHA-256 | Terms |
|---|---|---|---|---|
| `criteo_attribution_dataset.tsv.gz` | `https://huggingface.co/datasets/criteo/criteo-attribution-dataset`, revision `904188a63cbad78bee43cd26ff5ee4ac77903986` | 653,015,824 | `94ac7a465564349bc7ba008602211d5990a3c53cc133abc0aadef61ea2391a98` (published file index; confirmed at download on 2026-12-03 and recorded in `records/counts.json`) | CC BY-NC-SA 4.0 |

- Columns used: `timestamp`, `campaign`, `conversion` (counts only), `conversion_timestamp`, `conversion_id`, `attribution`, `click`, `click_pos`, `click_nb`, `cost`, `cpo`, `time_since_last_click`, `cat1` to `cat9`. `uid` is not used.
- The repository holds download code, checksums, per-day counts and aggregate results; never data, predictions, model files or any row-level value.

## 3. What was seen before this registration

Data, after the download: per day, the number of rows, clicks, rows with `conversion = 1`, last-click attributed conversions (`lc = 1`) and CTCVR positives (`click x lc = 1`), in `records/counts.json` and in Section 10. Then, with the owner's approval, counts of `conversion_id` in `records/conversion-counts.json`, because `lc` marked 216,528 rows while the dataset README states about 45K conversions: the file has 435,810 distinct `conversion_id` on 806,196 rows with `conversion = 1`; the 216,528 `lc` rows carry 215,849 `conversion_id`, 679 of them with two `lc` rows and none with more; no two `lc` rows share both `conversion_id` and `timestamp`. On test days 22 to 28: 110,403 distinct `conversion_id` on 169,950 rows with `conversion = 1`; 44,786 `lc` rows on 44,745 `conversion_id`, 41 of them with two. So `lc` marks at most one row per conversion except for 679 conversions with two, and the README's figure of about 45K conversions does not match the file. On the test days 22 to 28 alone there are 44,786 `lc` rows, close to that figure; the README does not say what it counts. The labels keep the notebook's definition (Section 5). No other column was summarised, no row was looked at, no model was fitted.

Sources read:
- The paper, Sections 2 to 4 (pages 3 to 14): the bidders, the utilities (Eq. 7 to 13), the protocol (page 11), Table 1 (page 11), Table 2 (page 12) and the global λ of about 6.25e-6 (page 9).
- The notebook `Experiments.ipynb` at the revision above: 38 cells, 26 of them code, none with stored outputs. Its full-run cell (34) tests days 22 to 28 with 21 training days and `2^18` hash columns; the default of its `evaluate_slices` (cell 32) is `2^24`. The paper does not state the hash size. The gradient function the notebook passes to its λ optimiser (cell 15) is not the derivative of the objective it minimises.
- ESMM (Ma et al. 2018): Eq. 3, the protocol and Table 2 on its public dataset (CTCVR AUC 62.07 for BASE, 65.32 for ESMM, page 4).
- ESCM² (Wang et al. 2022): Theorem 1 with its assumptions (page 3) and Section 5.3 (page 8).
- DeepFM (Guo et al. 2017), BARS-CTR (Zhu et al. 2020, abstract), Zhang et al. (2016) on PID control in bidding, Gaitonde et al. (arXiv 2205.08674 version 6) on gradient-based pacing, Hanley and McNeil (1982).

Software: nothing was run on the data.

## 4. Order of work and what is read when

| Step | Reads | Starts after |
|---|---|---|
| R0 Download and counts | the archive's SHA-256; six columns (`timestamp`, `click`, `conversion`, `attribution`, `click_pos`, `click_nb`) for the per-day counts; with the owner's approval, these six and a seventh, `conversion_id`, for the conversion counts of Section 3 | nothing |
| R1 Registration | nothing | R0; S1 to S4 applied |
| R2 Whole-file checks and copies | all rows, for the checks of S5 only; writes days 0 to 21 to one Parquet file and days 22 to 28 to a second, the test file | R1 |
| R3 Anchor development | days 0 to 21 only | R2 |
| R4 Anchor read | the test file, by the anchor code only (Section 7) | R3; a read entry committed |
| R5 Main development and freeze | days 0 to 21, as often as needed: vocabularies, the network search, selection, final fits, ONNX and int8 exports, the agreement checks of S7, pacing tuning, the dry run; then the manifest of the frozen set (Section 6) | R4's label (Section 7) |
| R6 Main read | the test file, once, for every output of Sections 8 and 9 | R5; the manifest and a read entry committed |

- The test file is opened only by R2 (writing it), R4 and R6. Days 29 and later are not copied and not used.
- After R4, the anchor's outputs are known. From then on an amendment may only let a registered step run as registered (memory, disk, an interrupted process, a defect in code that does not do what this file or METHODS states); grids, pacers, statistics and labels do not change.
- The dry run (R5) computes every output of Sections 8 and 9 on validation days with the frozen set and is reported; it enters no label.

## 5. Definitions

Every rule in Sections 7 to 11 uses only the terms below.

Rows and days
- Day `d = floor(timestamp / 86400)`, `timestamp` in seconds from the first impression (notebook cell 5). Training days 0 to 18, validation days 19 to 21, test days 22 to 28. Each row is one impression. "Test rows" are all rows of days 22 to 28; H1 to H5 use all of them unless a rule names a subset.
- Campaign-day: the rows of one campaign on one day. Campaign-days in scope: test campaign-days with at least 200 rows and a positive logged spend, the sum of `cost` over the campaign-day's rows.

Labels
- `click`: the column. `lc = attribution x [click_pos = click_nb - 1]`, a last-click attributed conversion (the notebook's `last_click`). CTCVR label `y = click x lc`; CVR label `lc` on clicked rows.

Models
- Anchor bidders LCB and AB (Section 7): logistic regressions as the notebook builds them, used only in Section 7.
- LR: a separate logistic regression trained on `y` over training rows, with the eleven fields `campaign`, `cat1` to `cat9` and a bucket of `time_since_last_click`.
- CTR-DeepFM (label `click`, all training rows) and CVR-DeepFM (label `lc`, clicked training rows); PROD = CTR-DeepFM's `pCTR` x CVR-DeepFM's `pCVR`.
- ESMM: one shared embedding and two DeepFM towers giving `pCTR` and `pCVR`, trained on all training rows with the loss of `pCTR` on `click` plus that of `pCTR x pCVR` on `y`; its `pCTCVR = pCTR x pCVR`.
- Each network's configuration is selected on validation days by CTCVR log loss from 10 configurations, then fitted with seeds 0 to 4. LR has one fit.

Predictions and utilities
- H1 and H2 use raw predictions. Bids (H3 to H5) use calibrated `pCTCVR`: on each day, `p x ȳ / mean(p)`, with `ȳ` the mean of `y` over training days and `mean(p)` over that day's rows.
- Row `i`: value `v_i = cpo_i`, price `c_i = cost_i`, bid `b_i = p_i v_i`, won if `b_i > c_i`. Utility at β = ∞: `sum over won rows of (a_i v_i - c_i)`. At finite β the price is drawn from a Gamma distribution with shape `β c_i + 1` and rate β, and the utility is the expectation of the same sum (METHODS 8; the paper, Eq. 9 and 10).
- `U_LC`: attribution `a_i = lc_i` (anchor) or `y_i` (H3 to H5). `U_A`: `a_i` is the bid factor `1 - exp(-λ t_i)` of the row (`t` the time since the last click; 1 if no earlier click), divided by the sum of these factors over the rows of the same attributed conversion; 0 on rows of no attributed conversion. `U_A*`: the same without the division.

Budget replay and pacers
- For each campaign-day in scope and `r` in {0.25, 0.5}: budget `B = r x` that campaign-day's logged spend. Rows in time order; the pacer's bid is capped at the remaining budget; a won row pays its `cost`. Budgeted utility: `U_LC` at β = ∞ over the won rows, summed over campaign-days in scope. Budget-binding: the unpaced bids without a budget would spend at least `B`.
- Pacers: `none` bids `v p`; `pid` bids `v p exp(φ)` with `φ` updated hourly from the gap between planned and spent share of the budget, `φ <= 0`; `dual` bids `v p / (1 + μ)` with `μ` updated hourly by a gradient step on the same gap. Both share one hourly plan from each campaign's spend on earlier days. Each pacer's configuration is selected per model and `r` on validation days from 24 configurations and frozen (Section 6).

Statistics
- Main resampling: campaigns. 2,000 replicates draw campaigns with replacement; every statistic is recomputed with each campaign's draw count as its weight; models and predictions stay fixed; all contrasts in a replicate use the same draw (paired).
- Contrast `D`: an AUC difference (absolute); a utility contrast is relative, `U(first) / U(second) - 1`, when `U(second) > 0`, otherwise the absolute difference. Point value, interval, p-value and MDD are on the contrast's own scale. AUC is pooled over the rows evaluated.
- Interval: 95% percentile of the replicate values. Test: two-sided; p-value twice the smaller of the shares of replicate values of `D` at or below 0 and at or above 0, capped at 1. Holm's step-down procedure within each family of Section 9 at family-wise level 0.05.
- MDD: `2.80 x` the standard deviation of the replicate values of `D`, the difference a two-sided 5% test detects with 80% power, unadjusted for multiplicity.
- Within 3%: the 90% percentile interval of a relative contrast lies inside (-0.03, 0.03), which is two one-sided 5% tests; it is not adjusted for multiplicity.
- Seed rule: point values use seed 0. For a contrast involving a network, the five values at seeds 0 to 4 (seed `s` with seed `s`; LR has one fit) all have the sign of the seed-0 value.
- Anchor intervals: rows (not campaigns) resampled 2,000 times with replacement, paired across LCB and AB, as the paper resampled displays.
- Design power (Section 10): `A`, an assumed AUC level of the models, and `ρ`, an assumed correlation of two models' AUC estimates on the same rows; the standard error of an AUC from Hanley and McNeil (1982), page 32, with their `Q1` and `Q2` of page 33; design MDD `2.80 x sqrt(2 (1 - ρ)) x SE`.

Checks of the serving path (S7)
- On every validation row, `|p_torch - p_ONNX| <= 1e-5`; the Go replay and a Python reference replay, given the same scores, give identical wins and totals for every model, pacer, `r` and selected configuration.

## 6. Frozen set

For the main read: LR; CTR-DeepFM, CVR-DeepFM and ESMM at their selected configurations, seeds 0 to 4; their ONNX exports and int8 exports; the vocabularies; the calibration target `ȳ`; the plan shares; the selected `pid` and `dual` configurations per model and `r`; the commit of the trial records that the selection read. A manifest lists their SHA-256, the selected configuration indices and the commits; it holds no row-level value and is committed before R6.

## 7. Anchor (Q0)

- Bidders as the notebook builds them (METHODS 5.1): `campaign` and `cat1` to `cat8` hashed into `2^18` columns; scikit-learn's L-BFGS logistic regression at its defaults; LCB trained on `lc`; AB trained on `attribution`, its prediction times the bid factor. λ is fitted once on days 1 to 20 with the notebook's objective and, as in the notebook, its supplied gradient function `attr_nllh_grad` unchanged. Each test day `d` from 22 to 28 is predicted by bidders trained on days `d - 21` to `d - 1`, so test days 22 to 27 also train later test days. Predictions are calibrated to the mean of `lc` over the same 21 days (notebook cells 22 and 27).
- Statistics: `r_A = U_A(AB) / U_A(LCB) - 1` and `r_LC = U_LC(AB) / U_LC(LCB) - 1` at β = 1000, utilities summed over the seven test days, with 95% anchor intervals.
- Tolerances:
  - `t_A = 0.030`: Table 2 gives LCB and AB under `U_A` at β = 1000 as 1679 ± 31 and 1886 ± 39 (page 12); the notebook computes each ± as half the width of a 95% percentile interval over resampled displays (cell 29); so an unpaired difference has a 95% half-width of `sqrt(31^2 + 39^2) / 1679 = 0.0297`.
  - `t_LC = sqrt(h_LCB^2 + h_AB^2) / |U_LC(LCB)|`, with `h_b` half the width of the 95% percentile interval of bidder `b`'s `U_LC` over the 2,000 row replicates: the same construction as `t_A`, computed from this study's own replicates in the anchor read. `t_A` cannot be borrowed for `r_LC`: the paper gives no interval for `U_LC` (Table 2 has `U_A` and `U_A*` only), and `U_LC` credits only last clicks, a different set of rows from `U_A`'s weights, so its relative error need not equal `U_A`'s. The same construction for `U_A` is reported beside 0.030.
- Labels, rules in order:
  1. "reproduced": `|r_A - 0.1232| <= t_A`, `|r_LC + 0.1415| <= t_LC`, `r_A > 0`, `r_LC < 0`, and both 95% intervals exclude 0.
  2. "direction reproduced": both signs and both intervals as in rule 1, at least one point value outside its tolerance.
  3. "not reproduced": otherwise.
- Reported, no rule: λ against 6.25e-6, flagged if their relative difference exceeds 1%, and beside it the λ found with the exact derivative of the objective (descriptive; a flag changes no label); win rates against Table 2's 0.94 (LCB) and 0.89 (AB); `U_A` at β = 1000 against 1679 and 1886; `U_A` at β = ∞ against 3383 and 3549; `U_A*` at β = 1000 against 2852 and 3396 and at β = ∞ against 5105 and 5408 (all page 12); the run with `2^24` hash columns, under its own memory limit of 6 GiB, reported as not run if it exceeds it; intervals with campaigns as the resampling unit.
- Causes looked for when the label is not "reproduced": the λ optimiser gradient; λ; the feature set (the paper hashes "all the variables", page 11; the notebook hashes nine fields, cell 8); hash size and sign handling; solver iterations; the calibration target; which days are tested (the notebook tests 22 to 28, the paper states "the last 7 days"); the file. Variants are reported beside the registered anchor and never replace it. A defect, code that does not do what METHODS 5.1 states, is fixed by an amendment and the anchor is read a second time; both reads are reported.
- Consequences:
  - "reproduced": the labels, utilities and bidding code match the paper's on this file; R5 starts.
  - "direction reproduced": R5 starts; the gap is reported with the causes found.
  - "not reproduced": R5 starts. H1 and H2, which use no utility, keep their labels. H3 to H5 are computed and reported without labels, marked "anchor not reproduced".

## 8. Main propositions

Labels for a contrast `D` in a family (Section 5 defines every term), rules in order:
- "higher": Holm-adjusted p < 0.05, `D > 0` and the seed rule holds;
- "lower": Holm-adjusted p < 0.05, `D < 0` and the seed rule holds;
- "within 3%" (relative utility contrasts only): the 90% interval lies inside (-0.03, 0.03);
- "undecided", reported with the contrast's MDD.

Every label is reported with its point value, 95% interval and MDD; every relative utility contrast also with whether its 90% interval lies inside (-0.03, 0.03). A "higher" or "lower" utility label whose 90% interval lies inside that band is a difference of no practical size. The 3% margin is relative, so it applies to every utility here (`U_LC` at β = 1000, budgeted utility at β = ∞): the paper calls a 2.3% difference in `U_A` (FCB 1843, AB 1886, Table 2) "quite on par" (pages 11 and 12), its only statement of a negligible gap.

No outcome of H1 to H5 changes what runs next: the order of work is Section 4 and the stops are Section 11. The consequences below are what each label lets the report state.

### H1. CTCVR AUC (Q1)

- Contrasts on all test rows, raw predictions, seed 0: ESMM - PROD, ESMM - LR, PROD - LR. Family F1: these 3.
- Reported, no rule: log loss contrasts; mean ratio and calibration error of each model; CVR AUC on clicked test rows for ESMM and CVR-DeepFM; CTR AUC for ESMM and CTR-DeepFM; values per test day; the ESMM paper's protocol, ESMM's `pCVR` times CTR-DeepFM's `pCTR` against PROD (both then share one CTR network, as every model did in the ESMM paper's CTCVR task, page 4), beside the ESMM paper's gain of 0.0325 of ESMM over BASE under that protocol (Table 2).
- Expected: ESMM above PROD, from the ESMM paper; BARS-CTR found that "with sufficient hyper-parameter search and model tuning, many deep models have smaller differences than expected" (abstract), so the gap may be small.
- Consequences: ESMM - PROD "higher": on this data, ESMM's own `pCTCVR` ranks better than separate CTR and CVR networks with the same towers. "undecided": no difference is shown, and differences below the MDD were not testable. "lower": ESMM's own `pCTCVR` ranks worse than PROD here at this tuning budget. ESMM - LR or PROD - LR "higher": the network ranks better than a linear model of the same fields; "lower": the network as tuned here ranks worse than that linear model. All statements say "as implemented here, 10 configurations per network".

### H2. ESMM's conversion-rate estimate (Q1)

- Statistic: `R`, ESMM's mean raw (uncalibrated) `pCVR` at seed 0 over all test rows, divided by the observed post-click rate, the sum of `y` over the sum of `click` on test rows, with its 95% interval. One test, outside the families.
- Labels: "above observed" if the interval's lower end exceeds 1; "below observed" if its upper end is below 1; otherwise "not distinguishable".
- Reported, no rule: the same ratio for CVR-DeepFM; the mean ratio of `pCTR` and of `pCTCVR` for each model on test rows; `R` on validation days.
- Consequences: "above observed" agrees with ESCM² Theorem 1 and its Section 5.3 check on this data. "not distinguishable": the bias is not shown at this size. "below observed" runs against the direction of that theorem and check; the report states it with ESMM's `pCTR` and `pCTCVR` mean ratios, because the theorem assumes a fully trained ESMM (its Eq. 10) and those ratios show whether the trained ESMM fits its two trained outputs. In every case, bids use `pCTCVR`, which ESMM fits directly, so a bias in `pCVR` matters for bids only as far as ESMM's `pCTCVR` mean ratio departs from 1 (reported).

### H3. Utility of the bids without a budget (Q2)

- Statistic: `U_LC` at β = 1000, calibrated predictions, all test rows, seed 0. Contrasts, relative to the second model: ESMM over PROD, ESMM over LR, PROD over LR. Family F2: these 3.
- Reported, no rule: the same contrasts at β = ∞, also labelled by the rules above with unadjusted p-values (they are the reference for H5); raw predictions; `U_A`; win rates; per test day.
- Agreement of H1 and H3 per pair: "agree" (both "higher" or both "lower"), "AUC only" (H1 "higher" or "lower", H3 not), "utility only", "opposite", "neither".
- Consequence: per pair, whether a ranking difference carries into the value of bids under the paper's utility.

### H4. Pacers under a budget (Q3)

- Statistic: budgeted utility (Section 5), calibrated predictions, seed 0. For each model and `r` in {0.25, 0.5}: `pid` over `none`, `dual` over `none`, `dual` over `pid`, relative to the second. Family F3: these 18.
- Expected: `pid` and `dual` above `none`. Without pacing a budget goes to the first auctions of the day with `v p > c`; a pacer lowers bids so that the budget reaches the auctions with more value per cost over the whole day. No direction is expected between `dual` and `pid`.
- Reported, no rule: number of campaign-days in scope and how many are budget-binding; per pacer, value, spend, median spend ratio, share of budget-binding campaign-days with spend ratio at least 0.95, mean exhaustion time (METHODS 9); the 96-slice sensitivity run.
- Consequences: per model and `r`, which pacer gives more utility on the replayed auctions, and how early each spends the budget. A pacer "lower" than `none` is reported as such: on these auctions its bid shading lost more value than the budget it saved for later auctions.

### H5. Models under a budget (Q3)

- Statistic: as H4 with `dual`, fixed before any result because its update has a regret guarantee (Gaitonde et al., page 20) and it never bids above value; H4's outcome does not change this. Contrasts: ESMM over PROD, ESMM over LR, PROD over LR, for each `r`. Family F4: these 6.
- Reported, no rule: the same with `pid`; per pair and `r`, agreement of H5 with the same pair's unbudgeted β = ∞ contrast of H3, with the categories of H3, so that only the budget differs between the two.
- Consequence: per pair and `r`, whether the order without a budget holds when budgets bind. Where the unbudgeted contrast is "undecided" or "within 3%", there is no order to hold and the H5 label is read on its own.

## 9. Families and multiple comparisons

F1 (3), F2 (3), F3 (18) and F4 (6) are Holm families at family-wise level 0.05. H2 is one test. The anchor (Section 7) and every "reported, no rule" item carry no family. The families are not combined: each answers its own question. "Within 3%" and the MDD are not adjusted for multiplicity, so in F3 "within 3%" is easier to reach than "higher" or "lower"; it describes size, and the Holm labels decide direction.

## 10. Power at design

Filled from `records/counts.json` before commit. `n_A`: CTCVR positives (`click x lc = 1`) on test days 22 to 28; `n_N`: other test rows.

| Quantity | Rule | Value |
|---|---|---|
| Test rows, days 22 to 28 | sum of daily rows | 3,537,873 |
| `n_A` | sum of daily `click x lc` counts, days 22 to 28 | 44,786 |
| Rows with `lc = 1` and `click = 0` | daily `lc` count minus daily `click x lc` count, summed | 0 |
| CTCVR positives, training days 0 to 18 and validation days 19 to 21 | sums | 136,653 (days 0 to 18); 22,365 (days 19 to 21) |
| Clicks, training days 0 to 18 (CVR-DeepFM training rows) | sum | 3,669,428 |
| `SE(A)` for A in {0.65, 0.70, 0.80, 0.90} | Hanley and McNeil (Section 5) with `n_A`, `n_N` | 0.001421 (A = 0.65); 0.001394 (A = 0.70); 0.001263 (A = 0.80); 0.000977 (A = 0.90) |
| Design MDD for ρ in {0.5, 0.8, 0.9} | `2.80 x sqrt(2 (1 - ρ)) x SE(A)` | A = 0.65: 0.003978, 0.002516, 0.001779; A = 0.70: 0.003905, 0.002469, 0.001746; A = 0.80: 0.003537, 0.002237, 0.001582; A = 0.90: 0.002735, 0.001730, 0.001223 (ρ = 0.5, 0.8, 0.9 in that order) |
| Conversion-row rate of each test day over the mean daily rate of days 0 to 21 | daily rows with `conversion = 1` / daily rows; the mean is the unweighted mean of the 22 daily rates | day 22: 1.026641; day 23: 0.983301; day 24: 0.977982; day 25: 0.920848; day 26: 0.943278; day 27: 0.980146; day 28: 1.013118 |

- A and ρ are assumptions: no model has been fitted. S3 uses A = 0.65, the level of the CTCVR AUCs in the ESMM paper (0.6207 to 0.6532, Table 2), which gives a larger error than higher levels, and ρ = 0.8, which has no source. Registered MDDs come from the bootstrap at R6.
- For scale, with 3,850,000 negatives (7/30 of 16.5M rows) and ρ = 0.8, the design MDD reaches 0.0325 at `n_A` = 267 for A = 0.65, 257 for A = 0.70 and 212 for A = 0.80; it is 0.010 at `n_A` = 2,812, 2,713 and 2,231.
- Utilities: Table 2's half-widths for `U_A` at β = 1000 (31 and 39 on 1679 and 1886) imply an unpaired MDD of `2.80 x sqrt(31^2 + 39^2) / 1.96 / 1679 = 0.042` of LCB's value. Paired contrasts on the same auctions have smaller errors; campaign resampling has larger ones. No design figure is registered for utilities.

## 11. Stop conditions and their consequences

Before R1, from the counts. Each is applied before the registration is committed; the draft is revised and the change logged in it.
- S1. SHA-256 other than in Section 2: the file is downloaded once more; if it still differs, the study ends, since no other source of the file exists.
- S2. Total rows outside [16,450,000, 16,550,000) (the README's 16.5M), or a day from 0 to 28 without rows: the study ends, since the file then differs from the one the README describes or lacks days the protocol needs.
- S3. Design MDD at A = 0.65 and ρ = 0.8 above 0.0325 (`n_A` below 267), the ESMM paper's CTCVR gain over BASE (Table 2), used as a size reference: H1, H3 and H5 are computed and reported without labels; Q0, H2 and H4 keep theirs.
- S4. A test day whose conversion-row rate is below half the mean daily rate of days 0 to 21 (its labels may be cut off by the end of the log): every label stands; every H1 to H5 result names the flagged days and is also reported, without labels, on the other test days.

At R2, on all rows, before any fit:
- S5a. Rows with a missing value in a used column are removed from every step; their number is reported.
- S5b. Rows of the λ fit (the notebook's rows with `click_pos = click_nb - 1`) whose delay `x` is not positive (`x = conversion_timestamp - timestamp` on rows with `conversion = 1`, -1 otherwise, as the notebook sets it) are left out of the λ fit, where the likelihood has no value for them; their number is reported.
- S5c. More than 6% of rows with `cpo <= 0`: the study ends before any fit. Such a row is never won when its `cost` is positive, and Table 2's win rate of 0.94 for LCB leaves room for at most 6% of rows that cannot be won. Otherwise these rows stay as released and their share is reported. Rows with `cost < 0` stay as released and are counted.
- Reported: rows with `lc = 1` and `click = 0`; days after 28 and their rows (not used).

After R4: S6 is the anchor's label; its consequences are in Section 7.

Before R6:
- S7. A failed check of Section 5 (`|p_torch - p_ONNX| > 1e-5` on a validation row, or the two replays differing on the same scores): no test row is read; the code is fixed without changing a registered setting, the failed check and every later check are rerun, and the fix is an amendment. If the export cannot reach 1e-5 without such a change, the ONNX outputs are used, being the frozen serving path, and the largest difference is reported.
- S8. A non-finite validation prediction: in the search, that trial counts as infinite log loss and is not selected; in a final fit at any seed, the model moves to the configuration with the next smallest validation log loss, fitted at seeds 0 to 4, and the change is reported. A step that exceeds its memory limit (3 GiB; 6 GiB for the secondary `2^24` anchor run) is rerun with smaller prediction batches or alone, which changes no result; if it still does not fit, the model is reported as not fitted and its contrasts as not computed.
- Reported, no stop: a seed-0 final fit whose validation log loss differs from its search record by any amount.

## 12. Reads

- `records/reads.jsonl` holds one entry per read (R4, R6): UTC time, commit, manifest SHA-256. The entry is committed before the read starts.
- The read command checks that the commit of this file is an ancestor of HEAD, that the working tree is clean, that `records/reads.jsonl` has no entry for that read and, for R6, that the frozen files match the manifest; it stops otherwise. The anchor fits its models inside its read, as the paper's protocol trains on earlier test days.
- A read writes aggregate results to `results/` and no row-level value. No command opens the test file after R6.
- An interrupted read may be rerun with the same manifest; the rerun is recorded in `docs/AMENDMENTS.md` as an interrupted run. If frozen files are lost and refitting does not reproduce their SHA-256, the results come from a second read and are reported as such.

## 13. Software

Python 3.14.10, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1, pyarrow 26.0.1, torch 2.15.0 (CPU), onnx 1.23.2, onnxscript 0.7.2, onnxruntime 1.31.1; Go 1.27.4, `github.com/yalue/onnxruntime_go` v1.38.0 with `libonnxruntime.so.1.31.1` from the onnxruntime 1.31.1 wheel (DECISIONS D017). Each stage checks these versions and stops on another before it reads data. Versions are recorded with every result.

## 14. Limits

- The replay covers only auctions the logging bidder won. Lost auctions and their prices are not in the file, so the replay can show which won auctions to skip, never which lost auctions to win (the paper, page 7). Competing bidders do not react to the replayed bids or budgets.
- `cost` and `cpo` are transformed prices, so utilities are in transformed units.
- The file is a sample of 30 days of traffic. A budget on a sample of a campaign's auctions is a test construct, not a campaign's real budget.
- Training labels include conversions recorded after the test days begin, as in the notebook's training windows.
- 679 conversions have two rows with `lc = 1` (Section 3). Both rows count, as in the notebook's `last_click`, so these conversions count twice in `lc` and in `y`.
- One dataset of 700 campaigns; intervals cover the sampling of campaigns, and training variation enters only through the seed rule.
- Each network is tuned over 10 configurations; with more tuning, differences between networks may shrink (BARS-CTR).
- ESMM's towers are DeepFM's, not the ESMM paper's MLPs, and ESMM bids with its own `pCTR`, where the ESMM paper's CTCVR comparison gave every model one shared CTR network. PID controls the share of budget spent, not eCPC; the dual pacer updates hourly against a plan.
- Calibration rescales each day's predictions to the training mean of the label, the target the notebook uses (cells 22 and 27); the paper says only that predictions are "calibrated so as to predict the same value on average" and that a live system controls this by a feedback loop (page 11).
- The anchor reads the test days before the main read (Section 4), and the notebook's λ optimiser is reproduced with its gradient function as written.

## 15. Amendments and reporting

- A change after this registration is an amendment commit in `docs/AMENDMENTS.md` stating what changed, why, and whether it was made after R4. After R4, only amendments that let a registered step run as registered are allowed (Section 4).
- A change after R6 is post hoc and does not replace a registered label, except a change that only lets a registered step run as registered (memory, disk, an interrupted process), whose amendment says so.
- Every label is reported as it comes out, with its statistic, interval and MDD, and the commit and command that produced it.

## 16. What is post hoc

Anything not in Sections 7 and 8: other budgets, ratios, slices, pacers or models; analyses by campaign or segment; reasons for a difference; reweighted or filtered variants. Post hoc results are labelled as such and change no registered label.

## 17. Sources

- Diemert, Meynet, Galland, Lefortier (2017). Attribution Modeling Increases Efficiency of Bidding in Display Advertising. https://arxiv.org/abs/1707.06409 (version 2: Sections 2 to 4, Eq. 3 to 13, Tables 1 and 2).
- Criteo. `criteo/criteo-attribution-dataset` on Hugging Face at `904188a63cbad78bee43cd26ff5ee4ac77903986`: README.md, Experiments.ipynb. Criteo AI Lab dataset page (terms).
- Ma et al. (2018). Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate. https://arxiv.org/abs/1804.07931 (version 2: Eq. 1 and 3, Tables 1 and 2).
- Wang et al. (2022). ESCM²: Entire Space Counterfactual Multi-Task Model for Post-Click Conversion Rate Estimation. https://arxiv.org/abs/2204.05125 (version 2: Theorem 1, Section 5.3).
- Guo et al. (2017). DeepFM: A Factorization-Machine based Neural Network for CTR Prediction. https://arxiv.org/abs/1703.04247 (version 1: Eq. 1, Section 3.1).
- Zhu et al. (2020). Open Benchmarking for Click-Through Rate Prediction. https://arxiv.org/abs/2009.05794 (abstract).
- Zhang et al. (2016). Feedback Control of Real-Time Display Advertising. https://arxiv.org/abs/1603.01055 (version 1: Eq. 2 to 4).
- Balseiro and Gur (2019). Learning in Repeated Auctions with Budgets: Regret Minimization and Equilibrium. Management Science 65(9), 3952 to 3968, doi:10.1287/mnsc.2018.3174 (not read; its algorithm as stated by Gaitonde et al.).
- Gaitonde et al. Budget Pacing in Repeated Auctions: Regret and Efficiency without Convergence. https://arxiv.org/abs/2205.08674 (version 6: Algorithm 1, Remark 2.3).
- Hanley and McNeil (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. Radiology 143, 29 to 36 (pages 32 and 33).
