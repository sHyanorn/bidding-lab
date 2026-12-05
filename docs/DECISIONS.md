# Technical Decision Log

Format: ID, date, decision, rationale, alternatives. Append new decisions at the end. "The paper" is Diemert et al. (2017); "the notebook" is the dataset repository's `Experiments.ipynb` (DATA.md). Page numbers follow METHODS.md.

## D001 Toolchains, module path and licence
- Date: 2026-12-03
- Decision: Python 3.14.10 with uv 0.13.12 and a lock file; Go 1.27.4, module `github.com/sHyanorn/<repository>`; golangci-lint v2.15.0; ruff, mypy in strict mode and pytest; MIT licence for the code
- Rationale: the latest stable releases on 2026-12-03, except Python and ONNX Runtime (D017). Python 3.15.2 is the latest, but ONNX Runtime publishes wheels only up to Python 3.14 (versions 1.31.1 and 1.32.0 on PyPI)
- Alternatives: Python 3.15 (no ONNX Runtime wheel); an older Python (no reason)

## D002 Data from Criteo's Hugging Face repository at a pinned revision
- Date: 2026-12-03
- Decision: download `criteo_attribution_dataset.tsv.gz` from `criteo/criteo-attribution-dataset` at revision `904188a63cbad78bee43cd26ff5ee4ac77903986`, check its SHA-256 against the published value and keep it outside the repository (DATA.md)
- Rationale: the link on the Criteo AI Lab page returned 404 on 2026-12-03. The Hugging Face repository belongs to Criteo's organisation, is not gated and states the same licence, CC BY-NC-SA 4.0; its file index gives size and SHA-256
- Alternatives: none found

## D003 Only per-day counts before the registration
- Date: 2026-12-03
- Decision: before PREREGISTRATION.md is committed, one script reads six columns and writes per-day rows, clicks, conversion rows, last-click attributed conversions (`lc`) and CTCVR positives (`click x lc`); nothing else is read
- Rationale: the counts fix the test size, hence the design power (PREREGISTRATION 10), and show whether the last days' labels are cut off (S4). Counting `click x lc` beside `lc` gives the CTCVR positives directly and shows whether `lc = 1` occurs without a click, from columns already read. Any other statistic could shape the rules it should be judged by
- Alternatives: registering without counts (power unknown, and S3 and S4 could only be checked after the rules are fixed); reading a sample of rows (more than the rules need)

## D004 The anchor follows the notebook's full run
- Date: 2026-12-03
- Decision: the reproduction of Table 1 uses the notebook's full-run settings (cell 34): test days 22 to 28, 21 training days each, `2^18` hash columns over `campaign` and `cat1` to `cat8`, scikit-learn's L-BFGS logistic regression at its defaults, mean calibration to the training mean of `lc`, λ fitted once on days 1 to 20 with the notebook's objective and its gradient function `attr_nllh_grad` unchanged. The `2^24` default of `evaluate_slices` is a secondary run under its own memory limit of 6 GiB, started after the `2^18` run's peak memory is measured
- Rationale: the paper gives the protocol in one paragraph (page 11): it says that "all the variables" are hashed, without naming them, and gives no hash size or regularisation strength; the notebook is the code released "to reproduce results reported in the paper" (cell 1), and its full-run cell is the only complete setting; it hashes nine fields (cell 8). Its cells hold no outputs, so the paper's tables are the only figures to compare with. The notebook's gradient function is not the derivative of its objective; it is kept so that the anchor computes what the notebook computed, and the λ found with the exact derivative is reported beside it. For the `2^24` run, L-BFGS-B's workspace with 10 correction pairs is estimated at about 3.4 GB at `2^24` coefficients (about 50 MB at `2^18`), above the 3 GiB limit of the other steps
- Alternatives: the paper's text alone (leaves the hash size and features open); the exact derivative for the registered λ (no longer the notebook's computation); a tuned regularisation (the paper reports none)

## D005 Anchor tolerances
- Date: 2026-12-03
- Decision: Table 1 is reproduced when `r_A` lies within 0.030 of +0.1232 and `r_LC` within `t_LC` of -0.1415, with the paper's signs and 95% intervals excluding 0; `t_LC` is computed from this study's own row bootstrap by a rule fixed in PREREGISTRATION 7
- Rationale: Table 2 gives LCB and AB under `U_A` at β = 1000 as 1679 ± 31 and 1886 ± 39; the notebook computes each ± as half the width of a 95% percentile interval over resampled displays (cell 29), so an unpaired difference has a 95% half-width of `sqrt(31^2 + 39^2) / 1679 = 0.0297` of LCB's value. The paper gives no interval for `U_LC`, and `U_LC` credits only last clicks, a different set of rows from `U_A`'s weights, so its relative error need not equal `U_A`'s; `t_LC` uses the same construction on this study's replicates. A reimplementation on the same file differs from the original by details (library versions, hashing signs, solver stopping), not by sampling, so a gap larger than the sampling error points to a different computation
- Alternatives: 0.030 for both (borrows `U_A`'s error for a different utility); agreement to the printed digits (two implementations of the solver will not agree that closely); signs only (would accept a reimplementation that gets the size wrong)

## D006 Labels: click, last-click attributed conversion, and their product
- Date: 2026-12-03
- Decision: CTR label `click`; CVR label `lc = attribution x [click_pos = click_nb - 1]` on clicked impressions; CTCVR label `y = click x lc` (METHODS 2)
- Rationale: `lc` is the notebook's `last_click`, the label of the paper's baseline bidder and of `U_LC`; the bid `cpo x p` pays for conversions credited to the last click. `click x lc` is the event ESMM's CTCVR task names, an impression with both a click and a conversion (ESMM, page 3)
- Alternatives: `conversion` (also marks conversions not attributed and impressions never clicked); `attribution` (credits every click before an attributed conversion, the attribution bidder's label)

## D007 One split by day for the in-study models
- Date: 2026-12-03
- Decision: training days 0 to 18, validation 19 to 21, test 22 to 28, the anchor's test days
- Rationale: the anchor's rolling protocol trains 7 models per bidder; for the networks that would multiply the search by 7. One split keeps every model on the same rows, and the test days stay those of the anchor
- Alternatives: the rolling protocol for every model (7 times the training); a random split (puts later days into training)

## D008 Features: the eleven given fields, no user history
- Date: 2026-12-03
- Decision: `campaign`, `cat1` to `cat9` and a log-scale bucket of `time_since_last_click`, each with a vocabulary from training days (METHODS 4); `uid` not used
- Rationale: the models compare training objectives on the same inputs. History features per user need a feature pipeline that is out of scope (SPEC). An embedding per user does not reach users first seen on test days. The paper shows that the bid of a last-click bidder depends strongly on the time since the last click (Figure 5, page 12), so the models are given that time
- Alternatives: the anchor's hashed fields for every model (no cat9, no time since click); per-user statistics over past windows (out of scope)

## D009 Models: LR, PROD and ESMM with DeepFM towers
- Date: 2026-12-03
- Decision: a logistic regression on CTCVR; PROD, the product of a CTR DeepFM and a CVR DeepFM trained on clicks; ESMM whose two towers are DeepFM networks sharing one embedding table and which bids with its own `pCTR x pCVR` (METHODS 5). Reported beside them: ESMM-pub, ESMM's `pCVR` times the CTR DeepFM's `pCTR`
- Rationale: PROD is the ESMM paper's BASE setup with DeepFM networks: a CVR model trained on clicked impressions times an independently trained CTR model (ESMM, page 4). In that paper's CTCVR comparison every model's `pCVR` was multiplied by one shared CTR network (page 4), so its published gain is a gain of ESMM's CVR side; ESMM-pub against PROD repeats that protocol, while ESMM against PROD measures ESMM as it would bid. Giving ESMM the same towers leaves the objective and the sharing as the only differences. LR shows what the networks add to a linear model of the same fields
- Alternatives: ESMM with the paper's MLP towers (mixes architecture with objective); one DeepFM trained directly on CTCVR (another 10 configurations and 5 seeds, about a quarter more machine time; it separates factorisation from architecture but is not part of the chosen scope); MMoE, PLE, ESCM² (out of scope)

## D010 Tuning: 10 configurations per network, selected by validation CTCVR log loss
- Date: 2026-12-03
- Decision: a grid of 162 configurations per network, 10 drawn with a fixed seed; ESMM and LR selected by validation CTCVR log loss; PROD by the best of the 100 pairs of its two networks' configurations (METHODS 6)
- Rationale: bids use `pCTCVR`, so every model is selected by the quality of the quantity it bids with. Selecting PROD's pair on the product gives it the same criterion as ESMM. Ten configurations is a budget fixed before any fit, the same for each network, sized for a CPU without a GPU
- Alternatives: selecting PROD's networks on their own tasks (a different criterion from ESMM's); selection by validation AUC (bids need probabilities, not only order)

## D011 Mean calibration for bids, to the training mean of the label
- Date: 2026-12-03
- Decision: each scored day's predictions are rescaled to the training mean of the label before bidding; raw predictions are reported beside them and used for AUC and the CVR bias (METHODS 7)
- Rationale: the paper calibrates predictions "so as to predict the same value on average" to compare bidders on one footing, standing for the feedback loop of a live system (page 11); the training mean as target is the notebook's (cells 22 and 27). Without it, a model that predicts higher on average wins more auctions for that reason alone
- Alternatives: isotonic or Platt calibration on validation days (a second model per model, and the notebook does without it)

## D012 Expected utility at β = 1000 and ∞; budgets at β = ∞ only
- Date: 2026-12-03
- Decision: unbudgeted bids are scored by `U_LC` at β = 1000 (registered) and ∞ (reported); budget replays by realised utility only (METHODS 8 and 9)
- Rationale: β = 1000 is the value of Table 1. A budget is spent at realised prices, and the expected utility integrates over prices that were not paid, so the replay cannot track a remaining budget under it
- Alternatives: β = 10, which the notebook also computes (the paper reports 1000 and ∞ only)

## D013 Budgets at a quarter and half of the logged spend
- Date: 2026-12-03
- Decision: `B = r x` the campaign-day's logged spend, `r` in {0.25, 0.5}, on campaign-days with at least 200 rows; bids capped at the remaining budget (METHODS 9)
- Rationale: in the paper's replay the bidders win 89% to 94% of the logged auctions (Table 2), so without a budget a bidder spends close to the logged amount; at a quarter and a half the budget binds on most campaign-days, which is where pacing matters. The share that binds is reported. Small campaign-days are left out because a budget over a few auctions is decided by single prices
- Alternatives: one ratio (no view of how the effect changes with the budget); budgets from a forecast of value (adds a model the question does not need)

## D014 Pacers: none, PID and dual gradient, updated hourly against a plan
- Date: 2026-12-03
- Decision: three pacers sharing one hourly plan from the campaign's spend profile on earlier days (METHODS 10): `none`; `pid`, Zhang et al.'s exponential actuator driven by the gap between planned and spent share of the budget, never raising a bid above `v p`; `dual`, the gradient update of Balseiro and Gur as Gaitonde et al. state it, per hour and scaled by the budget
- Rationale: one controller from feedback control (Zhang et al. 2016) and one from Lagrangian duality with a regret guarantee (Balseiro and Gur 2019, as analysed by Gaitonde et al., page 20). A shared plan and update interval make them differ only in the control rule. Per-auction updates with a target of `B / T` would need the number of the day's auctions in advance, which the replay knows and a live bidder does not
- Alternatives: reinforcement learning (the replay has no competitor that reacts, so a learned policy would fit the replay); probabilistic throttling (changes which auctions are entered, not the bid, and is a third family the questions do not need); a uniform plan (works against the daily traffic cycle)

## D015 Equal tuning budgets for the pacers
- Date: 2026-12-03
- Decision: 24 configurations each for `pid` and `dual`, selected on validation days by utility, per model and `r` (METHODS 10)
- Rationale: an unequal search would favour the pacer searched more
- Alternatives: the published defaults (none fit a replay in transformed price units)

## D016 Statistics: campaigns as the resampling unit, Holm within families
- Date: 2026-12-03
- Decision: 2,000 bootstrap replicates of campaigns, paired across every model and pacer; percentile intervals; Holm within the families of PREREGISTRATION 9; MDD as 2.80 standard errors; a relative margin of 3% for every utility, reported beside every utility label; the seed rule over seeds 0 to 4 (METHODS 12)
- Rationale: rows of one campaign share a price level and a value per conversion, and a budget couples the rows of a campaign-day, so rows are not independent. The file has 700 campaigns (README), enough units for a bootstrap; the 7 test days are too few. The paper calls a 2.3% gap in `U_A` "quite on par" (Table 2, pages 11 and 12), its only statement of a negligible gap; a relative margin carries to `U_LC` and to budgeted utility because it has no unit. A significant label can still be smaller than the margin, so both are reported
- Alternatives: rows as the unit (the paper's choice for the anchor, too narrow for budgets); days as the unit (7 units); the margin before the significance labels (would hide a direction that the test resolves)

## D017 The pacer and the replay in Go, scored by ONNX Runtime
- Date: 2026-12-03
- Decision: the networks are exported to ONNX; the Go command `replay` scores them through `onnxruntime_go` v1.38.0 with `libonnxruntime.so.1.31.1` unpacked from the PyPI wheel `onnxruntime-1.31.1-cp314-cp314-manylinux_2_28_x86_64.whl` (23,762,999 bytes, SHA-256 `c20d7f15d84427db070b163f78c2c7146cc93edd6113fa7327671259a24184fe`), and runs the pacers. A Python reference replay given the same scores must agree on validation days (METHODS 11)
- Rationale: the bidding loop is the part a serving system runs, so it is written as one. ONNX Runtime 1.31.1, not the newest 1.32.0, because `onnxruntime_go` v1.38.0 is built on the C API headers of 1.31.0 (its README). The wheel is the file the Python environment installs, so Python and Go load one library and their outputs can be compared bit for bit; its SHA-256 is published by PyPI and checked at download
- Alternatives: the replay in Python only (no serving form); a Go port of the networks (a second implementation to check, for no gain)

## D018 int8 dynamic quantization measured, not gated
- Date: 2026-12-03
- Decision: int8 dynamically quantised exports are made before the freeze and belong to the frozen set; their change in test AUC and log loss is computed in the main read and reported without a label; Go's scoring time, float32 and int8, is measured on validation-day rows (METHODS 11)
- Rationale: quantisation is a deployment choice whose cost here is two numbers; it answers no registered question. Computing the test numbers in the main read keeps every test-day read inside the registration's schedule
- Alternatives: leaving it out; measuring the AUC change on validation days only (the test change is what a deployment would see)

## D019 Determinism at four threads
- Date: 2026-12-03
- Decision: every torch fit and prediction runs on 4 threads with deterministic algorithms and seeded batch order; ONNX Runtime with one intra-op thread
- Rationale: with deterministic algorithms and a fixed thread count, repeated fits are meant to be identical; a test on synthetic data of the training shape checks this before the search and records whether 2 and 4 threads agree. The count is fixed so that every fit runs the same way
- Alternatives: 2 threads (slower; no other difference expected, which the same test records)

## D020 The anchor reads the test days before the main study
- Date: 2026-12-03
- Decision: the reproduction of Table 1 runs right after the registration, on the paper's test days, and computes only its own outputs; the network search starts only after its label (PREREGISTRATION 4 and 7). The consequence of each label is fixed: "reproduced" and "direction reproduced" keep every label; "not reproduced" keeps H1 and H2 and reports H3 to H5 without labels
- Rationale: a failed reproduction means the utilities or labels may differ from the paper's, and H3 to H5 depend on them, while H1 and H2 use no utility. Finding that after 20 or more machine hours of network search wastes them. The main study's rules are fixed before the anchor read, and after it only amendments that let a registered step run as registered are allowed
- Alternatives: the anchor in the main read (a failure found last); the anchor on earlier days (not the paper's protocol, so not a reproduction); continuing or stopping by a choice made after the result (open to the result)

## D021 Test days in a file of their own
- Date: 2026-12-03
- Decision: the whole-file checks (R2) write days 0 to 21 to one Parquet file and days 22 to 28 to another; the second is opened only by R2, the anchor read and the main read (PREREGISTRATION 4)
- Rationale: a separate file makes the rule on test-day reads one that code can follow by path, and every other step works without ever opening test rows
- Alternatives: one file with a filter in code (a filter can be forgotten)

## D022 Stop conditions with fixed consequences
- Date: 2026-12-03
- Decision: each stop condition of PREREGISTRATION 11 states what follows from it: the study ends, a set of labels is dropped, rows are left out and counted, or a check is rerun after a fix that changes no registered setting
- Rationale: a stop resolved by a choice made after seeing the data leaves that choice open to the data; fixing the consequence in advance removes it
- Alternatives: stopping until a later amendment decides (open to the result)

## D023 What S5a counts as missing; the share S5c compares with 6%
- Date: 2026-12-05
- Decision: a value is missing when its field is empty or one of pyarrow's default null strings (the list is recorded in `records/checks.json`), or when a float column (`cost`, `cpo`, `time_since_last_click`) parses to NaN; a row with a missing value in any of the 21 used columns is removed (S5a) and counted once per such column. S5c's share is the rows with `cpo <= 0` over all rows kept after S5a, on every day of the file (0 to 30); the shares on days 0 to 28 and 22 to 28 are reported beside it
- Rationale: PREREGISTRATION 11 applies S5 "at R2, on all rows", and R2 reads all rows (PREREGISTRATION 4); S5a removes rows "from every step", so S5c counts the rows that remain. pyarrow's null strings are what the reader already treats as missing in a numeric column; with a shorter list a field such as `NA` would stop the read as a conversion error. A NaN price or value gives no utility, so it is missing like an empty field
- Alternatives: empty fields only (`NA` or `NaN` stops the read); the share over days 0 to 28 (the days the study uses, but S5 is on all rows); the share over rows before S5a (counts rows that no step uses)

## D024 The anchor read checks, commits its entry, then reads the test file
- Date: 2026-12-05
- Decision: the command `read-anchor` checks the versions (PREREGISTRATION 13), that the registration commit `3f2c580` is an ancestor of HEAD, that the working tree is clean, that `records/reads.jsonl` has no entry for R4, and that both Parquet files have the size and SHA-256 recorded in `records/checks.json`; hashing reads the test file's bytes. It then appends the entry `{read, utc, commit, manifest_sha256, dev_sha256, test_sha256}`, with `manifest_sha256` null, commits it, and only then reads rows of the test file. It commits `results/anchor.json` after the `2^18` run and starts the `2^24` run, in a process of its own, only after that commit; a `2^24` process that ends without a record is recorded as failed. A run whose peak resident memory (VmHWM) passes its limit counts as over it (PREREGISTRATION S8), whether or not the guard stopped it, and gives no result and no label. A rerun takes `--interrupted` (no results, or none yet for `2^24`) or, after the `2^18` run went over its limit, `--over-limit` (the committed results of the last entry, with that status); either needs a line in `docs/AMENDMENTS.md` naming the earlier entry's UTC time, and the new entry names the read it reruns
- Rationale: PREREGISTRATION 12 asks that the entry be "committed before the read starts" and that the command find no entry for the read; checking first and committing second meets both. The manifest belongs to the main read's frozen set (PREREGISTRATION 6), so R4 has none; the two Parquet hashes record which files the read opened. Committing the `2^18` results first keeps them if the larger run fails. Section 12 records an interrupted rerun in AMENDMENTS.md; requiring the line before a rerun ties it to the entry it reruns
- Alternatives: an entry committed by hand before the command (the check for no entry would then always fail); the archive's SHA-256 instead of the Parquet files' (the read opens the Parquet files)

## D025 The U_A normaliser sums over days 0 to 28
- Date: 2026-12-05
- Decision: under `U_A` a row's weight is its bid factor divided by the sum of the bid factors of its conversion's rows with `attribution = 1` on days 0 to 28, the rows of the two Parquet files; in the development run, which reads only the first file, on days 0 to 21. The anchor reports how many attributed conversions of the test days also have such rows on days 0 to 21; the notebook's use of days 29 and 30 is listed among the causes of any gap
- Rationale: METHODS 8 defines the weight by "the bf of its rows" without naming the days. The notebook sums over the whole file, days 0 to 30 (cells 18 and 20), but PREREGISTRATION 4 copies no row after day 28, so days 0 to 28 are the rows the registration allows
- Alternatives: the test days only (leaves out rows the notebook used and the registration allows); the whole file (reads days 29 and 30, which PREREGISTRATION 4 excludes)

## D026 λ found with the exact derivative: two readings, both reported
- Date: 2026-12-05
- Decision: the registered λ, which every bid factor uses, is the notebook's call with its gradient function `attr_nllh_grad` (METHODS 5.1). Beside it the anchor reports two descriptive values: the same call with the exact derivative in place of `attr_nllh_grad`, and the root of the exact derivative by `brentq`, the maximum-likelihood λ. Each is recorded at full precision with the optimiser's fields (for the root, brentq's iterations, function calls and convergence)
- Rationale: METHODS 5.1 reports "the λ found with the exact derivative" without fixing how it is found. The call starts at the upper bound 1e-4 and moves down; once λ is below 1e-5 with the derivative still positive, the projected gradient of the bounded problem is at most λ, under L-BFGS-B's default tolerance of 1e-5, so the call stops early; on synthetic data drawn from the notebook's model it stopped 10% to 460% above the maximum-likelihood λ. The two readings can differ, so both are reported, fixed before λ is fitted on the data
- Alternatives: the same call only (not the minimiser when λ is below 1e-5); the root only (not the notebook's call)

## D027 Two variants of the anchor, declared before the read
- Date: 2026-12-05
- Decision: two variants are declared in code (`anchor.VARIANTS`) before the read entry, computed in R4 at `2^18` on the same files and rows as the registered anchor, and reported beside it without a label: `solver_0_19`, both bidders fitted by scikit-learn 0.19's lbfgs rule (the summed log loss plus `||w||^2 / (2C)`, `scipy.optimize.fmin_l_bfgs_b` with pgtol 1e-4, factr 1e7, maxls 20, at most 100 iterations) with the registered λ; and `lambda_mle`, every bid factor (AB's bids and the `U_A` and `U_A*` weights) at the maximum-likelihood λ of D026, with the registered fits
- Rationale: PREREGISTRATION 7 lists solver iterations and λ among the causes looked for when the label is not "reproduced", and only R4 and R6 see test days. scikit-learn 1.9.1 minimises the mean loss with gtol 1e-4; at about 1.1e7 training rows that is about 1e7 times looser, in units of the summed loss, than 0.19's pgtol of 1e-4, so the registered fits may stop earlier than the notebook's did. The variants read nothing the registered run does not read
- Alternatives: no variants (these causes could then be examined only in R6, or not at all); variants added after the label (post hoc, PREREGISTRATION 16)

## D028 Percentiles and draws of the anchor's bootstrap
- Date: 2026-12-05
- Decision: the anchor's 95% intervals and half-widths `h_b` take the notebook's index rule (cell 13): of B sorted replicate values, those at positions `int(0.025 B)` and `int(0.975 B)` counted from 0, which are 50 and 1950 for B = 2,000. Row replicate `q` draws `default_rng([20261203, 8, q]).integers(0, n, n)`, used as a draw count per row and shared by every sum of both bidders. The intervals with campaigns as the unit draw `default_rng([20261203, 7, q]).integers(0, K, K)` over the K campaigns of the test rows in sorted order, each row weighted by its campaign's draw count
- Rationale: METHODS 12 defines `h_b` by "the notebook's definition" of the ± in Table 2 (cell 29), whose bootstrap takes the sorted values at these positions without interpolation; one rule for the intervals and `h_b` keeps `t_LC` on the footing of `t_A`. METHODS 12 fixes the seeds but not the draws: `integers(0, n, n)` is the notebook's `np.random.randint(0, n, n)` with a seeded generator, and drawing K campaigns with replacement is the usual way to resample clusters
- Alternatives: numpy's interpolated percentiles (not the notebook's rule); `choice` for the draws (the same distribution, another stream)

## D029 Precision and order of the anchor's sums
- Date: 2026-12-05
- Decision: the bidders' predictions stay float64, as scikit-learn returns them and the notebook uses them. Every sum of the anchor's results is added in row order by `utility.row_order_sum`: utilities per test day and over the test days, the mean prediction in calibration, and each replicate sum. The sums of bid factors per conversion in the `U_A` normaliser are added in row order by `np.bincount`
- Rationale: METHODS 1 makes predictions float32 without naming the models; METHODS 5.1 builds the anchor bidders as the notebook does, whose scikit-learn predictions are float64, and is the more specific rule for the anchor. Row order makes each sum independent of how numpy splits an array for pairwise summation (METHODS 1)
- Alternatives: float32 predictions (METHODS 1's general rule, not the notebook's computation); numpy's pairwise sums (their last bits depend on the array's length and layout)
