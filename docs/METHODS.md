# Methods

Each section gives the definition the code implements and its source. `docs/PREREGISTRATION.md` fixes these definitions at its commit: a later change to anything here that a registered output uses is an amendment (PREREGISTRATION 15). "The paper" is Diemert et al. (2017), arXiv 1707.06409 version 2. Page numbers of arXiv papers are PDF pages (Gaitonde et al.'s PDF page 10 is printed 9); those of Hanley and McNeil are journal pages. "The notebook" is `Experiments.ipynb` in the dataset repository at revision `904188a63cbad78bee43cd26ff5ee4ac77903986`; cell numbers count from 0.

## 1. Conventions

- Day `d = floor(timestamp / 86400)`, as the notebook defines it (cell 5), with `timestamp` in seconds from the first impression; hour of day `h = floor((timestamp mod 86400) / 3600)`. Days count from the first impression, not from midnight.
- Campaign-day: the rows of one campaign on one day.
- Roles of days (Section 3): training 0 to 18, validation 19 to 21, test 22 to 28. Rows of day 29 or later are not used.
- Random processes take explicit seeds: NumPy `default_rng([20261203, purpose, ...])` with the purpose numbers below; torch `manual_seed(seed)` and a seeded `torch.Generator` for batch order.
- Threads: 4 for every torch fit and prediction; ONNX Runtime sessions run with one intra-op thread. Before the search, a test on synthetic data of the training shape checks that two fits at 4 threads give identical predictions, and records whether fits at 2 and 4 threads agree. The thread count never changes between fits.
- Predictions are float32; utilities, spends and sums are float64, accumulated in row order.

## 2. Labels

- `click`: the column.
- `lc`, last-click attributed conversion: `attribution x [click_pos = click_nb - 1]`, the notebook's `last_click` (cell 10).
- CTR task: label `click` on all impressions. CVR task: label `lc` on impressions with `click = 1`. CTCVR task: label `y = click x lc` on all impressions.
- Rows with `lc = 1` and `click = 0` are counted in R0 (PREREGISTRATION 10). If any exist, `y` keeps its definition and the anchor keeps the notebook's `lc`.
- Not used as labels: `conversion`, which also marks conversions not attributed to Criteo and impressions without a click (README); `attribution` alone, which credits every click before an attributed conversion (the notebook's `all_clicks`), except as the training label of the attribution bidder AB (Section 5.1).

## 3. Splits

- Anchor (Section 5.1): the notebook's full run (cell 34): for each test day `d` in 22 to 28, a model trained on days `d - 21` to `d - 1` predicts day `d`. The paper states "the last 7 days of log are considered for testing and for each test day we use the 21 previous days for learning" (page 11). With `d` as above, a full 30-day log has days 0 to 29, whose last 7 are 23 to 29; the notebook tests 22 to 28, and the anchor follows the notebook. Days 29 and later are not used.
- In-study models: one split. Training days 0 to 18; validation days 19 to 21 for early stopping, selection, calibration checks, pacing tuning and the dry run; test days 22 to 28, read once (PREREGISTRATION 4).
- A random split is not used: it would put rows from later days into training.

## 4. Features of the in-study models

- Eleven fields: `campaign`, `cat1` to `cat9`, and the bucket of `time_since_last_click` (`t`): bucket 0 if `t < 0` (no earlier click, as the notebook's mask `t >= 0` implies, cell 20), otherwise `1 + min(floor(log2(1 + t)), 22)`.
- Vocabulary per field, from training days 0 to 18: values with at least 10 rows, at most the 262,144 most frequent (ties to the smaller value), numbered from 1; every other value maps to 0 of its field.
- `uid` is not used.

## 5. Models

### 5.1 Anchor bidders (the paper's LCB and AB, as the notebook builds them)

- Features: for `campaign` and `cat1` to `cat8` (the notebook's `FEATURES`, cell 8), the string of the column name followed by the value, hashed into `2^18` columns (cell 34) by scikit-learn's signed 32-bit MurmurHash3 with alternating signs, then taken in absolute value, which is what the notebook's `FeatureHasher(non_negative=1)` did (scikit-learn 0.19 documentation). Secondary run: `2^24` columns, the default of the notebook's `evaluate_slices` (cell 32), under a memory limit of 6 GiB (PREREGISTRATION 7).
- Model: scikit-learn `LogisticRegression(solver="lbfgs")` with its defaults: L2 penalty, `C = 1.0`, `tol = 1e-4`, `max_iter = 100` (cell 32; the paper: "an L2-penalized logistic regression model is trained using the L-BFGS algorithm", page 11).
- LCB is trained on `lc`. AB is trained on `attribution` and its prediction is multiplied by the bid factor `bf = 1 - exp(-λ t)` for `t >= 0` and `bf = 1` otherwise (paper Eq. 5 and 6, page 6; cells 20 and 27).
- λ: the notebook fits one global value on days 1 to 20 (cell 19). Rows with `click_pos = click_nb - 1`; delay `x = conversion_timestamp - timestamp` on rows with `conversion = 1` and -1 otherwise (the notebook's `gap_click_sale`, cell 7); label `a = attribution`. The objective is `mean[a λ x - (1 - a) log(1 - exp(-λ x))]` (`attr_nllh`; paper Eq. 3, page 5), passed to L-BFGS-B from 1e-3 within [1e-15, 1e-4], at most 20 iterations, together with the notebook's gradient function `attr_nllh_grad`, `mean[a x / (1 - exp(-λ x))]` (cell 15). That function is not the derivative of the objective, which is `mean[a x - (1 - a) x exp(-λ x) / (1 - exp(-λ x))]`. The anchor uses the notebook's function unchanged, so that it reproduces the notebook; the λ found with the exact derivative is reported beside it. Rows whose `x` is not positive are left out of the fit, where the objective has no value (PREREGISTRATION S5b). The paper reports a global λ of about 6.25e-6 (page 9).
- Calibration before utilities: on each test day, `p <- p x m / mean(p)`, with `m` the mean of `lc` over that day's 21 training days (cell 27). The paper: "predictions are calibrated so as to predict the same value on average" (page 11).

### 5.2 In-study logistic regression (LR)

One-hot encoding of the eleven fields of Section 4 with an intercept; scikit-learn `LogisticRegression(solver="lbfgs", l1_ratio=0)`, `C` in {0.01, 0.1, 1, 10, 100}, `max_iter = 1000`; label `y` on all training impressions. It predicts `pCTCVR` directly.

### 5.3 DeepFM (Guo et al. 2017)

- An embedding table `V` (`k` dimensions per vocabulary entry) shared by the factorisation machine and the MLP; first-order weights `w`; a bias.
- `y_FM = b + sum_f w[x_f] + sum_{f < g} <V[x_f], V[x_g]>`; `y_DNN` = MLP over the concatenated `V[x_f]` (ReLU, dropout, one output); `p = sigmoid(y_FM + y_DNN)` (DeepFM Eq. 1, page 2).
- CTR-DeepFM: label `click` on all training impressions. CVR-DeepFM: label `lc` on clicked training impressions.
- PROD: `pCTCVR = pCTR x pCVR` on all impressions, with the two DeepFM models trained separately. This is the ESMM paper's BASE setup, a CVR model trained on clicked impressions times an independently trained CTR model (ESMM page 4), with DeepFM networks.

### 5.4 ESMM (Ma et al. 2018)

- One shared embedding table `V`; two towers, CTR and CVR, each with its own first-order weights, bias and MLP of the DeepFM form; the factorisation-machine term from `V` enters both towers.
- `pCTR = sigmoid(tower_ctr)`, `pCVR = sigmoid(tower_cvr)`, `pCTCVR = pCTR x pCVR`.
- Loss over all training impressions: `BCE(pCTR, click) + BCE(pCTCVR, y)`, with no loss on `pCVR` itself (ESMM Eq. 3, page 3).
- The ESMM paper's towers are MLPs of the BASE structure (page 3). Here they are DeepFM towers, so ESMM and PROD differ in objective and sharing only.
- ESMM-pub, reported only: ESMM's `pCVR` times CTR-DeepFM's `pCTR`. In the ESMM paper's CTCVR task "all models calculate pCTCVR by pCTR × pCVR", with pCVR from each model and pCTR from "a same independently trained CTR network" (page 4); ESMM-pub against PROD repeats that protocol, the two differing only in `pCVR`.

### 5.5 Training of the networks

Adam with β1 0.9, β2 0.999, ε 1e-8 (the ESMM paper's settings, page 3); batch 4,096; at most 10 epochs; early stopping on the validation loss of the model's own objective with patience 2, keeping the best epoch; `torch.use_deterministic_algorithms(True)`; 4 threads. Embedding L2: `λ_emb` times the sum of squares of the embedding rows looked up in the batch, divided by the batch size, added to the loss.

## 6. Tuning

- Grid of each network (CTR-DeepFM, CVR-DeepFM, ESMM): `k` {8, 16, 32}; MLP {[128, 64], [256, 128], [400, 400, 400]}; dropout {0, 0.2, 0.5}; learning rate {1e-3, 3e-3}; `λ_emb` {0, 1e-6, 1e-5}. The largest MLP and dropout 0.5 are DeepFM's settings (page 5). 162 configurations, enumerated as the Cartesian product in the order listed, the last parameter varying fastest; 10 run per network: `default_rng([20261203, 2, n]).choice(162, 10, replace=False)` with `n` 0 for CTR-DeepFM, 1 for CVR-DeepFM, 2 for ESMM.
- Search fits use seed 0. A trial with a non-finite validation prediction counts as infinite log loss (PREREGISTRATION S8). Selection, ties to the smaller index:
  - ESMM: the configuration with the smallest validation CTCVR log loss.
  - PROD: of the 100 pairs of a CTR and a CVR configuration, the pair whose product has the smallest validation CTCVR log loss.
  - LR: the `C` with the smallest validation CTCVR log loss.
- Final fits: the selected configurations with seeds 0 to 4. The seed-0 fit repeats its search trial, and a different validation log loss is reported.
- Every trial appends one line to `records/trials.jsonl`: model, configuration index, seed, validation log loss, epochs, wall time, package versions, CPU model, commit. No row-level value.

## 7. Calibration

- Reported on validation and test rows for `pCTCVR`: log loss; mean ratio `mean(p) / mean(y)`; expected calibration error over 20 equal-count bins of `p`, `sum_b (n_b / n) |mean_b(p) - mean_b(y)|`.
- Bids use mean-calibrated predictions: on each scored day, `p_cal = p x ȳ / mean(p)`, with `ȳ` the mean of `y` over training days 0 to 18 and `mean(p)` over that day's rows, which uses no label of the day. The target, a training mean of the label, is the notebook's (cells 22 and 27); the paper says only that predictions "are calibrated so as to predict the same value on average" (page 11). Raw predictions are reported beside them. AUC (H1) and the CVR bias (H2) use raw predictions: a per-day factor would change a pooled AUC and would remove the bias H2 measures.
- CVR bias (ESCM², Section 5.3, page 8): `mean of raw pCVR over all test rows / (sum of y / sum of click over test rows)`, for ESMM's `pCVR` and for CVR-DeepFM's, seed 0.

## 8. Utilities

From the paper, Section 3 (pages 7 to 9), and the notebook (cells 18, 24, 25):

- Impression `i`: value `v_i = cpo_i`, price `c_i = cost_i` (the highest competing bid of a second-price auction, page 7), prediction `p_i`, attribution `a_i`.
- Bid `b_i = p_i v_i` (Eq. 4, page 5); the auction is won if `b_i > c_i`.
- β = ∞, empirical utility: `u_i = (a_i v_i - c_i) 1[p_i v_i > c_i]` (Eq. 7 and 8, page 7).
- Finite β, expected utility: the price is drawn from a Gamma distribution with shape `k_i = β c_i + 1` and rate β (Eq. 10, page 8), so `EU_i = a_i v_i P(k_i, β p_i v_i) - (k_i / β) P(k_i + 1, β p_i v_i)`, with `P` the regularised lower incomplete gamma function. This is Eq. 9 integrated in closed form; the notebook's `expected_utility` computes the same expression.
- β in {1000, ∞}, the paper's values (page 11). `U` is the sum over the rows evaluated. The relative difference of bidder A over B is `U(A) / U(B) - 1`.
- `U_LC`: `a_i = lc_i`. `U_A`: `a_i` is the normalised attribution weight: for each `conversion_id` among rows with `attribution = 1`, the `bf` of its rows divided by their sum (0 if the sum is 0); 0 for every other row (cell 18 with `normalize=True`; paper Eq. 13 and its normalised version, pages 8 and 9). The paper calls this normalised version `U_A` (page 9). `U_A*`: the same weights without the division by the sum (cell 18 with `normalize=False`), reported for the anchor only.
- In-study bids: `p` is the calibrated `pCTCVR`, `a_i = y_i`.

## 9. Budget replay

- Scope: test campaign-days (validation campaign-days when tuning) with at least 200 rows and positive logged spend `S_cd = sum of cost`.
- Budget `B_cd = r S_cd`, `r` in {0.25, 0.5}.
- Rows in timestamp order, ties in file order. For each row the pacer (Section 10) gives a bid, capped at the remaining budget `R`: `b <- min(b, R)`. The auction is won if `b > c`; then `R <- R - c`, utility `+= a v - c`, value `+= a v`, spend `+= c`, with `a = y`. Only β = ∞ applies, because a budget needs realised prices.
- Per campaign-day: utility, value, spend, wins, spend ratio `spend / B`, and exhaustion time `τ`: the time of day, as a fraction of 86,400 s, of the win after which spend first reaches `0.99 B`; 1 if it never does.
- Budget-binding: a campaign-day on which the same model's bids without pacing and without a budget would spend at least `B`.
- Totals: sums over the campaign-days in scope.

## 10. Pacing

- Slices: the 24 hours of the day. Plan share `w_{c,h} = 0.5 s_{c,h} + 0.5 / 24`, with `s_{c,h}` campaign `c`'s logged spend in hour `h` over the plan days divided by its logged spend over the plan days; `s_{c,h} = 1 / 24` for a campaign without spend on the plan days. Plan days: 0 to 18 for validation replays, 0 to 21 for test replays. `W_{c,h} = sum_{j <= h} w_{c,j}`.
- `none`: `b = v p`.
- `pid`, after Zhang et al. (2016), Eq. 2 to 4 (page 3): `b = v p exp(φ)`, `φ = 0` in hour 0. At the end of hour `h`: `e_h = W_{c,h} - spend_so_far / B`; `φ <- clip(K_P e_h + K_I sum_{j <= h} e_j + K_D (e_h - e_{h-1}), -ln 100, 0)`, with `e_{-1} = 0`. The paper controls eCPC and win rate; here the controlled variable is the share of the budget spent against the plan. The time step is one hour, so the Δt factors of Eq. 4 are 1. The upper clip at 0 keeps bids at or below `v p`: never bidding above value is "provably optimal" for utility-maximising agents in second-price auctions (Gaitonde et al., Remark 2.3, page 11).
- `dual`, the gradient-based pacing of Balseiro and Gur (2019) as stated in Gaitonde et al., Algorithm 1 (page 10): `b = v p / (1 + μ)`, `μ = 0` in hour 0. At the end of hour `h`: `μ <- clip(μ - ε (w_{c,h} - z_h / B), 0, 99)`, with `z_h` the spend in hour `h`. Changes from Algorithm 1: one update per hour, not per auction; the target of hour `h` is `w_{c,h} B` from the plan, not `B / T`, which would need the number of auctions of the day in advance; the deviation is divided by `B`, so one ε serves campaigns of every size. The bound 99 gives the same lowest multiplier, 0.01, as `pid`.
- Tuning on validation days, per model and `r`, 24 configurations each: `pid` over `K_P` {0.5, 1, 2, 4} x `K_I` {0, 0.25, 1} x `K_D` {0, 0.5}; `dual` over `ε = 10^(-1 + 3j / 23)`, `j = 0, ..., 23` (0.1 to 100). The configuration with the largest validation utility is selected, ties to the earlier one.
- Secondary: 96 slices of 15 minutes, with the configurations selected at 24.

## 11. Serving path

- Each frozen network is exported with `torch.onnx.export` (torch 2.15.0's default exporter) with input int64 `[n, 11]` and output float32 `[n]` probabilities. PROD is two models; the product is taken after scoring.
- Python scores with ONNX Runtime 1.31.1 on CPU. Go scores with `github.com/yalue/onnxruntime_go` v1.38.0 and `libonnxruntime.so.1.31.1` unpacked from the same ONNX Runtime wheel, so both languages run one library.
- Checks on all validation rows: `|p_torch - p_onnx_python| <= 1e-5` per row; whether Go's output equals Python ONNX Runtime's bit for bit, and if not, the largest difference, is reported.
- The Go command `replay` scores the rows and computes the registered budget results. A Python reference replay, given the same scores, must give the same wins and the same totals on validation days for every model, pacer, `r` and selected configuration.
- int8 (secondary): `onnxruntime.quantization.quantize_dynamic` with int8 weights. The int8 exports are made in R5 and belong to the frozen set; their change in test AUC and log loss is computed in the main read (R6) and reported without a rule. Go's scoring time per 1,000 rows, float32 and int8, at batch sizes 1 and 256 on one thread, median of 5 runs, is measured on validation-day rows while no other job runs on the machine.

## 12. Statistics

- Resampling unit: the campaign. Replicate `q = 0, ..., 1999` draws campaigns with replacement, `default_rng([20261203, 7, q])`, and every statistic is recomputed with each campaign's draw count as the weight of its rows. Models and predictions stay fixed. All contrasts within a replicate use the same draw, so they are paired.
- Intervals: 95% percentile. Two-sided p-value: twice the smaller of the shares of replicate differences at or below 0 and at or above 0, capped at 1.
- Holm's step-down procedure at family-wise level 0.05 within each family that PREREGISTRATION 9 lists.
- Minimum detectable difference: `MDD = 2.80 SE`, `SE` the standard deviation of the replicate values (ddof 1), for a two-sided 5% test with 80% power.
- Margin for utilities: 0.03 relative. A relative contrast is "within 3%" if its 90% percentile interval lies inside (-0.03, 0.03), two one-sided 5% tests, unadjusted for multiplicity; this is reported for every relative utility contrast, whatever its label. Relative contrasts are formed only when the reference's utility is positive; otherwise the absolute difference takes the "higher", "lower" and "undecided" labels and no "within 3%" label. Interval, p-value and MDD are on the contrast's own scale (absolute for AUC, relative for utilities).
- Seed rule: point values come from seed 0. For a contrast involving a network, the five values from seeds 0 to 4 (seed `s` paired with seed `s`; LR has no seed) must all have the sign of the seed-0 value for a "higher" or "lower" label.
- AUC: the Mann-Whitney statistic, ties counted 0.5, with replicate weights.
- Anchor intervals: rows resampled with replacement, 2,000 replicates, `default_rng([20261203, 8, q])`, paired across LCB and AB. The paper resampled displays 100 times (page 11; notebook cells 13 and 29). Half-width `h_b` of bidder `b` under a utility: half the width of the 95% percentile interval of its replicate sums, the notebook's definition of the ± in Table 2 (cell 29) with 2,000 replicates. Anchor tolerance for `r_LC`: `sqrt(h_LCB^2 + h_AB^2) / |U_LC(LCB)|` (PREREGISTRATION 7).
- Design-stage AUC power (PREREGISTRATION 10): Hanley and McNeil (1982), Formula 1 on page 32, `SE(A)^2 = [A(1 - A) + (n_A - 1)(Q1 - A^2) + (n_N - 1)(Q2 - A^2)] / (n_A n_N)`, with `Q1 = A / (2 - A)` and `Q2 = 2A^2 / (1 + A)` (page 33), `n_A` positives and `n_N` negatives.
