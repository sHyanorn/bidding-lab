# Specification

Terms such as `lc`, the steps R0 to R6 and the stop conditions S1 to S8 are defined in `docs/PREREGISTRATION.md`: Section 5 for definitions, Section 4 for the steps and Section 11 for the stop conditions.

## 1. Summary

Conversion models feeding bids and daily budgets, on days 0 to 28 of logged display auctions (the Criteo Attribution dataset, DATA.md). The repository first tests whether it reproduces Table 1 of the paper that released the data (PREREGISTRATION 7), then trains three models of the probability that an impression is clicked and then converts (CTCVR): a logistic regression, the product of two DeepFM models, and ESMM. It turns their predictions into bids, replays the bids on the impressions the logging bidder won, with and without daily campaign budgets, and compares no pacing, PID pacing and dual-gradient pacing. The pacer and the replay are a Go library and command that score the models through ONNX Runtime. Questions, criteria and reads are fixed in `docs/PREREGISTRATION.md` before any model is fitted; formulas are in `docs/METHODS.md`.

## 2. What it does

| Component | Built on | Accepted against |
|---|---|---|
| Download and per-day counts | Python standard library, pyarrow, numpy | the published SHA-256; the README's 16.5M rows |
| Conversion id counts | pyarrow, numpy | hand-worked rows; `records/conversion-counts.json` (PREREGISTRATION 3) |
| Whole-file checks S5 and the two Parquet files (R2) | pyarrow, numpy | rows per day equal to the per-day counts; tests on synthetic files |
| Labels, λ, attribution weights, utilities | numpy, scipy | known-answer tests; Eq. 9 integrated numerically |
| Anchor bidders LCB and AB | scikit-learn | Table 1 of the paper, labelled by the rules and tolerances of PREREGISTRATION 7 |
| LR, DeepFM, PROD, ESMM | scikit-learn, torch (CPU) | tests on synthetic data; the trial records |
| Calibration, AUC, bootstrap, Holm | numpy | known-answer tests |
| ONNX export | torch, onnx, ONNX Runtime | torch outputs within 1e-5 on validation rows |
| Pacers `none`, `pid`, `dual` and `replay` | Go standard library, onnxruntime_go | the Python reference replay on the same scores, identical on validation days; ONNX Runtime in Python, compared bit for bit |
| Results | committed aggregate JSON | tables written by a command from those files |

## 3. What it does not do

- Train, evaluate or replay on auctions the logging bidder lost: the file holds only the impressions it displayed, so the replay can skip a won auction but never win a lost one (PREREGISTRATION 14).
- Model competitors' reactions, or any second bidder.
- Use real prices: `cost` and `cpo` are transformed.
- Build features from user histories or any feature pipeline beyond the given columns.
- Reinforcement-learning bidders, MMoE, PLE or ESCM² models, a CTCVR DeepFM trained directly, or any model outside METHODS 5.
- Serve over a network: `replay` is a batch command and the pacer a library.
- Use a GPU.
- Store data, predictions, model files or any row-level value in the repository.

## 4. Completion criteria

### Data
1. The archive's SHA-256 equals the registered value (PREREGISTRATION 2, `scripts/data.sha256`); the per-day counts are committed in `records/counts.json` and the blanks of PREREGISTRATION 10 are filled from them by a command.
2. Before the registration is committed, the data are read only for the per-day counts and the conversion id counts (PREREGISTRATION 3 and 4).
3. The test days are in a file of their own, which only the whole-file checks that write it, the anchor read and the main read open (PREREGISTRATION 4).
4. The whole-file checks run before any fit: the rows read on each day equal the per-day counts, and S5a to S5c, the other counts of PREREGISTRATION 11 and the rows, sizes and SHA-256 of both Parquet files are in `records/checks.json`.

### Anchor
1. The utilities pass known-answer tests: empirical utility on hand-worked rows; the closed form of the expected utility against numerical integration of Eq. 9 to 1e-9 relative; the normalised attribution weights summing to 1 per attributed conversion whose bid factors are not all 0, and equal to 0 when they are (METHODS 8).
2. The anchor read gives a label of PREREGISTRATION 7, reported with its tolerances and every figure Section 7 lists.

### Models
1. Each model trains on synthetic data in CI; ESMM's loss equals Eq. 3 of the ESMM paper on a hand-worked batch.
2. Every search trial has a record; selection reads only the records.
3. The frozen set's manifest is committed before the main read.

### Pacing and serving
1. Each pacer passes known-answer tests on hand-worked campaign-days, including a budget that runs out and a campaign without plan-day spend.
2. On validation days, the Go replay and the Python reference replay, given the same scores, give identical wins and totals for every model, pacer, `r` and selected configuration.
3. Go's ONNX Runtime outputs are compared with Python's bit for bit on validation rows, and the largest difference is reported.
4. torch and ONNX Runtime agree within 1e-5 on every validation row.

### Study
1. The main read gives every output of PREREGISTRATION 8 with its statistic, interval and MDD, from one read entry, labelled as PREREGISTRATION 7 and 11 allow.
2. Every table in the README is written by a command from committed result files.

## 5. Testing

- Every formula of METHODS has a known-answer test; each tested property has a test that a deliberately broken version fails.
- CI on synthetic data only: Python lint, types and tests; Go lint, tests with the race detector; one end-to-end run from synthetic rows to result files, with the Go and Python replays compared. Until the Go module lands (TASKS M4), CI runs the Python steps only.
- No test reads the real data.
