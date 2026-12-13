# Task List

Check off each item when it is done. All tests pass at the end of every milestone. Steps that read data follow PREREGISTRATION 4 (steps R0 to R6).

## M0 Set-up
- [x] SPEC, METHODS, PREREGISTRATION (with blanks), DATA, DECISIONS D001 to D022, TASKS
- [x] pyproject.toml and uv.lock (D001); ruff, mypy, pytest; CI on synthetic data
- [x] `scripts/data.sha256`; the download command; the counts command, which reads the six columns of DATA.md and writes the five per-day counts and nothing else

## M1 Data and registration
- [x] Download; SHA-256 checked (R0)
- [x] Per-day counts into `records/counts.json`; the blanks of PREREGISTRATION 10 filled by a command; S1 to S4 applied
- [x] Conversion id counts into `records/conversion-counts.json` (PREREGISTRATION 3)
- [x] PREREGISTRATION.md and METHODS.md committed (R1)
- [x] Whole-file checks S5; days 0 to 21 and test days 22 to 28 written to two Parquet files outside the repository (R2)

## M2 Anchor
- [x] Labels `lc` and `attribution`; λ fit with the notebook's objective and gradient function, and with the exact derivative; bid factor; normalised and raw attribution weights; known-answer tests
- [x] Empirical and expected utility; the closed form against numerical integration of Eq. 9
- [x] Hashing as the notebook's FeatureHasher; LCB and AB on the rolling windows; mean calibration; run end to end on days 0 to 21 only (R3)
- [x] Peak memory of one `2^18` fit measured; the `2^24` run under its 6 GiB limit
- [x] Read entry committed; anchor read (R4); label, tolerances and figures of PREREGISTRATION 7 committed

## M3 Models (after the anchor's label)
- [x] Determinism test on synthetic data: two fits at 4 threads identical; 2 and 4 threads compared and recorded
- [x] Vocabularies and encoded arrays from training days
- [x] LR; CTR-DeepFM and CVR-DeepFM; ESMM with the loss of Eq. 3; tests on synthetic data
- [x] AUC, log loss, mean ratio, calibration error; the campaign bootstrap; Holm; MDD; the 3% band; seed rule
- [x] Trial records in `records/trials.jsonl`; the search on training and validation days
- [x] Selection from the records; final fits with seeds 0 to 4

## M4 Pacing and serving
- [x] Plan shares; budgets; Python reference replay with `none`, `pid` and `dual`; known-answer tests
- [x] ONNX and int8 exports; agreement of torch and ONNX Runtime on validation rows
- [x] Go module (`go.mod`): pacers, ONNX scoring, `replay`; golangci-lint in CI; known-answer tests; Go against Python ONNX Runtime, compared bit for bit
- [x] Go replay against the Python replay on the same scores on validation days: identical wins and totals
- [x] Pacer tuning on validation days; Go scoring time, float32 and int8, on validation-day rows

## M5 Main read
- [x] Dry run of every output on validation days, committed (219ca4c)
- [x] Manifest of the frozen set committed (end of R5; da5b609)
- [x] Read entry committed; main read (R6), including the int8 AUC and log loss change; results committed (entry 46955a6, results a5cd779)

## M6 Report
- [x] Tables written by a command from the result files (command f04cc87; CI check 990efa1)
- [x] README: what it is, results with intervals and MDDs, how to rerun, limits (rendered 1a8e7e1, 57d6e34, 990efa1)

## After M6
- [x] H5 against H3 at β = ∞ corrected, a post hoc table of spend and utility, related work (D100)
