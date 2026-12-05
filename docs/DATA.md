# Data

One file, the Criteo Attribution Modeling for Bidding dataset. The repository holds download code, checksums and aggregate results; never the data or any row-level file derived from it.

## File

| Item | Value |
|---|---|
| File | `criteo_attribution_dataset.tsv.gz` |
| Source | `https://huggingface.co/datasets/criteo/criteo-attribution-dataset`, revision `904188a63cbad78bee43cd26ff5ee4ac77903986` |
| Bytes | 653,015,824 |
| SHA-256 | `94ac7a465564349bc7ba008602211d5990a3c53cc133abc0aadef61ea2391a98`, as published in the repository's file index; confirmed at download on 2026-12-03, recorded in `records/counts.json` and pinned in `scripts/data.sha256` |
| Terms | Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0) |
| Account | none; the Hugging Face repository is not gated |

The download link on the Criteo AI Lab page, `http://go.criteo.net/criteo-research-attribution-dataset.zip`, returned 404 on 2026-12-03, over http and https. The Hugging Face repository belongs to Criteo's organisation and holds the file its README lists, the notebook that accompanies the paper (`Experiments.ipynb`) and the README.

## Terms

The Criteo AI Lab page states the terms under "CRITEO DATA TERMS OF USE": the CC BY-NC-SA 4.0 public licence, use for non-commercial purposes only, and a request to cite the paper. The Hugging Face README states `license: cc-by-nc-sa-4.0`. This repository uses the data for non-commercial research, publishes no part of it, and cites:

Diemert, E., Meynet, J., Galland, P., Lefortier, D. (2017). Attribution Modeling Increases Efficiency of Bidding in Display Advertising. AdKDD and TargetAd Workshop, KDD 2017. https://arxiv.org/abs/1707.06409

## Content

From the README: a sample of 30 days of Criteo live traffic, one line per displayed impression, sorted by timestamp; 16.5M impressions, 45K conversions, 700 campaigns, 2.4 GB uncompressed.

From the file (`records/counts.json`, `records/conversion-counts.json`): 16,468,027 rows on day indices 0 to 30 (METHODS 1), so 31 days; days 29 and 30 hold 962,278 rows and are not used. 806,196 rows have `conversion = 1`, on 435,810 distinct `conversion_id`. 216,528 rows have `lc = 1`, on 215,849 `conversion_id`, 679 of them with two such rows. The README's 45K conversions do not match these counts; the test days 22 to 28 alone hold 44,786 `lc` rows, and the README does not say what it counts (PREREGISTRATION 3).

Columns, tab-separated:

| Column | Meaning (README) | Used here |
|---|---|---|
| `timestamp` | time of the impression, 0 for the first; in seconds, as the notebook's days of 86,400 units imply (cell 5) | days and hours (METHODS 1) |
| `uid` | user identifier | no |
| `campaign` | campaign identifier | feature; budget unit |
| `conversion` | 1 if a conversion followed within 30 days, attributed or not | per-day counts; the delay of the λ fit (METHODS 5.1) |
| `conversion_timestamp` | time of the conversion, -1 if none | attribution model of the anchor |
| `conversion_id` | conversion identifier, -1 if none | conversion counts (PREREGISTRATION 3); attribution weights of `U_A` (METHODS 8) |
| `attribution` | 1 if the conversion was attributed to Criteo | labels |
| `click` | 1 if the impression was clicked | labels |
| `click_pos` | position of the click before a conversion, 0 for the first | labels |
| `click_nb` | number of clicks before a conversion | labels |
| `cost` | price paid for the display, transformed | utility and budgets |
| `cpo` | cost per order of an attributed conversion, transformed | value of a conversion in bids |
| `time_since_last_click` | seconds since the last click | feature; attribution bidder |
| `cat1` to `cat9` | undisclosed categorical context features | features |

`cost` and `cpo` are transformed, not real prices (README). Utilities and spends here are in those units.

## What is read before the registration

After the download and before `docs/PREREGISTRATION.md` was committed, the `counts` command read six columns (`timestamp`, `click`, `conversion`, `attribution`, `click_pos`, `click_nb`) and wrote, per day, the number of rows, clicks, rows with `conversion = 1`, last-click attributed conversions (`lc`) and CTCVR positives (`click x lc`) (METHODS 2). The counts are aggregate and are committed in `records/counts.json`. The `conversions` command then read these six columns and a seventh, `conversion_id`, and wrote how the `lc` rows map to conversion ids, in `records/conversion-counts.json` (PREREGISTRATION 3 and 4). Nothing else of the data was read, converted or summarised before that commit.

## Where the data live

Outside the repository, in a data directory given by `--data` (default `~/data/criteo-attribution/`):

- the archive;
- `days-00-21.parquet` and `test/test-days-22-28.parquet`, written by the whole-file checks (R2) after the registration: the 21 used columns of days 0 to 21 and of the test days 22 to 28, in file order. The test file sits in a directory of its own, so no listing of the data directory finds it; only the checks, the anchor read and the main read open the test file (PREREGISTRATION 4). `uid` is not copied, rows removed by S5a are not written, and days 29 and later are not copied. Their rows, sizes and SHA-256 are in `records/checks.json`;
- encoded feature arrays and model files; the manifest of the frozen set lists the SHA-256 of those the main read uses (PREREGISTRATION 6);
- under `m4/`, the ONNX and int8 graphs and the rows, plan, scores and replay tables of D057.
