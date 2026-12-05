"""The determinism run before the search (METHODS 1 and 5.5; D019, D047).

Synthetic arrays of the training shape (the training and validation row counts, the eleven
fields at the table sizes of `records/vocabulary.json`), so no row of the data is read. One
configuration is fitted for one epoch three times, each fit in a process of its own through the
search's own code: at 4 threads, at 4 threads again and at 2 threads. The record says whether
the two 4-thread fits gave identical validation predictions and whether 2 and 4 threads agree,
with the largest difference of each.
"""

import dataclasses
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from bidding_lab import synthetic, train
from bidding_lab.anchor import OVER_LIMIT, utc_now, write_json
from bidding_lab.versions import check_versions

# PREREGISTRATION 10 and records/counts.json: rows of days 0 to 18 and 19 to 21.
TRAINING_ROWS = 10_270_476
VALIDATION_ROWS = 1_697_400
# The largest drawn configuration: ESMM 152 (k 32, [400, 400, 400]; plan-m3 Q6).
MODEL, INDEX = train.ESMM, 152
THREADS = (4, 4, 2)
DATA_SEED = 0


def compared(fits: list[dict[str, Any]], predictions: list[Any], i: int, j: int) -> dict[str, Any]:
    """Fit `i` against fit `j`: identical validation predictions, their largest difference, and
    equal model files."""
    if max(i, j) >= len(predictions):
        return {"identical": None, "max_abs_difference": None, "same_model_file": None}
    a, b = predictions[i], predictions[j]
    return {
        "identical": bool(np.array_equal(a, b, equal_nan=True)),
        "max_abs_difference": float(np.max(np.abs(a.astype(np.float64) - b))),
        "same_model_file": fits[i]["model_sha256"] == fits[j]["model_sha256"],
    }


def determinism(
    repo: Path,
    out: Path,
    commit: str,
    training_rows: int = TRAINING_ROWS,
    validation_rows: int = VALIDATION_ROWS,
    work: Path | None = None,
) -> dict[str, Any]:
    """The run of D047, written to `out`. Arrays and models go to a temporary directory under
    `work` and are deleted at the end."""
    versions = check_versions()
    sizes = json.loads((repo / train.VOCABULARY).read_text(encoding="utf-8"))["table_sizes"]
    utc_start, start = utc_now(), time.monotonic()
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        arrays = Path(tmp) / "features"
        vocabulary = synthetic.encoded_features(
            arrays, training_rows, validation_rows, sizes, DATA_SEED
        )
        fits, predictions = [], []
        for n, threads in enumerate(THREADS):
            spec = dataclasses.replace(train.REGISTERED, max_epochs=1, threads=threads)
            job = train.FitJob(
                MODEL, INDEX, 0, spec, str(arrays), vocabulary, tmp, f"fit-{n}", commit
            )
            (record,) = train.run_guarded_fits([job])
            fits.append({k: record[k] for k in ("status", "threads", *train.TIME_KEYS)})
            if record["status"] == OVER_LIMIT:
                break
            fits[-1] |= {k: record[k] for k in ("model_sha256", "predictions_sha256")}
            predictions.append(np.load(Path(tmp) / record["predictions_file"]))
    result = {
        "model": MODEL,
        "index": INDEX,
        "epochs": 1,
        "training_rows": training_rows,
        "validation_rows": validation_rows,
        "table_sizes": sizes,
        "data_seed": DATA_SEED,
        "fits": fits,
        "4_and_4_threads": compared(fits, predictions, 1, 0),
        "2_and_4_threads": compared(fits, predictions, 2, 0),
        "cpu": train.cpu_model(),
        "versions": versions,
        "commit": commit,
        "utc_start": utc_start,
        "utc_end": utc_now(),
        "wall_seconds": round(time.monotonic() - start, 1),
    }
    write_json(out, result)
    return result
