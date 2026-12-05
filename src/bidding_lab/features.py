"""Vocabularies and encoded arrays of the in-study models (METHODS 4; D034).

`build` reads the eleven fields and the labels of days 0 to 21 from the file of R2 it is given,
builds one vocabulary per field on training days 0 to 18 and encodes every row. The `features`
command writes the vocabularies and arrays outside the repository with `np.save` (a header and
the raw bytes, nothing that depends on the time) and an aggregate record to
`records/vocabulary.json`. Nothing here opens another file.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from bidding_lab.anchor import Days, checked_file, proc_status, utc_now, write_json
from bidding_lab.checks import DEV_FILE, CountsMismatch
from bidding_lab.counts import IntArray, last_click
from bidding_lab.data import sha256_file
from bidding_lab.versions import check_versions

RAW_FIELDS = ("campaign", *(f"cat{i}" for i in range(1, 10)))
FIELDS = (*RAW_FIELDS, "time_bucket")
TIME_COLUMN = "time_since_last_click"
TRAINING_DAYS = (0, 18)
VALIDATION_DAYS = (19, 21)
MIN_ROWS = 10
MAX_VALUES = 262_144
MAX_EXPONENT = 22
# Above 2^23 every 1 + floor(t) has an exponent past MAX_EXPONENT; the bound keeps the integer
# exact in float64.
EXPONENT_BOUND = 2.0**23

FloatArray = npt.NDArray[np.float64]
Int32Array = npt.NDArray[np.int32]
Int8Array = npt.NDArray[np.int8]
DayArray = npt.NDArray[np.int16]


def time_bucket(t: FloatArray) -> IntArray:
    """METHODS 4: 0 if `t < 0`, otherwise `1 + min(floor(log2(1 + t)), 22)`.

    For `t >= 0`, `floor(log2(1 + t)) = floor(log2(1 + floor(t)))`: powers of 2 are integers,
    so `1 + t` and the integer `1 + floor(t)` lie between the same two of them. The integer's
    exponent comes from `frexp`, which is exact, so no rounded `log2` near a power of 2 moves a
    row to the next bucket.
    """
    if np.isnan(t).any():
        raise ValueError(f"{TIME_COLUMN}: {int(np.isnan(t).sum())} NaN values; S5a removes them")
    n = 1.0 + np.minimum(np.floor(t), EXPONENT_BOUND)
    _, exponent = np.frexp(n)  # n = m 2^e with m in [0.5, 1), so floor(log2(n)) = e - 1
    bucket = 1 + np.minimum(exponent.astype(np.int64) - 1, MAX_EXPONENT)
    result: IntArray = np.where(t < 0, 0, bucket)
    return result


def build_vocabulary(
    values: IntArray, min_rows: int = MIN_ROWS, max_values: int = MAX_VALUES
) -> IntArray:
    """The values with at least `min_rows` rows, at most the `max_values` most frequent, in index
    order: by count, descending, ties to the smaller value (D034). The value at position `i` has
    index `i + 1`; every other value has index 0."""
    unique, counts = np.unique(values, return_counts=True)
    kept = counts >= min_rows
    unique, counts = unique[kept], counts[kept]
    vocabulary: IntArray = unique[np.lexsort((unique, -counts))][:max_values]
    return vocabulary


def encode(values: IntArray, vocabulary: IntArray) -> Int32Array:
    """The index of each value in `vocabulary` (`build_vocabulary`'s order, from 1); 0 for a
    value not in it."""
    if vocabulary.size == 0:
        return np.zeros(values.shape, dtype=np.int32)
    sorter = np.argsort(vocabulary)
    ordered = vocabulary[sorter]
    position = np.minimum(np.searchsorted(ordered, values), ordered.size - 1)
    index: Int32Array = np.where(ordered[position] == values, sorter[position] + 1, 0).astype(
        np.int32
    )
    return index


@dataclass(frozen=True)
class Encoded:
    """Days 0 to 21 in file order: `x[:, j]` is field `FIELDS[j]`'s index."""

    vocabularies: dict[str, IntArray]
    distinct_training: dict[str, int]
    eligible: dict[str, int]
    x: Int32Array
    day: DayArray
    click: Int8Array
    lc: Int8Array
    y: Int8Array

    def arrays(self) -> dict[str, npt.NDArray[Any]]:
        """Every array written, by file stem."""
        return {
            **{f"vocabulary-{f}": v for f, v in self.vocabularies.items()},
            "x": self.x,
            "day": self.day,
            "click": self.click,
            "lc": self.lc,
            "y": self.y,
        }


def table_sizes(vocabularies: dict[str, IntArray]) -> list[int]:
    """Rows of each field's table in `FIELDS` order: its kept values and index 0. The models
    take their sizes from here and only from here."""
    return [int(vocabularies[f].size) + 1 for f in FIELDS]


def day_counts(
    day: DayArray, click: Int8Array, lc: Int8Array, y: Int8Array
) -> list[dict[str, int]]:
    """Rows, clicks, `lc` and `y` per day 0 to 21."""
    n_days = VALIDATION_DAYS[1] + 1
    weights = {"rows": None, "clicks": click, "lc": lc, "y": y}
    counts = {k: np.bincount(day, weights=w, minlength=n_days) for k, w in weights.items()}
    return [{"day": d, **{k: int(counts[k][d]) for k in weights}} for d in range(n_days)]


def check_counts(found: list[dict[str, int]], r0: dict[str, Any]) -> None:
    """Stop when a day's rows, clicks, `lc` or `y` differ from R0's counts of the same day."""
    expected = {d["day"]: d for d in r0["days"]}
    names = {"rows": "rows", "clicks": "clicks", "lc": "lc", "y": "click_lc"}
    wrong = [
        f"day {c['day']} {k}: {c[k]}, R0 {expected[c['day']][r0_name]}"
        for c in found
        for k, r0_name in names.items()
        if c[k] != expected[c["day"]][r0_name]
    ]
    if wrong:
        raise CountsMismatch("; ".join(wrong))


def field_values(days: Days, field: str) -> IntArray:
    first, last = TRAINING_DAYS[0], VALIDATION_DAYS[1]
    if field == "time_bucket":
        return time_bucket(days.column(TIME_COLUMN, first, last))
    values: IntArray = days.column(field, first, last)
    return values


def build(days: Days, r0: dict[str, Any]) -> Encoded:
    """Labels of days 0 to 21, checked against R0's counts before any vocabulary is built;
    then each field's vocabulary on days 0 to 18 and its index on every row."""
    first, last = TRAINING_DAYS[0], VALIDATION_DAYS[1]
    day = days.days_of(first, last)
    click = days.column("click", first, last).astype(np.int8)
    lc = last_click(
        *(days.column(c, first, last) for c in ("attribution", "click_pos", "click_nb"))
    )
    lc8 = lc.astype(np.int8)
    y = click * lc8
    check_counts(day_counts(day, click, lc8, y), r0)
    training = day <= TRAINING_DAYS[1]
    x = np.empty((day.size, len(FIELDS)), dtype=np.int32)
    vocabularies: dict[str, IntArray] = {}
    distinct: dict[str, int] = {}
    eligible: dict[str, int] = {}
    for j, field in enumerate(FIELDS):
        values = field_values(days, field)
        training_values = values[training]
        _, counts = np.unique(training_values, return_counts=True)
        distinct[field] = int(counts.size)
        eligible[field] = int((counts >= MIN_ROWS).sum())
        vocabularies[field] = build_vocabulary(training_values)
        x[:, j] = encode(values, vocabularies[field])
    return Encoded(vocabularies, distinct, eligible, x, day, click, lc8, y)


def write_arrays(encoded: Encoded, directory: Path) -> dict[str, dict[str, Any]]:
    """Each array to `<stem>.npy`; returns name, bytes, SHA-256, dtype and shape of each."""
    directory.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, Any]] = {}
    for stem, array in encoded.arrays().items():
        path = directory / f"{stem}.npy"
        np.save(path, array, allow_pickle=False)
        files[path.name] = {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "dtype": str(array.dtype),
            "shape": list(array.shape),
        }
    return files


def summary(encoded: Encoded) -> dict[str, Any]:
    """Aggregate counts of the vocabularies and the labels; no row-level value."""
    training = encoded.day <= TRAINING_DAYS[1]
    fields: dict[str, dict[str, Any]] = {}
    for j, field in enumerate(FIELDS):
        to_0 = encoded.x[:, j] == 0
        fields[field] = {
            "distinct_training": encoded.distinct_training[field],
            "at_least_min_rows": encoded.eligible[field],
            "kept": int(encoded.vocabularies[field].size),
            "cap_reached": encoded.eligible[field] > MAX_VALUES,
            "rows_to_0_training": int(to_0[training].sum()),
            "rows_to_0_validation": int(to_0[~training].sum()),
        }
    positives, rows = int(np.count_nonzero(encoded.y[training])), int(training.sum())
    return {
        "fields": fields,
        "table_sizes": table_sizes(encoded.vocabularies),
        "table_rows": sum(table_sizes(encoded.vocabularies)),
        "day_counts": day_counts(encoded.day, encoded.click, encoded.lc, encoded.y),
        "y_bar": {"value": positives / rows, "positives": positives, "rows": rows},
    }


def features(
    data_dir: Path,
    checks_path: Path,
    counts_path: Path,
    out: Path,
    arrays_dir: Path,
    commit: str,
) -> None:
    """The `features` command: versions and the file of days 0 to 21 checked before any read;
    vocabularies on days 0 to 18; arrays of days 0 to 21 to `arrays_dir`; the record to `out`."""
    versions = check_versions()
    checks = json.loads(checks_path.read_text(encoding="utf-8"))
    dev_path = data_dir / DEV_FILE
    sha256 = checked_file(dev_path, checks["files"][DEV_FILE])
    r0 = json.loads(counts_path.read_text(encoding="utf-8"))
    start, utc_start = time.monotonic(), utc_now()
    encoded = build(Days([dev_path]), r0)
    files = write_arrays(encoded, arrays_dir)
    record = {
        "file": DEV_FILE,
        "sha256": sha256,
        "commit": commit,
        "versions": versions,
        "training_days": list(TRAINING_DAYS),
        "validation_days": list(VALIDATION_DAYS),
        "min_rows": MIN_ROWS,
        "max_values": MAX_VALUES,
        "field_order": list(FIELDS),
        **summary(encoded),
        "files": files,
        "utc_start": utc_start,
        "utc_end": utc_now(),
        "wall_seconds": round(time.monotonic() - start, 1),
        "vm_hwm_bytes": proc_status("VmHWM"),
    }
    write_json(out, record)
