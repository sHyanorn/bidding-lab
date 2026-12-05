"""Synthetic files with the columns of the released file, and synthetic encoded arrays, for tests,
CI and the determinism run. No real row is used."""

import gzip
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import expit

from bidding_lab.data import COLUMNS, sha256_file
from bidding_lab.features import FIELDS

Row = Mapping[str, object]

# A row without click or conversion. The README gives -1 for a missing conversion timestamp
# and id; -1 for the click columns is assumed.
DEFAULTS: dict[str, object] = {
    **dict.fromkeys(COLUMNS, 0),
    "conversion_timestamp": -1,
    "conversion_id": -1,
    "click_pos": -1,
    "click_nb": -1,
    "time_since_last_click": -1,
    "cost": 0.0,
    "cpo": 0.0,
}


def write_tsv_gz(path: Path, rows: Iterable[Row]) -> None:
    """Write `rows` as a gzipped TSV with a header; columns a row leaves out take DEFAULTS."""
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        f.write("\t".join(COLUMNS) + "\n")
        for row in rows:
            unknown = set(row) - set(COLUMNS)
            if unknown:
                raise KeyError(f"unknown columns {sorted(unknown)}")
            values = {**DEFAULTS, **row}
            f.write("\t".join(str(values[c]) for c in COLUMNS) + "\n")


def random_rows(n: int, n_days: int, seed: int) -> list[dict[str, int | float]]:
    """`n` random rows over `n_days` days, sorted by timestamp."""
    rng = np.random.default_rng(seed)
    timestamps = np.sort(rng.integers(0, n_days * 86_400, n))
    rows: list[dict[str, int | float]] = []
    for i, t in enumerate(timestamps):
        click = int(rng.random() < 0.3)
        conversion = int(rng.random() < 0.2)
        row: dict[str, int | float] = {
            "timestamp": int(t),
            "uid": int(rng.integers(0, 1_000)),
            "campaign": int(rng.integers(0, 20)),
            "click": click,
            "conversion": conversion,
            "cost": round(float(rng.random()) * 1e-3, 8),
            "cpo": round(float(rng.random()) * 10, 6),
            **{f"cat{j}": int(rng.integers(0, 50)) for j in range(1, 10)},
        }
        if conversion:
            click_nb = int(rng.integers(1, 5))
            row |= {
                "conversion_timestamp": int(t) + int(rng.integers(1, 86_400)),
                "conversion_id": i,
                "attribution": int(rng.random() < 0.5),
                "click_nb": click_nb,
                "click_pos": int(rng.integers(0, click_nb)),
            }
        if click:
            row["time_since_last_click"] = int(rng.integers(0, 86_400))
        rows.append(row)
    return rows


# Synthetic encoded arrays in the layout the `features` command writes (features.Encoded).

FIELD_COUNT = 11
# Rates of the training days (records/counts.json): clicks per row, and lc per click.
CLICK_RATE = 0.357
LC_PER_CLICK = 0.0372
TRAINING_DAY_COUNT = 19
VALIDATION_DAY_COUNT = 3


def _intercept(z: npt.NDArray[np.float64], rate: float) -> float:
    """The intercept `b` with `mean(sigmoid(b + z)) = rate`, by bisection."""
    low, high = -30.0, 30.0
    for _ in range(60):
        mid = (low + high) / 2
        if float(expit(mid + z).mean()) < rate:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def encoded_features(
    directory: Path, training_rows: int, validation_rows: int, sizes: Sequence[int], seed: int = 0
) -> dict[str, Any]:
    """Write synthetic vocabularies and arrays of days 0 to 21 to `directory`, one `.npy` per
    array as the `features` command names them, and return a record with the keys of
    `records/vocabulary.json` that the trainer reads: `table_sizes`, `files` and `y_bar`.

    Each field's index is uniform over its table; `click` and `lc` follow fixed logistic models of
    the indices at the training days' rates, and `lc` is 1 only on clicked rows, as in the file."""
    if len(sizes) != FIELD_COUNT:
        raise ValueError(f"{len(sizes)} table sizes; expected {FIELD_COUNT}")
    rng = np.random.default_rng(seed)
    n = training_rows + validation_rows
    x = np.empty((n, FIELD_COUNT), dtype=np.int32)
    for j, size in enumerate(sizes):
        x[:, j] = rng.integers(0, size, n, dtype=np.int32)
    z_click, z_lc = np.zeros(n), np.zeros(n)
    for z in (z_click, z_lc):
        for j, size in enumerate(sizes):
            z += rng.normal(0.0, 0.5, size)[x[:, j]]
    sample = slice(0, min(n, 200_000))
    p_click = expit(_intercept(z_click[sample], CLICK_RATE) + z_click)
    p_lc = expit(_intercept(z_lc[sample], LC_PER_CLICK) + z_lc)
    click = (rng.random(n) < p_click).astype(np.int8)
    lc = (click * (rng.random(n) < p_lc)).astype(np.int8)
    day = np.concatenate(
        [
            np.sort(rng.integers(0, TRAINING_DAY_COUNT, training_rows)),
            np.sort(rng.integers(0, VALIDATION_DAY_COUNT, validation_rows)) + TRAINING_DAY_COUNT,
        ]
    ).astype(np.int16)
    arrays: dict[str, npt.NDArray[Any]] = {
        **{
            f"vocabulary-{field}": np.arange(1, size, dtype=np.int64) * 7
            for field, size in zip(FIELDS, sizes, strict=True)
        },
        "x": x,
        "day": day,
        "click": click,
        "lc": lc,
        "y": click * lc,
    }
    directory.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, Any]] = {}
    for stem, array in arrays.items():
        path = directory / f"{stem}.npy"
        np.save(path, array, allow_pickle=False)
        files[path.name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    positives = int(np.count_nonzero(lc[:training_rows]))
    return {
        "table_sizes": [int(s) for s in sizes],
        "files": files,
        "y_bar": {
            "value": positives / training_rows,
            "positives": positives,
            "rows": training_rows,
        },
    }
