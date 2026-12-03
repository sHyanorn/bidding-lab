"""Synthetic files with the columns of the released file, for tests and CI. No real row is used."""

import gzip
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

from bidding_lab.data import COLUMNS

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
