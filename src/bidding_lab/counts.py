"""Per-day counts of step R0 (PREREGISTRATION 3, 4 and 10), the only read before registration."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.csv as pacsv

SECONDS_PER_DAY = 86_400
# The six columns PREREGISTRATION 4 allows at R0; no other column is parsed.
COUNT_COLUMNS = ("timestamp", "click", "conversion", "attribution", "click_pos", "click_nb")
BINARY_COLUMNS = ("click", "conversion", "attribution")
COUNTS = ("rows", "clicks", "conversion_rows", "lc", "click_lc")

IntArray = npt.NDArray[np.int64]


def last_click(attribution: IntArray, click_pos: IntArray, click_nb: IntArray) -> IntArray:
    """`lc = attribution x [click_pos = click_nb - 1]` (METHODS 2, the notebook's last_click)."""
    lc: IntArray = attribution * (click_pos == click_nb - 1).astype(np.int64)
    return lc


def _columns(batch: Any) -> dict[str, IntArray]:
    columns: dict[str, IntArray] = {}
    for name in COUNT_COLUMNS:
        column = batch.column(name)
        if column.null_count:
            raise ValueError(f"{name}: {column.null_count} missing values; expected none")
        columns[name] = column.to_numpy()
    for name in BINARY_COLUMNS:
        if not np.isin(columns[name], (0, 1)).all():
            raise ValueError(f"{name}: values other than 0 and 1")
    first = columns["timestamp"].min()
    if first < 0:
        raise ValueError(f"timestamp: {first}; expected 0 or more")
    return columns


def count_days(path: Path, block_size: int = 1 << 24) -> list[dict[str, int]]:
    """Stream the six columns of `path` and return the five counts for every day 0 to the last."""
    reader = pacsv.open_csv(
        pa.input_stream(str(path), compression="gzip"),
        read_options=pacsv.ReadOptions(block_size=block_size),
        parse_options=pacsv.ParseOptions(delimiter="\t"),
        convert_options=pacsv.ConvertOptions(
            include_columns=list(COUNT_COLUMNS),
            column_types={name: pa.int64() for name in COUNT_COLUMNS},
        ),
    )
    totals = {name: np.zeros(0, dtype=np.int64) for name in COUNTS}
    for batch in reader:
        if batch.num_rows == 0:
            continue
        c = _columns(batch)
        lc = last_click(c["attribution"], c["click_pos"], c["click_nb"])
        weights = {
            "rows": np.ones_like(lc),
            "clicks": c["click"],
            "conversion_rows": c["conversion"],
            "lc": lc,
            "click_lc": c["click"] * lc,
        }
        day = c["timestamp"] // SECONDS_PER_DAY
        n_days = max(int(day.max()) + 1, totals["rows"].size)
        for name in COUNTS:
            counts = np.bincount(day, weights=weights[name], minlength=n_days)
            totals[name] = np.pad(totals[name], (0, n_days - totals[name].size))
            totals[name] += counts.astype(np.int64)
    n_days = totals["rows"].size
    return [{"day": d, **{k: int(totals[k][d]) for k in COUNTS}} for d in range(n_days)]


def write_counts(
    path: Path, out: Path, sha256: str, versions: dict[str, str], block_size: int = 1 << 24
) -> None:
    record = {
        "file": path.name,
        "sha256": sha256,
        "columns_read": list(COUNT_COLUMNS),
        "versions": versions,
        "days": count_days(path, block_size),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def read_counts(path: Path) -> dict[str, Any]:
    record: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return record
