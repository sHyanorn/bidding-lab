"""Per-day counts of step R0 (PREREGISTRATION 3, 4 and 10), the only read before registration."""

import json
import re
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.csv as pacsv

SECONDS_PER_DAY = 86_400
# The file covers 30 days (dataset README); a later day can only come from a corrupt timestamp.
MAX_DAY = 40
# The six columns PREREGISTRATION 4 allows at R0; no other column is parsed.
COUNT_COLUMNS = ("timestamp", "click", "conversion", "attribution", "click_pos", "click_nb")
BINARY_COLUMNS = ("click", "conversion", "attribution")
COUNTS = ("rows", "clicks", "conversion_rows", "lc", "click_lc")

IntArray = npt.NDArray[np.int64]
# Row number (header is row 1, blank lines not counted; None if pyarrow does not know it),
# expected and actual field counts.
InvalidRow = tuple[int | None, int, int]


class MalformedFile(ValueError):
    """A row pyarrow cannot parse. The message never holds row content (PREREGISTRATION 3)."""


def last_click(attribution: IntArray, click_pos: IntArray, click_nb: IntArray) -> IntArray:
    """`lc = attribution x [click_pos = click_nb - 1]` (METHODS 2, the notebook's last_click)."""
    lc: IntArray = attribution * (click_pos == click_nb - 1).astype(np.int64)
    return lc


def checked_columns(batch: Any, names: tuple[str, ...]) -> dict[str, IntArray]:
    """Columns `names` of `batch` as arrays, after the R0 checks: no missing value, 0 and 1 only
    in the binary columns, timestamps on days 0 to MAX_DAY. Must include timestamp."""
    columns: dict[str, IntArray] = {}
    for name in names:
        column = batch.column(name)
        if column.null_count:
            raise ValueError(f"{name}: {column.null_count} missing values; expected none")
        columns[name] = column.to_numpy()
    for name in (n for n in BINARY_COLUMNS if n in columns):
        if not np.isin(columns[name], (0, 1)).all():
            raise ValueError(f"{name}: values other than 0 and 1")
    first, last = columns["timestamp"].min(), columns["timestamp"].max()
    if first < 0:
        raise ValueError(f"timestamp: {first}; expected 0 or more")
    if last // SECONDS_PER_DAY > MAX_DAY:
        day = last // SECONDS_PER_DAY
        raise ValueError(f"timestamp: {last} is day {day}; expected days 0 to {MAX_DAY}")
    return columns


def _record_invalid_row(found: list[InvalidRow]) -> Callable[[Any], str]:
    def handler(row: Any) -> str:
        found.append((row.number, row.expected_columns, row.actual_columns))
        return "error"

    return handler


def _describe(error: Exception, invalid: list[InvalidRow]) -> str:
    if invalid:
        number, expected, actual = invalid[-1]
        where = "an unknown row" if number is None else f"row {number} (header is row 1)"
        return f"{where}: {actual} fields, expected {expected}; the row is not shown"
    message = str(error)
    row = re.search(r"Row #(\d+)", message)
    where = f"row {row.group(1)}" if row else "an unknown row"
    kind = "conversion error" if "conversion error" in message else "parse error"
    return f"CSV {kind} at {where}; the row is not shown"


def open_reader(
    path: Path,
    block_size: int,
    invalid: list[InvalidRow],
    names: tuple[str, ...] = COUNT_COLUMNS,
    types: Mapping[str, Any] | None = None,
) -> Any:
    """A streaming reader that parses and converts the columns `names` only, as int64 unless
    `types` names another type.

    Blank lines are skipped (pyarrow's default); they hold no row.
    """
    types = types or {}
    return pacsv.open_csv(
        pa.input_stream(str(path), compression="gzip"),
        # One parsing thread: pyarrow then knows the number of an invalid row.
        read_options=pacsv.ReadOptions(block_size=block_size, use_threads=False),
        parse_options=pacsv.ParseOptions(
            delimiter="\t", invalid_row_handler=_record_invalid_row(invalid)
        ),
        convert_options=pacsv.ConvertOptions(
            include_columns=list(names),
            column_types={name: types.get(name, pa.int64()) for name in names},
        ),
    )


def read_batches(
    path: Path,
    names: tuple[str, ...],
    block_size: int = 1 << 24,
    types: Mapping[str, Any] | None = None,
) -> Iterator[Any]:
    """Non-empty record batches of the columns `names` of `path`.

    A malformed row stops the read with its number and no content.
    """
    invalid: list[InvalidRow] = []
    try:
        for batch in open_reader(path, block_size, invalid, names, types):
            if batch.num_rows:
                yield batch
    except pa.ArrowInvalid as error:
        # pyarrow's message quotes the raw line, which holds columns that are not to be read.
        raise MalformedFile(_describe(error, invalid)) from None


def read_columns(
    path: Path, names: tuple[str, ...], block_size: int = 1 << 24
) -> Iterator[dict[str, IntArray]]:
    """Checked integer columns `names` of `path`, one dict per non-empty batch."""
    for batch in read_batches(path, names, block_size):
        yield checked_columns(batch, names)


def count_days(path: Path, block_size: int = 1 << 24) -> list[dict[str, int]]:
    """Stream the six columns of `path` and return the five counts for every day 0 to the last."""
    totals = {name: np.zeros(0, dtype=np.int64) for name in COUNTS}
    for c in read_columns(path, COUNT_COLUMNS, block_size):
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
