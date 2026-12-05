"""Whole-file checks S5 and the two Parquet files of step R2 (PREREGISTRATION 4 and 11).

The only code besides the read command that names the test file (D021).
"""

import time
from datetime import UTC, datetime
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from bidding_lab.counts import (
    MAX_DAY,
    SECONDS_PER_DAY,
    IntArray,
    checked_columns,
    last_click,
    read_batches,
)
from bidding_lab.data import COLUMNS, sha256_file

# Every column but uid (PREREGISTRATION 2), in file order.
STUDY_COLUMNS = tuple(c for c in COLUMNS if c != "uid")
FLOAT_COLUMNS = ("cost", "cpo", "time_since_last_click")
COLUMN_TYPES = {c: pa.float64() if c in FLOAT_COLUMNS else pa.int64() for c in STUDY_COLUMNS}
SCHEMA = pa.schema([(c, COLUMN_TYPES[c]) for c in STUDY_COLUMNS])
# The integer columns that checked_columns tests as in R0 and that the counts below use.
CHECKED = ("timestamp", "click", "conversion", "attribution", "click_pos", "click_nb")

DEV_FILE = "days-00-21.parquet"
# In a directory of its own, so that no listing or glob of the data directory finds it.
TEST_DIR = "test"
TEST_FILE = "test-days-22-28.parquet"
LAST_DEV_DAY = 21
LAST_TEST_DAY = 28
LAMBDA_DAYS = range(1, 21)  # METHODS 5.1
S5C_PERCENT = 6
# The finite β of METHODS 8. Its Gamma shape β c + 1 is 0 or less when cost <= -1 / β, and
# the expected utility then has no value.
BETA = 1000.0
COST_FLOOR = -1 / BETA

N_DAYS = MAX_DAY + 1
# Per-day counts, in the order of the record's day table.
DAY_COUNTS = (
    "rows",
    "removed_s5a",
    "written",
    "cpo_at_or_below_0",
    "cpo_below_0",
    "cost_below_0",
    "cost_at_or_below_minus_0.001",
    "lc_without_click",
    "lambda_rows",
    "lambda_delay_not_positive",
    "lambda_delay_not_positive_conversion_0",
)

BoolArray = npt.NDArray[np.bool_]


class CountsMismatch(RuntimeError):
    """The rows read differ from the R0 counts of the same file, or the rows written from the
    rows kept."""


def output_paths(data_dir: Path) -> dict[str, Path]:
    return {DEV_FILE: data_dir / DEV_FILE, TEST_FILE: data_dir / TEST_DIR / TEST_FILE}


def refuse_existing(data_dir: Path) -> None:
    existing = [str(p) for p in output_paths(data_dir).values() if p.exists()]
    if existing:
        raise FileExistsError(f"{', '.join(existing)} exist; R2 writes them once")


def _selections(day: IntArray) -> dict[str, BoolArray]:
    return {
        DEV_FILE: day <= LAST_DEV_DAY,
        TEST_FILE: (day > LAST_DEV_DAY) & (day <= LAST_TEST_DAY),
    }


def _bincount(day: IntArray, mask: BoolArray | None = None) -> IntArray:
    counts: IntArray = np.bincount(day if mask is None else day[mask], minlength=N_DAYS)
    return counts


def _days(timestamp: IntArray) -> IntArray:
    if timestamp.size and (timestamp.min() < 0 or timestamp.max() // SECONDS_PER_DAY > MAX_DAY):
        raise ValueError(f"timestamp outside days 0 to {MAX_DAY}")
    day: IntArray = timestamp // SECONDS_PER_DAY
    return day


class _Pass:
    """Counts of one pass over the file."""

    def __init__(self) -> None:
        self.days = {name: np.zeros(N_DAYS, dtype=np.int64) for name in DAY_COUNTS}
        self.missing = dict.fromkeys(STUDY_COLUMNS, 0)
        self.infinite = dict.fromkeys(FLOAT_COLUMNS, 0)
        self.removed_without_timestamp = 0

    def missing_rows(self, batch: Any) -> BoolArray:
        """S5a: rows with a missing value (a null string or NaN) in any study column."""
        any_missing = np.zeros(batch.num_rows, dtype=bool)
        for name in STUDY_COLUMNS:
            is_missing = pc.is_null(batch.column(name), nan_is_null=True).to_numpy(
                zero_copy_only=False
            )
            self.missing[name] += int(is_missing.sum())
            any_missing |= is_missing
        removed_ts = pc.drop_null(batch.column("timestamp").filter(pa.array(any_missing)))
        self.removed_without_timestamp += int(any_missing.sum()) - len(removed_ts)
        removed_day = _days(removed_ts.to_numpy())
        self.days["rows"] += _bincount(removed_day)
        self.days["removed_s5a"] += _bincount(removed_day)
        return any_missing

    def kept_rows(self, kept: Any) -> IntArray:
        """Counts over rows without a missing value; returns their days."""
        c = checked_columns(kept, CHECKED)
        day = _days(c["timestamp"])
        cost = kept.column("cost").to_numpy()
        cpo = kept.column("cpo").to_numpy()
        for name in FLOAT_COLUMNS:
            self.infinite[name] += int(np.isinf(kept.column(name).to_numpy()).sum())
        lc = last_click(c["attribution"], c["click_pos"], c["click_nb"])
        is_lambda_row = c["click_pos"] == c["click_nb"] - 1
        # The notebook's gap_click_sale: -1 on rows without a conversion.
        conversion_ts = kept.column("conversion_timestamp").to_numpy()
        delay = np.where(c["conversion"] == 1, conversion_ts - c["timestamp"], -1)
        not_positive = is_lambda_row & (delay <= 0)
        masks: dict[str, BoolArray | None] = {
            "rows": None,
            "cpo_at_or_below_0": cpo <= 0,
            # A negative bid makes the notebook's expected utility NaN.
            "cpo_below_0": cpo < 0,
            "cost_below_0": cost < 0,
            "cost_at_or_below_minus_0.001": cost <= COST_FLOOR,
            "lc_without_click": (lc == 1) & (c["click"] == 0),
            "lambda_rows": is_lambda_row,
            "lambda_delay_not_positive": not_positive,
            "lambda_delay_not_positive_conversion_0": not_positive & (c["conversion"] == 0),
        }
        for name, mask in masks.items():
            self.days[name] += _bincount(day, mask)
        return day


def _share(numerator: int, denominator: int) -> dict[str, Any]:
    return {
        "rows": numerator,
        "of": denominator,
        "share": numerator / denominator if denominator else None,
    }


def _sum(counts: IntArray, days: range) -> int:
    return int(counts[days.start : days.stop].sum())


def write_parquet(
    archive: Path, parts: dict[str, Path], block_size: int = 1 << 24
) -> tuple[_Pass, dict[str, int]]:
    """One pass over `archive`: S5 counts, and rows of days 0 to 21 and 22 to 28 without a
    missing value written, in file order, to `parts[DEV_FILE]` and `parts[TEST_FILE]`.
    Returns the counts and the row groups written per file."""
    counts = _Pass()
    row_groups = dict.fromkeys(parts, 0)
    writers = {
        name: pq.ParquetWriter(path, SCHEMA, compression="zstd", write_statistics=True)
        for name, path in parts.items()
    }
    try:
        for batch in read_batches(archive, STUDY_COLUMNS, block_size, COLUMN_TYPES):
            missing = counts.missing_rows(batch)
            kept = batch.filter(pa.array(~missing)) if missing.any() else batch
            if not kept.num_rows:
                continue
            day = counts.kept_rows(kept)
            for name, selected in _selections(day).items():
                if selected.any():
                    rows = kept.filter(pa.array(selected))
                    # One row group per read batch, rows in file order.
                    writers[name].write_batch(rows, row_group_size=rows.num_rows)
                    row_groups[name] += 1
                    counts.days["written"] += _bincount(day, selected)
    finally:
        for writer in writers.values():
            writer.close()
    return counts, row_groups


def _check_counts(counts: _Pass, r0: dict[str, Any], sha256: str) -> None:
    if r0["sha256"] != sha256:
        raise CountsMismatch(f"counts record is of SHA-256 {r0['sha256']}, not {sha256}")
    expected = np.zeros(N_DAYS, dtype=np.int64)
    for d in r0["days"]:
        expected[d["day"]] = d["rows"]
    found = counts.days["rows"]
    wrong = [
        f"day {d}: {found[d]} rows read, {expected[d]} counted at R0"
        for d in range(N_DAYS)
        if found[d] != expected[d]
    ]
    if counts.removed_without_timestamp:
        wrong.append(f"{counts.removed_without_timestamp} rows without a timestamp")
    if wrong:
        raise CountsMismatch("; ".join(wrong))


def _check_written(counts: _Pass) -> None:
    """Every kept row of days 0 to 28 written, and no row of a later day."""
    days = counts.days
    kept, written = days["rows"] - days["removed_s5a"], days["written"]
    wrong = [
        f"day {d}: {written[d]} rows written, {kept[d] if d <= LAST_TEST_DAY else 0} expected"
        for d in range(N_DAYS)
        if written[d] != (kept[d] if d <= LAST_TEST_DAY else 0)
    ]
    if wrong:
        raise CountsMismatch("; ".join(wrong))


def _footer(path: Path) -> dict[str, int]:
    meta = pq.ParquetFile(path).metadata
    return {"rows": meta.num_rows, "row_groups": meta.num_row_groups}


def run_checks(
    archive: Path,
    data_dir: Path,
    r0: dict[str, Any],
    sha256: str,
    versions: dict[str, str],
    commit: str,
    block_size: int = 1 << 24,
) -> dict[str, Any]:
    """Step R2: S5a to S5c and the two Parquet files. Returns the record.

    The files are renamed from .part only after the pass, the R0 counts check and S5c pass;
    otherwise both are removed. With S5c over 6% the record has `study_ends` true.
    """
    start, utc_start = time.monotonic(), datetime.now(UTC)
    final = output_paths(data_dir)
    final[TEST_FILE].parent.mkdir(exist_ok=True)
    parts = {name: path.with_name(path.name + ".part") for name, path in final.items()}
    try:
        counts, row_groups = write_parquet(archive, parts, block_size)
        _check_counts(counts, r0, sha256)
        _check_written(counts)
        footers = {name: _footer(path) for name, path in parts.items()}
        written = {
            DEV_FILE: _sum(counts.days["written"], range(0, LAST_DEV_DAY + 1)),
            TEST_FILE: _sum(counts.days["written"], range(LAST_DEV_DAY + 1, LAST_TEST_DAY + 1)),
        }
        for name, footer in footers.items():
            if footer != {"rows": written[name], "row_groups": row_groups[name]}:
                raise CountsMismatch(f"{name}: footer {footer}, written {written[name]} rows")
    except BaseException:
        for part in parts.values():
            part.unlink(missing_ok=True)
        raise

    days = counts.days
    kept = days["rows"] - days["removed_s5a"]
    cpo_le0 = days["cpo_at_or_below_0"]
    all_days = range(0, N_DAYS)
    s5c_rows, s5c_of = _sum(cpo_le0, all_days), _sum(kept, all_days)
    study_ends = 100 * s5c_rows > S5C_PERCENT * s5c_of
    files: dict[str, Any] = {}
    if study_ends:
        for part in parts.values():
            part.unlink()
    else:
        for name, part in parts.items():
            part.replace(final[name])
            files[name] = {
                "path": str(final[name].relative_to(data_dir)),
                **footers[name],
                "bytes": final[name].stat().st_size,
                "sha256": sha256_file(final[name]),
            }
    last_day = int(np.flatnonzero(days["rows"]).max()) if days["rows"].any() else -1
    test_days = range(LAST_DEV_DAY + 1, LAST_TEST_DAY + 1)
    study_days = range(0, LAST_TEST_DAY + 1)
    return {
        "file": archive.name,
        "sha256": sha256,
        "commit": commit,
        "versions": versions,
        "columns_read": list(STUDY_COLUMNS),
        "float_columns": list(FLOAT_COLUMNS),
        "null_values": list(pacsv.ConvertOptions().null_values),
        "study_ends": study_ends,
        "s5a": {
            "rows_removed": _sum(days["removed_s5a"], all_days),
            "missing_values_by_column": counts.missing,
        },
        "s5b": {
            "days": [LAMBDA_DAYS.start, LAMBDA_DAYS.stop - 1],
            "lambda_rows": _sum(days["lambda_rows"], LAMBDA_DAYS),
            "delay_not_positive": _sum(days["lambda_delay_not_positive"], LAMBDA_DAYS),
            "delay_not_positive_conversion_0": _sum(
                days["lambda_delay_not_positive_conversion_0"], LAMBDA_DAYS
            ),
        },
        "s5c": {
            "limit_percent": S5C_PERCENT,
            "cpo_at_or_below_0": {
                "all_days": _share(s5c_rows, s5c_of),
                "days_0_to_28": _share(_sum(cpo_le0, study_days), _sum(kept, study_days)),
                "days_22_to_28": _share(_sum(cpo_le0, test_days), _sum(kept, test_days)),
            },
        },
        **{
            name: {
                "all_days": _sum(days[name], all_days),
                "days_0_to_28": _sum(days[name], study_days),
            }
            for name in ("cpo_below_0", "cost_below_0", "cost_at_or_below_minus_0.001")
        },
        "lc_without_click": {
            "all_days": _sum(days["lc_without_click"], all_days),
            "days_22_to_28": _sum(days["lc_without_click"], test_days),
        },
        "infinite_values_by_column": counts.infinite,
        "days_not_copied": {
            str(d): int(days["rows"][d]) for d in range(LAST_TEST_DAY + 1, last_day + 1)
        },
        "files": files,
        "days": [
            {"day": d, **{name: int(days[name][d]) for name in DAY_COUNTS}}
            for d in range(last_day + 1)
        ],
        "utc_start": utc_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "utc_end": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_seconds": round(time.monotonic() - start, 1),
        # Linux reports ru_maxrss in KiB.
        "peak_rss_bytes": getrusage(RUSAGE_SELF).ru_maxrss * 1024,
    }


def summary(record: dict[str, Any]) -> list[str]:
    s5a, s5b, s5c = record["s5a"], record["s5b"], record["s5c"]
    shares = s5c["cpo_at_or_below_0"]
    share = shares["all_days"]
    verdict = "the study ends" if record["study_ends"] else f"at most {S5C_PERCENT}%, pass"
    lines = [
        f"S5a: {s5a['rows_removed']:,} rows with a missing value removed",
        f"S5b: {s5b['delay_not_positive']:,} of {s5b['lambda_rows']:,} lambda rows on days "
        f"{s5b['days'][0]} to {s5b['days'][1]} with delay not positive, left out of the fit",
        f"S5c: {share['rows']:,} of {share['of']:,} rows with cpo <= 0 ({share['share']:.4%}); "
        + verdict,
        "S5c shares: "
        + "; ".join(
            f"{days.replace('_', ' ')} {s['share']:.4%}"
            for days, s in shares.items()
            if s["share"] is not None
        ),
        f"Rows with cpo < 0: {record['cpo_below_0']['all_days']:,}; with cost < 0: "
        f"{record['cost_below_0']['all_days']:,}; with cost <= -0.001: "
        f"{record['cost_at_or_below_minus_0.001']['all_days']:,} (all days)",
        f"Rows with lc = 1 and click = 0: {record['lc_without_click']['all_days']:,}",
        f"Days not copied: {record['days_not_copied']}",
    ]
    lines += [
        f"{f['path']}: {f['rows']:,} rows, {f['bytes']:,} bytes, SHA-256 {f['sha256']}"
        for name, f in record["files"].items()
    ]
    return lines
