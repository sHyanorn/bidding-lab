"""The ingest step of the pipeline: the rows table and the labels table of a role (D057, D073).

Reads the role's days of the source file in file order, encodes `x` with the frozen vocabularies
as `features.build` encodes, sets `y = click x lc` (METHODS 2), and writes the rows table of D057
and a labels table: `click` and each row's `U_A` weight (METHODS 8), normalised over the
attributed rows of every day of the files it is given (D025). Before it writes, rows, clicks,
`lc` and `y` per day must equal the count record; a difference stops it and no table is
written. Opens only the files it is given.
"""

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from bidding_lab import pacing, tables
from bidding_lab.anchor import Days, attributed_rows, checked_file, day_weights
from bidding_lab.checks import DEV_FILE, CountsMismatch
from bidding_lab.counts import SECONDS_PER_DAY, IntArray, last_click
from bidding_lab.data import ChecksumMismatch, sha256_file
from bidding_lab.features import FIELDS, TIME_COLUMN, encode, time_bucket
from bidding_lab.pipeline import Role
from bidding_lab.versions import check_versions

CHECKS = Path("records/checks.json")
VOCABULARY = Path("records/vocabulary.json")
ANCHOR_RESULTS = Path("results/anchor.json")
PLAN_RECORD = Path("records/plan.json")
READS = Path("records/reads.jsonl")
MAIN_RESULTS = Path("results/main.json")

LABELS: tables.Schema = (("click", "int8", ("n",)), ("ua_weight", "float64", ("n",)))
# Per day: the names of D073's counts in the validation record (records/vocabulary.json
# `day_counts`) and in R0's record (records/counts.json `days`).
COUNT_KEYS = {
    "validation": {"rows": "rows", "clicks": "clicks", "lc": "lc", "y": "y"},
    "test": {"rows": "rows", "clicks": "clicks", "lc": "lc", "y": "click_lc"},
}

FloatArray = npt.NDArray[np.float64]
Int8Array = npt.NDArray[np.int8]


@dataclass(frozen=True)
class Ingested:
    """The role's rows in file order."""

    x: IntArray
    timestamp: IntArray
    campaign: IntArray
    cost: FloatArray
    cpo: FloatArray
    click: Int8Array
    lc: Int8Array
    y: Int8Array
    ua_weight: FloatArray


def vocabulary_file(field: str) -> str:
    return f"vocabulary-{field}.npy"


def frozen_vocabularies(
    directory: Path, record: dict[str, Any]
) -> tuple[dict[str, IntArray], dict[str, str]]:
    """Each field's vocabulary and its file's SHA-256, after size and SHA-256 match the record
    `features` wrote (records/vocabulary.json `files`)."""
    vocabularies: dict[str, IntArray] = {}
    sha256: dict[str, str] = {}
    for field in FIELDS:
        name = vocabulary_file(field)
        sha256[field] = checked_file(directory / name, record["files"][name])
        vocabularies[field] = np.load(directory / name, allow_pickle=False)
    return vocabularies, sha256


def encode_rows(days: Days, first: int, last: int, vocabularies: dict[str, IntArray]) -> IntArray:
    """`x` int64 `[n, 11]` in `FIELDS` order, each field's index in its vocabulary (0 when the
    value is not in it), `time_bucket` from `time_since_last_click` (METHODS 4)."""
    n = days.count(first, last)
    x = np.empty((n, len(FIELDS)), dtype=np.int64)
    for j, field in enumerate(FIELDS):
        values = (
            time_bucket(days.column(TIME_COLUMN, first, last))
            if field == "time_bucket"
            else days.column(field, first, last)
        )
        x[:, j] = encode(values, vocabularies[field])
    return x


def ua_weights(days: Days, lam: float, day: IntArray, attribution: IntArray) -> FloatArray:
    """Each row's `U_A` weight: its normalised attribution weight at `lam` over the attributed
    rows of every day of `days`' files (D025), 0 on rows with `attribution = 0`."""
    attributed = attributed_rows(days)
    weights = attributed.weights(lam)
    out = np.zeros(day.size, dtype=np.float64)
    for d in np.unique(day).tolist():
        rows = day == d
        out[rows] = day_weights(attributed, weights, d, attribution[rows])
    return out


def ingested(
    days: Days, first: int, last: int, vocabularies: dict[str, IntArray], lam: float
) -> Ingested:
    def column(name: str) -> npt.NDArray[Any]:
        return days.column(name, first, last)

    timestamp = column("timestamp")
    click = column("click").astype(np.int8)
    attribution = column("attribution")
    lc = last_click(attribution, column("click_pos"), column("click_nb")).astype(np.int8)
    return Ingested(
        x=encode_rows(days, first, last, vocabularies),
        timestamp=timestamp,
        campaign=column("campaign"),
        cost=column("cost"),
        cpo=column("cpo"),
        click=click,
        lc=lc,
        y=click * lc,
        ua_weight=ua_weights(days, lam, timestamp // SECONDS_PER_DAY, attribution),
    )


def day_counts(rows: Ingested, first: int, last: int) -> list[dict[str, int]]:
    """Rows, clicks, `lc` and `y` on each day `first` to `last`."""
    day = rows.timestamp // SECONDS_PER_DAY
    found = []
    for d in range(first, last + 1):
        of_day = day == d
        found.append(
            {
                "day": d,
                "rows": int(of_day.sum()),
                "clicks": int(rows.click[of_day].sum()),
                "lc": int(rows.lc[of_day].sum()),
                "y": int(rows.y[of_day].sum()),
            }
        )
    return found


def check_counts(found: list[dict[str, int]], days: list[dict[str, Any]], role: str) -> None:
    """Stop when a day's rows, clicks, `lc` or `y` differ from the count record (D073)."""
    expected = {d["day"]: d for d in days}
    wrong = [
        f"day {c['day']} {k}: {c[k]}, recorded {expected[c['day']][name]}"
        if c["day"] in expected
        else f"day {c['day']}: not in the count record"
        for c in found
        for k, name in COUNT_KEYS[role].items()
        if c["day"] not in expected or c[k] != expected[c["day"]][name]
    ]
    if wrong:
        raise CountsMismatch("; ".join(dict.fromkeys(wrong)))


def ingest(
    role: Role,
    paths: list[Path],
    parquet_sha256: list[str],
    expected: list[dict[str, Any]],
    vocabularies: dict[str, IntArray],
    vocabulary_sha256: dict[str, str],
    lam: float,
    versions: dict[str, str],
    out_dir: Path,
) -> tuple[str, str]:
    """The role's rows from the files of `paths` (the last holds them), checked against the
    count record `expected`, written to `rows-<role>` and `labels-<role>` in `out_dir`. The
    files' days must be the role's normaliser days. Returns both headers' SHA-256."""
    files = Days(paths)
    if (files.first, files.last) != role.normaliser_days:
        raise ValueError(
            f"the files hold days {files.first} to {files.last}; the normaliser of the "
            f"{role.name} role sums over days {role.normaliser_days[0]} to "
            f"{role.normaliser_days[1]} (D025)"
        )
    first, last = role.days
    rows = ingested(files, first, last, vocabularies, lam)
    counts = day_counts(rows, first, last)
    check_counts(counts, expected, role.name)
    sources = {
        "source_sha256": parquet_sha256[-1],
        **{f"vocabulary-{f}_sha256": vocabulary_sha256[f] for f in FIELDS},
        "versions": versions,
    }
    rows_sha256 = pacing.write_rows(
        out_dir / f"rows-{role.name}",
        rows.x,
        rows.timestamp,
        rows.campaign,
        rows.cost,
        rows.cpo,
        rows.y,
        sources,
    )
    meta = {
        "rows": rows_sha256,
        "lambda": lam,
        "normaliser_days": list(role.normaliser_days),
        "parquet_sha256": parquet_sha256,
        "day_counts": [
            {"day": c["day"], "rows": c["rows"], "clicks": c["clicks"], "positives": c["y"]}
            for c in counts
        ],
        "versions": versions,
    }
    labels_sha256 = tables.write_table(
        out_dir / f"labels-{role.name}",
        "labels",
        [("click", rows.click), ("ua_weight", rows.ua_weight)],
        meta,
    )
    return rows_sha256, labels_sha256


def registered_lambda(path: Path) -> float:
    """λ of the registered fit of the anchor read (`results/anchor.json`)."""
    lam: float = json.loads(path.read_text(encoding="utf-8"))["lambda"]["registered"]["lambda"]
    return lam


def entry_open(repo: Path) -> bool:
    """HEAD is the commit of an R6 entry whose read has no results (D092): the last line of
    `records/reads.jsonl` is an R6 entry, added by HEAD, and `results/main.json` holds no
    results of it."""
    path = repo / READS
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    last = json.loads(lines[-1]) if lines else {}
    if last.get("read") != "R6":
        return False

    def git(*args: str) -> str:
        done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
        return done.stdout.strip()

    if git("log", "-1", "--format=%H", "--", str(READS)) != git("rev-parse", "HEAD"):
        return False
    results = repo / MAIN_RESULTS
    return not (results.exists() and json.loads(results.read_text("utf-8")).get("read") == last)


def check_like_m4(rows_dir: Path, m4_rows: Path, plan_record: Path) -> None:
    """D073: the validation rows table equals M4's (`records/plan.json` `rows_table_sha256`)
    column by column, by the SHA-256 each header lists."""
    m4_header, m4_sha256 = tables.read_header(m4_rows)
    recorded = json.loads(plan_record.read_text(encoding="utf-8"))["rows_table_sha256"]
    if m4_sha256 != recorded:
        raise ChecksumMismatch(
            f"{m4_rows}: header SHA-256 {m4_sha256}; {plan_record} has {recorded}"
        )

    def columns(header: dict[str, Any]) -> list[tuple[Any, ...]]:
        return [(c["name"], c["dtype"], c["shape"], c["sha256"]) for c in header["columns"]]

    differ = [
        a[0]
        for a, b in zip(columns(tables.read_header(rows_dir)[0]), columns(m4_header), strict=True)
        if a != b
    ]
    if differ:
        raise CountsMismatch(f"D073: columns {differ} of {rows_dir} differ from M4's {m4_rows}")


def run(
    repo: Path,
    role: Role,
    dev: Path,
    source: Path,
    source_sha256: str,
    vocabularies_dir: Path,
    counts: Path,
    out_dir: Path,
    m4_rows: Path | None = None,
) -> tuple[str, str]:
    """The step `ingest` of D074. Versions, then the file of days 0 to 21 against
    `records/checks.json`, the source against `source_sha256` and the vocabularies against
    `records/vocabulary.json`, all before any row is read. The validation role reads days 19 to
    21 of the file of days 0 to 21 and checks them against `records/vocabulary.json`'s
    `day_counts`; the test role reads the source's days 22 to 28, normalises `U_A` over both
    files and checks against the count record `counts` (R0's `records/counts.json` in R6)."""
    versions = check_versions()
    checks = json.loads((repo / CHECKS).read_text(encoding="utf-8"))
    paths = [dev]
    parquet = [checked_file(dev, checks["files"][DEV_FILE])]
    if role.name == "validation":
        if source != dev or source_sha256 != parquet[0]:
            raise ValueError(f"the validation role reads {dev} of SHA-256 {parquet[0]}")
    else:
        if source == dev:
            raise ValueError(f"the {role.name} role reads a file other than {dev}")
        found = sha256_file(source)
        if found != source_sha256:
            raise ChecksumMismatch(f"{source}: SHA-256 {found}; expected {source_sha256}")
        recorded = {e["sha256"] for name, e in checks["files"].items() if name != DEV_FILE}
        if found in recorded and not entry_open(repo):
            raise ValueError(
                f"{source} is the file of test days; it is read only after an R6 entry "
                "(PREREGISTRATION 4 and 12)"
            )
        paths.append(source)
        parquet.append(found)
    record = json.loads((repo / VOCABULARY).read_text(encoding="utf-8"))
    vocabularies, vocabulary_sha256 = frozen_vocabularies(vocabularies_dir, record)
    lam = registered_lambda(repo / ANCHOR_RESULTS)
    expected = (
        record["day_counts"]
        if role.name == "validation"
        else json.loads(counts.read_text(encoding="utf-8"))["days"]
    )
    found_tables = ingest(
        role,
        paths,
        parquet,
        expected,
        vocabularies,
        vocabulary_sha256,
        lam,
        versions,
        out_dir,
    )
    if role.name == "validation":
        if m4_rows is None:
            raise ValueError("the validation role checks its rows against M4's (D073)")
        try:
            check_like_m4(out_dir / f"rows-{role.name}", m4_rows, repo / PLAN_RECORD)
        except CountsMismatch, ChecksumMismatch:
            for name in ("rows", "labels"):
                shutil.rmtree(out_dir / f"{name}-{role.name}")
            raise
    return found_tables
