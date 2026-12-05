import gzip
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from bidding_lab import checks, cli, versions
from bidding_lab.checks import (
    DEV_FILE,
    FLOAT_COLUMNS,
    STUDY_COLUMNS,
    TEST_FILE,
    CountsMismatch,
    output_paths,
    run_checks,
)
from bidding_lab.counts import MalformedFile, count_days, write_counts
from bidding_lab.data import COLUMNS, FILE_NAME, ChecksumMismatch, sha256_file
from bidding_lab.synthetic import DEFAULTS, Row, random_rows, write_tsv_gz

DAY = 86_400
SHA = "ab" * 32
COMMIT = "c0" * 20
SRC = Path(__file__).resolve().parents[1] / "src" / "bidding_lab"


def row(t: int, **values: object) -> dict[str, object]:
    """A row on timestamp `t` with a positive cpo, so that S5c does not end the study."""
    return {"timestamp": t, "cpo": 1.0, **values}


def write_archive(tmp_path: Path, rows: Sequence[Row]) -> Path:
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    archive = data / FILE_NAME
    write_tsv_gz(archive, rows)
    return archive


def run(
    tmp_path: Path, rows: Sequence[Row], block_size: int = 1 << 24, r0: dict[str, Any] | None = None
) -> dict[str, Any]:
    archive = write_archive(tmp_path, rows)
    r0 = r0 or {"sha256": SHA, "days": count_days(archive)}
    return run_checks(archive, archive.parent, r0, SHA, {}, COMMIT, block_size)


def read(tmp_path: Path, name: str) -> dict[str, list[Any]]:
    table: dict[str, list[Any]] = pq.read_table(output_paths(tmp_path / "data")[name]).to_pydict()
    return table


def assert_no_output(data: Path) -> None:
    for path in output_paths(data).values():
        assert not path.exists()
        assert not path.with_name(path.name + ".part").exists()


def test_days_split_at_21_and_28(tmp_path: Path) -> None:
    times = [0, 22 * DAY - 1, 22 * DAY, 29 * DAY - 1, 29 * DAY, 30 * DAY + 5]
    record = run(tmp_path, [row(t) for t in times])
    assert read(tmp_path, DEV_FILE)["timestamp"] == [0, 22 * DAY - 1]
    assert read(tmp_path, TEST_FILE)["timestamp"] == [22 * DAY, 29 * DAY - 1]
    assert record["days_not_copied"] == {"29": 1, "30": 1}
    assert record["files"][DEV_FILE]["rows"] == 2
    assert record["files"][TEST_FILE]["rows"] == 2


def test_s5a_removes_and_counts_missing_values(tmp_path: Path) -> None:
    rows = [
        row(10, cat1=1),
        row(20, cat1=2, cat3=""),
        row(30, cat1=3, cost="NA"),
        row(40, cat1=4, cat3="", cost="NA"),
        # Not one of pyarrow's null strings, but parsed as NaN.
        row(50, cat1=5, cpo="NAN"),
        row(23 * DAY, cat1=6, time_since_last_click=""),
        row(23 * DAY + 1, cat1=7),
    ]
    record = run(tmp_path, rows)
    missing = {k: v for k, v in record["s5a"]["missing_values_by_column"].items() if v}
    assert missing == {"cat3": 2, "cost": 2, "cpo": 1, "time_since_last_click": 1}
    assert record["s5a"]["rows_removed"] == 5
    assert record["days"][0]["removed_s5a"] == 4
    assert record["days"][23]["removed_s5a"] == 1
    assert read(tmp_path, DEV_FILE)["cat1"] == [1]
    assert read(tmp_path, TEST_FILE)["cat1"] == [7]


def test_s5b_counts_lambda_rows_with_delay_not_positive_on_days_1_to_20(tmp_path: Path) -> None:
    def lambda_rows(day: int) -> list[dict[str, object]]:
        t = day * DAY + 100
        last = {"click_pos": 0, "click_nb": 1}
        return [
            row(t, conversion=1, conversion_timestamp=t, **last),  # x = 0
            row(t, conversion=0, conversion_timestamp=-1, **last),  # x = -1
            row(t, conversion=1, conversion_timestamp=t + 10, **last),  # x = 10
        ]

    rows = [r for d in (0, 1, 5, 20, 21) for r in lambda_rows(d)]
    rows += [
        row(5 * DAY, conversion=1, conversion_timestamp=5 * DAY - 5, click_pos=0, click_nb=1),
        # An earlier click (click_pos < click_nb - 1): not a lambda row.
        row(5 * DAY, conversion=1, conversion_timestamp=5 * DAY, click_pos=0, click_nb=2),
    ]
    s5b = run(tmp_path, rows)["s5b"]
    assert s5b == {
        "days": [1, 20],
        "lambda_rows": 10,
        "delay_not_positive": 7,
        "delay_not_positive_conversion_0": 3,
    }


def s5c_rows(n_not_positive: int) -> list[Row]:
    """90 rows on days 0 to 3 and 10 on day 29, all with cpo > 0 but the first
    `n_not_positive`, and one row with cpo < 0 that S5a removes."""
    rows: list[Row] = [
        *(row(i * 3_000) for i in range(90)),
        *(row(29 * DAY + i) for i in range(10)),
    ]
    rows[0] = row(0, cpo=0.0)
    for i in range(1, n_not_positive):
        rows[i] = row(i * 3_000, cpo=-1.0)
    rows.append(row(28 * DAY, cpo=-1.0, cost="NA"))
    return rows


def test_s5c_passes_at_exactly_6_percent_of_all_rows_kept(tmp_path: Path) -> None:
    record = run(tmp_path, s5c_rows(6))
    shares = record["s5c"]["cpo_at_or_below_0"]
    assert shares["all_days"] == {"rows": 6, "of": 100, "share": 0.06}
    assert shares["days_0_to_28"] == {"rows": 6, "of": 90, "share": 6 / 90}
    assert not record["study_ends"]
    assert record["files"][DEV_FILE]["rows"] == 90


def test_s5c_over_6_percent_ends_the_study_and_leaves_no_file(tmp_path: Path) -> None:
    record = run(tmp_path, s5c_rows(7))
    assert record["s5c"]["cpo_at_or_below_0"]["all_days"]["rows"] == 7
    assert record["study_ends"]
    assert record["files"] == {}
    assert_no_output(tmp_path / "data")


def test_negative_costs_are_counted_and_kept(tmp_path: Path) -> None:
    costs = [-0.5, -0.001, -0.0005, 0.0, 0.2]
    rows: list[Row] = [row(i, cost=c) for i, c in enumerate(costs)]
    rows += [row(10, cpo="inf"), row(29 * DAY, cost=-0.002), row(29 * DAY, cost=-0.0001)]
    record = run(tmp_path, rows)
    assert record["cost_below_0"] == {"all_days": 5, "days_0_to_28": 3}
    # cost <= -0.001: the Gamma shape 1000 c + 1 of the finite-β utility is 0 or less.
    assert record["cost_at_or_below_minus_0.001"] == {"all_days": 3, "days_0_to_28": 2}
    assert record["infinite_values_by_column"] == {"cost": 0, "cpo": 1, "time_since_last_click": 0}
    assert read(tmp_path, DEV_FILE)["cost"] == [*costs, 0.0]


def test_negative_cpo_is_counted_apart_from_s5c(tmp_path: Path) -> None:
    cpos = [-2.0, -1e-9, 0.0, 3.0]
    rows: list[Row] = [row(i, cpo=c) for i, c in enumerate(cpos)]
    rows += [row(29 * DAY, cpo=-1.0)] + [row(100 + i) for i in range(80)]
    record = run(tmp_path, rows)
    assert record["cpo_below_0"] == {"all_days": 3, "days_0_to_28": 2}
    assert record["s5c"]["cpo_at_or_below_0"]["all_days"]["rows"] == 4
    assert read(tmp_path, DEV_FILE)["cpo"][:4] == cpos


def test_lc_without_click_is_counted(tmp_path: Path) -> None:
    lc = {"conversion": 1, "attribution": 1, "click_pos": 0, "click_nb": 1}
    rows = [row(5, click=0, **lc), row(6, click=1, **lc), row(23 * DAY, click=0, **lc)]
    assert run(tmp_path, rows)["lc_without_click"] == {"all_days": 2, "days_22_to_28": 1}


def test_both_files_hold_every_value_in_file_order(tmp_path: Path) -> None:
    rows = random_rows(3_000, n_days=31, seed=3)
    # 4 KiB blocks: many batches and row groups.
    record = run(tmp_path, rows, block_size=1 << 12)
    for name, days in ((DEV_FILE, range(0, 22)), (TEST_FILE, range(22, 29))):
        table = read(tmp_path, name)
        assert list(table) == list(STUDY_COLUMNS)
        expected: list[dict[str, Any]] = [
            {**DEFAULTS, **r} for r in rows if int(r["timestamp"]) // DAY in days
        ]
        assert expected
        for column in STUDY_COLUMNS:
            kind = float if column in FLOAT_COLUMNS else int
            assert table[column] == [kind(r[column]) for r in expected], column
        assert record["files"][name]["row_groups"] > 1
        schema = pq.read_schema(output_paths(tmp_path / "data")[name])
        assert {str(schema.field(c).type) for c in FLOAT_COLUMNS} == {"double"}
    assert "uid" not in read(tmp_path, DEV_FILE)
    assert sum(record["days_not_copied"].values()) == sum(
        int(r["timestamp"]) // DAY >= 29 for r in rows
    )


def test_a_count_differing_from_r0_stops_and_leaves_no_file(tmp_path: Path) -> None:
    rows: list[Row] = [row(d * DAY) for d in range(5)]
    archive = write_archive(tmp_path, rows)
    days = count_days(archive)
    days[3]["rows"] += 1
    with pytest.raises(CountsMismatch, match="day 3: 1 rows read, 2 counted at R0"):
        run(tmp_path, rows, r0={"sha256": SHA, "days": days})
    assert_no_output(tmp_path / "data")
    with pytest.raises(CountsMismatch, match="SHA-256"):
        run(tmp_path, rows, r0={"sha256": "0" * 64, "days": count_days(archive)})
    assert_no_output(tmp_path / "data")


MARKER = "ROWCONTENTMARKER"


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("cat3", MARKER, "conversion error"),
        ("cost", MARKER, "conversion error"),
        ("cat9", MARKER + "\t" + MARKER, r"row 3 \(header is row 1\): 23 fields, expected 22"),
    ],
)
def test_a_malformed_value_stops_without_showing_it(
    tmp_path: Path, column: str, value: str, message: str
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    archive = data / FILE_NAME
    fields = ["0"] * len(COLUMNS)
    fields[COLUMNS.index(column)] = value
    with gzip.open(archive, "wt", encoding="utf-8", newline="") as f:
        f.write("\t".join(COLUMNS) + "\n")
        f.write("\t".join(["1"] * len(COLUMNS)) + "\n")
        f.write("\t".join(fields) + "\n")
    with pytest.raises(MalformedFile, match=message) as error:
        run_checks(archive, data, {"sha256": SHA, "days": []}, SHA, {}, COMMIT)
    assert MARKER not in str(error.value)
    assert_no_output(data)


def test_a_non_binary_click_stops(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="other than 0 and 1"):
        run(tmp_path, [row(5, click=2)], r0={"sha256": SHA, "days": []})
    assert_no_output(tmp_path / "data")


def test_kept_rows_left_unwritten_stop_and_leave_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selections = checks._selections

    def drop_day_21(day: Any) -> dict[str, Any]:
        selected = selections(day)
        selected[DEV_FILE] = selected[DEV_FILE] & (day != 21)
        return selected

    monkeypatch.setattr(checks, "_selections", drop_day_21)
    with pytest.raises(CountsMismatch, match="day 21: 0 rows written, 1 expected"):
        run(tmp_path, [row(0), row(21 * DAY + 5), row(22 * DAY)])
    assert_no_output(tmp_path / "data")


def test_the_test_file_is_out_of_the_data_directory_listing(tmp_path: Path) -> None:
    run(tmp_path, [row(0), row(22 * DAY)])
    data = tmp_path / "data"
    assert [p.name for p in data.glob("*.parquet")] == [DEV_FILE]
    assert output_paths(data)[TEST_FILE].parent != data


def test_only_checks_and_the_read_module_name_the_test_file() -> None:
    names = ("TEST_FILE", "TEST_DIR", "output_paths", TEST_FILE)
    naming = {
        p.name
        for p in SRC.glob("*.py")
        if any(name in p.read_text(encoding="utf-8") for name in names)
    }
    assert "checks.py" in naming
    assert naming <= {"checks.py", "reads.py"}


def test_no_go_file_names_the_test_file() -> None:
    root = SRC.parents[1]
    go_files = [
        p
        for d in root.iterdir()
        if d.is_dir() and not d.name.startswith(".")
        for p in d.rglob("*.go")
    ]
    assert go_files
    assert [p for p in go_files if TEST_FILE in p.read_text(encoding="utf-8")] == []


@pytest.fixture
def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A synthetic archive, its counts record, and its size and SHA-256 in place of the
    registered ones."""
    path = write_archive(tmp_path, [row(d * 17_000) for d in range(140)])
    monkeypatch.setattr(cli, "BYTES", path.stat().st_size)
    monkeypatch.setattr(cli, "SHA256", sha256_file(path))
    write_counts(path, tmp_path / "counts.json", sha256_file(path), {})
    return path


def run_cli(tmp_path: Path, archive: Path, commit: str = COMMIT) -> int:
    args = ["checks", "--data", str(archive.parent), "--counts", str(tmp_path / "counts.json")]
    return cli.main([*args, "--out", str(tmp_path / "checks.json"), "--commit", commit])


def test_checks_command_writes_the_record_and_both_files(
    archive: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_cli(tmp_path, archive) == 0
    # The three S5c shares, so that a split around 6% shows in the output.
    assert "S5c shares: all days 0.0000%; days 0 to 28 0.0000%; days 22 to 28" in (
        capsys.readouterr().out
    )
    record = json.loads((tmp_path / "checks.json").read_text(encoding="utf-8"))
    assert record["sha256"] == sha256_file(archive)
    assert record["commit"] == COMMIT
    assert record["versions"] == versions.installed_versions()
    for name in (DEV_FILE, TEST_FILE):
        assert record["files"][name]["sha256"] == sha256_file(output_paths(archive.parent)[name])
    assert sum(f["rows"] for f in record["files"].values()) == 140


def test_checks_command_exits_2_when_s5c_ends_the_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_archive(tmp_path, s5c_rows(7))
    monkeypatch.setattr(cli, "BYTES", path.stat().st_size)
    monkeypatch.setattr(cli, "SHA256", sha256_file(path))
    write_counts(path, tmp_path / "counts.json", sha256_file(path), {})
    assert run_cli(tmp_path, path) == 2
    assert json.loads((tmp_path / "checks.json").read_text(encoding="utf-8"))["study_ends"]
    assert_no_output(path.parent)


def no_read(*args: object, **kwargs: object) -> None:
    raise AssertionError("the archive was read")


@pytest.mark.parametrize(
    ("module", "name", "value", "error"),
    [
        (cli, "SHA256", "0" * 64, ChecksumMismatch),
        (cli, "BYTES", 1, ChecksumMismatch),
        (versions, "PYTHON", "3.0.0", versions.VersionMismatch),
    ],
)
def test_checks_command_refuses_another_file_or_version_before_reading(
    archive: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    module: object,
    name: str,
    value: object,
    error: type[Exception],
) -> None:
    monkeypatch.setattr(module, name, value)
    monkeypatch.setattr(checks, "read_batches", no_read)
    with pytest.raises(error):
        run_cli(tmp_path, archive)
    assert not (tmp_path / "checks.json").exists()
    assert_no_output(archive.parent)


@pytest.mark.parametrize("name", [DEV_FILE, TEST_FILE])
def test_checks_command_refuses_when_a_file_exists(
    archive: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    path = output_paths(archive.parent)[name]
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"kept")
    monkeypatch.setattr(checks, "read_batches", no_read)
    with pytest.raises(FileExistsError, match=name):
        run_cli(tmp_path, archive)
    assert path.read_bytes() == b"kept"
    assert not (tmp_path / "checks.json").exists()


def test_checks_command_refuses_a_malformed_commit(archive: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="40 lowercase hex"):
        run_cli(tmp_path, archive, commit="HEAD")
