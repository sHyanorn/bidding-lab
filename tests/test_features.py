import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bidding_lab import cli, features
from bidding_lab.anchor import Days
from bidding_lab.checks import DEV_FILE, CountsMismatch, run_checks
from bidding_lab.counts import count_days, last_click
from bidding_lab.data import FILE_NAME, ChecksumMismatch, sha256_file
from bidding_lab.features import (
    FIELDS,
    build,
    build_vocabulary,
    encode,
    table_sizes,
    time_bucket,
)
from bidding_lab.models import check_indices
from bidding_lab.synthetic import DEFAULTS, random_rows, write_tsv_gz

DAY = 86_400
SHA = "ab" * 32
COMMIT = "c0" * 20
ONLY_VALIDATION = 777


def exact_bucket(t: float) -> int:
    """METHODS 4 in Python integers: floor(log2(1 + t)) is the bit length of 1 + floor(t),
    minus 1."""
    if t < 0:
        return 0
    return 1 + min((math.floor(t) + 1).bit_length() - 1, 22)


def test_time_bucket_follows_methods_4_at_the_edges() -> None:
    t = [-1, -0.5, 0, 0.5, 1, 2, 3, 2**22 - 2, 2**22 - 1, 2**23, 1e12]
    by_log2 = [0 if v < 0 else 1 + min(math.floor(math.log2(1 + v)), 22) for v in t]
    assert by_log2 == [0, 0, 1, 1, 2, 2, 3, 22, 23, 23, 23]
    assert time_bucket(np.array(t, dtype=np.float64)).tolist() == by_log2


def test_time_bucket_is_exact_just_below_a_power_of_2() -> None:
    # 1 + t is exact and just below 2^k, where a rounded log2 gives k.
    t = [7 - 2.0**-50, 2**10 - 1 - 2.0**-43, 2**22 - 1 - 2.0**-30, 2**22 - 2.0**-30]
    assert [exact_bucket(v) for v in t] == [3, 10, 22, 23]
    assert time_bucket(np.array(t)).tolist() == [exact_bucket(v) for v in t]


def test_time_bucket_refuses_nan() -> None:
    with pytest.raises(ValueError, match="NaN"):
        time_bucket(np.array([1.0, np.nan]))


def ints(*values: int) -> Any:
    return np.array(values, dtype=np.int64)


def test_a_value_needs_10_training_rows() -> None:
    assert build_vocabulary(ints(*[5] * 9, *[7] * 10)).tolist() == [7]


def test_the_cap_keeps_the_smaller_value_at_a_tie() -> None:
    values = ints(*[3] * 12, *[9] * 11, *[4] * 11)
    assert build_vocabulary(values, max_values=2).tolist() == [3, 4]


def test_indices_count_from_1_by_count_then_value_and_others_map_to_0() -> None:
    vocabulary = build_vocabulary(ints(*[30] * 15, *[10] * 20, *[20] * 15, *[40] * 9))
    assert vocabulary.tolist() == [10, 20, 30]
    assert encode(ints(10, 20, 30, 40, 99, -1), vocabulary).tolist() == [1, 2, 3, 0, 0, 0]
    assert encode(ints(10, 20), ints()).tolist() == [0, 0]


def test_encode_equals_a_dict_lookup() -> None:
    rng = np.random.default_rng(0)
    vocabulary = rng.permutation(np.unique(rng.integers(-(10**12), 10**12, 6_000)))[:5_000]
    values = np.where(
        rng.random(50_000) < 0.7,
        rng.choice(vocabulary, 50_000),
        rng.integers(-(10**12), 10**12, 50_000),
    )
    lookup = {int(v): i + 1 for i, v in enumerate(vocabulary)}
    found = encode(values, vocabulary)
    assert found.dtype == np.int32
    assert found.tolist() == [lookup.get(int(v), 0) for v in values]


# The command, on the files of R2 written from a synthetic archive.


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Days 0 to 21 and one test day; `cat1` = 777 on 10 rows of day 19 and no other day."""
    root = tmp_path_factory.mktemp("features")
    data = root / "data"
    data.mkdir()
    rows: list[dict[str, Any]] = [*random_rows(4_000, n_days=23, seed=3)]
    rows += [
        {"timestamp": 19 * DAY + 60 * i, "cpo": 1.0, "cat1": ONLY_VALIDATION} for i in range(10)
    ]
    rows.sort(key=lambda r: int(r["timestamp"]))
    archive = data / FILE_NAME
    write_tsv_gz(archive, rows)
    r0 = {"sha256": SHA, "days": count_days(archive)}
    checks = run_checks(archive, data, r0, SHA, {}, COMMIT)
    (root / "checks.json").write_text(json.dumps(checks), encoding="utf-8")
    (root / "counts.json").write_text(json.dumps(r0), encoding="utf-8")
    kept = [{**DEFAULTS, **r} for r in rows if int(r["timestamp"]) < 22 * DAY]
    return {"root": root, "data": data, "r0": r0, "rows": kept}


@pytest.fixture(scope="module")
def encoded(synthetic: dict[str, Any]) -> features.Encoded:
    return build(Days([synthetic["data"] / DEV_FILE]), synthetic["r0"])


def column(rows: list[dict[str, Any]], name: str) -> Any:
    return np.array([r[name] for r in rows])


def test_vocabularies_come_from_training_days_only(
    synthetic: dict[str, Any], encoded: features.Encoded
) -> None:
    cat1 = column(synthetic["rows"], "cat1")
    assert (cat1 == ONLY_VALIDATION).sum() == 10
    assert ONLY_VALIDATION not in encoded.vocabularies["cat1"]
    assert (encoded.x[cat1 == ONLY_VALIDATION, FIELDS.index("cat1")] == 0).all()


def test_arrays_hold_every_row_of_days_0_to_21_in_file_order(
    synthetic: dict[str, Any], encoded: features.Encoded
) -> None:
    rows = synthetic["rows"]
    lc = last_click(*(column(rows, c) for c in ("attribution", "click_pos", "click_nb")))
    assert encoded.day.tolist() == (column(rows, "timestamp") // DAY).tolist()
    assert encoded.click.tolist() == column(rows, "click").tolist()
    assert encoded.lc.tolist() == lc.tolist()
    assert encoded.y.tolist() == (column(rows, "click") * lc).tolist()
    assert encoded.x.shape == (len(rows), 11)
    for j, field in enumerate(FIELDS):
        raw = column(rows, "time_since_last_click" if field == "time_bucket" else field)
        values = time_bucket(raw.astype(np.float64)) if field == "time_bucket" else raw
        lookup = {int(v): i + 1 for i, v in enumerate(encoded.vocabularies[field])}
        assert encoded.x[:, j].tolist() == [lookup.get(int(v), 0) for v in values]


def test_table_sizes_admit_every_index_and_one_less_is_refused(
    encoded: features.Encoded,
) -> None:
    sizes = table_sizes(encoded.vocabularies)
    assert sizes == [encoded.vocabularies[f].size + 1 for f in FIELDS]
    check_indices(encoded.x, sizes)
    for j in range(len(FIELDS)):
        short = [s - (i == j) for i, s in enumerate(sizes)]
        with pytest.raises(IndexError, match=f"field {j}:"):
            check_indices(encoded.x, short)


@pytest.fixture
def same_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(features, "check_versions", lambda: {"python": "test"})


def run_features(synthetic: dict[str, Any], out: Path, arrays: Path, **paths: Path) -> None:
    root: Path = synthetic["root"]
    features.features(
        synthetic["data"],
        paths.get("checks", root / "checks.json"),
        paths.get("counts", root / "counts.json"),
        out,
        arrays,
        COMMIT,
    )


@pytest.mark.usefixtures("same_versions")
def test_the_record_holds_aggregates_and_the_files_hashes(
    synthetic: dict[str, Any], tmp_path: Path
) -> None:
    run_features(synthetic, tmp_path / "vocabulary.json", tmp_path / "arrays")
    record = json.loads((tmp_path / "vocabulary.json").read_text(encoding="utf-8"))
    rows = synthetic["rows"]
    training = [r for r in rows if r["timestamp"] < 19 * DAY]
    lc = last_click(*(column(training, c) for c in ("attribution", "click_pos", "click_nb")))
    positives = int((column(training, "click") * lc).sum())
    assert record["y_bar"] == {
        "value": positives / len(training),
        "positives": positives,
        "rows": len(training),
    }
    r0 = {d["day"]: d for d in synthetic["r0"]["days"]}
    assert [(d["rows"], d["clicks"], d["lc"], d["y"]) for d in record["day_counts"]] == [
        (r0[d]["rows"], r0[d]["clicks"], r0[d]["lc"], r0[d]["click_lc"]) for d in range(22)
    ]
    assert record["field_order"] == list(FIELDS)
    cat1 = record["fields"]["cat1"]
    assert cat1["rows_to_0_validation"] >= 10
    assert cat1["kept"] == cat1["at_least_min_rows"] <= cat1["distinct_training"]
    assert record["table_sizes"] == [record["fields"][f]["kept"] + 1 for f in FIELDS]
    assert record["table_rows"] == sum(record["table_sizes"])
    assert sorted(record["files"]) == sorted(
        [
            *(f"vocabulary-{f}.npy" for f in FIELDS),
            "x.npy",
            "day.npy",
            "click.npy",
            "lc.npy",
            "y.npy",
        ]
    )
    for name, entry in record["files"].items():
        path = tmp_path / "arrays" / name
        assert (entry["bytes"], entry["sha256"]) == (path.stat().st_size, sha256_file(path))
    x = np.load(tmp_path / "arrays" / "x.npy")
    assert x.dtype == np.int32 and x.shape == (len(rows), 11)
    assert record["file"] == DEV_FILE and record["commit"] == COMMIT


@pytest.mark.usefixtures("same_versions")
def test_two_runs_write_equal_bytes(synthetic: dict[str, Any], tmp_path: Path) -> None:
    for run in ("a", "b"):
        run_features(synthetic, tmp_path / f"{run}.json", tmp_path / run)
    first, second = (
        json.loads((tmp_path / f"{run}.json").read_text(encoding="utf-8")) for run in ("a", "b")
    )
    assert first["files"] == second["files"]
    for name in first["files"]:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


@pytest.mark.usefixtures("same_versions")
def test_a_count_off_by_one_row_stops_the_command_before_any_file(
    synthetic: dict[str, Any], tmp_path: Path
) -> None:
    r0 = json.loads(json.dumps(synthetic["r0"]))
    r0["days"][3]["rows"] += 1
    counts = tmp_path / "counts.json"
    counts.write_text(json.dumps(r0), encoding="utf-8")
    with pytest.raises(CountsMismatch, match="day 3 rows"):
        run_features(synthetic, tmp_path / "vocabulary.json", tmp_path / "arrays", counts=counts)
    assert not (tmp_path / "vocabulary.json").exists()
    assert not (tmp_path / "arrays").exists()


@pytest.mark.usefixtures("same_versions")
def test_the_command_refuses_a_file_other_than_r2s_before_reading(
    synthetic: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checks = json.loads((synthetic["root"] / "checks.json").read_text(encoding="utf-8"))
    checks["files"][DEV_FILE]["sha256"] = "0" * 64
    path = tmp_path / "checks.json"
    path.write_text(json.dumps(checks), encoding="utf-8")
    monkeypatch.setattr(features, "Days", None)
    with pytest.raises(ChecksumMismatch):
        run_features(synthetic, tmp_path / "vocabulary.json", tmp_path / "arrays", checks=path)


def test_features_command(
    synthetic: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(features, "check_versions", lambda: {"python": "test"})
    root: Path = synthetic["root"]
    args = ["features", "--data", str(synthetic["data"]), "--checks", str(root / "checks.json")]
    args += ["--counts", str(root / "counts.json"), "--out", str(tmp_path / "v.json")]
    assert cli.main([*args, "--commit", COMMIT, "--threads", "2"]) == 0
    assert (synthetic["data"] / "features" / "x.npy").exists()
    assert json.loads((tmp_path / "v.json").read_text(encoding="utf-8"))["commit"] == COMMIT
    with pytest.raises(ValueError, match="commit"):
        cli.main([*args, "--commit", "abc"])
