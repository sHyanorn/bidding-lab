"""The ingest step: the rows and labels tables of either role (D057, D073, D086)."""

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from bidding_lab import anchor, features, ingest, pacing, synthetic, tables
from bidding_lab.anchor import Days
from bidding_lab.attribution import bid_factor
from bidding_lab.checks import DEV_FILE, CountsMismatch
from bidding_lab.data import ChecksumMismatch, sha256_file
from bidding_lab.features import FIELDS, encode
from bidding_lab.pipeline import TEST, VALIDATION
from bidding_lab.synthetic import DEFAULTS

DAY = 86_400
COMMIT = "c0" * 20
OUTSIDE = 777  # a cat1 value of test day 23 only
EDGE = 888  # cat2 of the rows at the bucket edges
ENTRY_OPEN = ingest.entry_open  # the autouse fixture replaces it; its own test uses this
# time_since_last_click at METHODS 4's edges; 1 - 2^-53 rounds 1 + t up to 2.
EDGES = [-1.0, 0.0, 1 - 2**-53, 1.0, 2.0, 3.0, *(2.0**k - 1 for k in range(3, 25)), 2.0**22, 2**23]


def exact_bucket(t: float) -> int:
    return 0 if t < 0 else 1 + min((1 + math.floor(t)).bit_length() - 1, 22)


def edge_rows() -> list[dict[str, Any]]:
    """Ten training rows for each bucket 1 to 23, so every bucket has an index; the edges and
    a cat1 value outside the vocabulary on test day 23; one conversion attributed on days 21
    and 22, so the normaliser of the main read spans both files."""
    rows: list[dict[str, Any]] = []
    for k in range(23):
        t = 0 if k == 0 else 2**k - 1
        rows += [
            {"timestamp": 5 * DAY + 60 * (k * 10 + i), "time_since_last_click": t, "click": 1}
            for i in range(10)
        ]
    rows += [
        {"timestamp": 23 * DAY + 600 + i, "time_since_last_click": t, "click": 1, "cat2": EDGE}
        for i, t in enumerate(EDGES)
    ]
    rows += [{"timestamp": 23 * DAY + 900 + i, "cat1": OUTSIDE} for i in range(10)]
    spanning = {"conversion": 1, "conversion_id": 10**9, "attribution": 1, "click": 1}
    rows += [
        {**spanning, "timestamp": 22 * DAY - 50, "click_pos": 0, "click_nb": 2}
        | {"time_since_last_click": 4000},
        {**spanning, "timestamp": 22 * DAY + 50, "click_pos": 1, "click_nb": 2}
        | {"time_since_last_click": 100},
    ]
    return rows


@pytest.fixture(scope="module")
def study(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("ingest")
    rows: list[dict[str, Any]] = [*synthetic.linked_rows(8_000, 30, seed=5), *edge_rows()]
    rows.sort(key=lambda r: int(r["timestamp"]))
    patch = pytest.MonkeyPatch()
    patch.setattr(features, "check_versions", lambda: {"python": "test"})
    patch.setattr(pacing, "check_versions", lambda: {"python": "test"})
    data, repo = synthetic.study_data(root, rows, {"python": "test"}, COMMIT)
    m4 = data / pacing.M4_DIR / pacing.ROWS_TABLE
    records = repo / "records"
    pacing.validation_rows(
        data, records / "checks.json", records / "vocabulary.json", data / "features", m4
    )
    anchor.write_json(records / "plan.json", {"rows_table_sha256": tables.read_header(m4)[1]})
    patch.undo()
    kept = [{**DEFAULTS, **r} for r in rows if int(r["timestamp"]) < 29 * DAY]
    return {"root": root, "data": data, "repo": repo, "rows": kept}


@pytest.fixture(autouse=True)
def same_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    """The registered versions, and an open R6 entry, whose gate has a test of its own."""
    for module in (ingest, pacing):
        monkeypatch.setattr(module, "check_versions", lambda: {"python": "test"})
    monkeypatch.setattr(ingest, "entry_open", lambda repo: True)


def held_out(study: dict[str, Any]) -> Path:
    paths: list[Path] = list((study["data"] / "test").glob("*.parquet"))
    (path,) = paths
    return path


def run(study: dict[str, Any], role: Any, out: Path, **change: Any) -> tuple[str, str]:
    data: Path = study["data"]
    source = data / DEV_FILE if role is VALIDATION else held_out(study)
    values: dict[str, Any] = {
        "repo": study["repo"],
        "role": role,
        "dev": data / DEV_FILE,
        "source": source,
        "source_sha256": sha256_file(source),
        "vocabularies_dir": data / "features",
        "counts": study["repo"] / "records" / "counts.json",
        "out_dir": out,
        "m4_rows": data / pacing.M4_DIR / pacing.ROWS_TABLE if role is VALIDATION else None,
    }
    return ingest.run(**(values | change))


def read_rows(directory: Path) -> tables.Table:
    return tables.read_table(directory, "rows", tables.ROWS)


def read_labels(directory: Path) -> tables.Table:
    return tables.read_table(directory, "labels", ingest.LABELS)


def column(study: dict[str, Any], name: str, first: int, last: int) -> npt.NDArray[Any]:
    rows = [r for r in study["rows"] if first <= int(r["timestamp"]) // DAY <= last]
    return np.array([r[name] for r in rows])


@pytest.fixture(scope="module")
def validation(study: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("validation")
    patch = pytest.MonkeyPatch()
    patch.setattr(ingest, "check_versions", lambda: {"python": "test"})
    run(study, VALIDATION, out)
    patch.undo()
    return out


@pytest.fixture(scope="module")
def main_role(study: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("test-role")
    patch = pytest.MonkeyPatch()
    patch.setattr(ingest, "check_versions", lambda: {"python": "test"})
    patch.setattr(ingest, "entry_open", lambda repo: True)
    run(study, TEST, out)
    patch.undo()
    return out


def m4_rows(study: dict[str, Any], out: Path) -> tables.Table:
    repo, data = study["repo"], study["data"]
    pacing.validation_rows(
        data,
        repo / "records" / "checks.json",
        repo / "records" / "vocabulary.json",
        data / "features",
        out,
    )
    return read_rows(out)


def test_validation_rows_equal_the_rows_command_column_by_column(
    study: dict[str, Any], validation: Path, tmp_path: Path
) -> None:
    found, m4 = read_rows(validation / "rows-validation"), m4_rows(study, tmp_path / "m4")
    for name, _, _ in tables.ROWS:
        assert np.array_equal(found.columns[name], m4.columns[name]), name
        assert found.columns[name].dtype == m4.columns[name].dtype
    assert found.meta["days"] == m4.meta["days"] == [19, 20, 21]
    assert found.sha256 != m4.sha256  # the meta names the vocabularies, not the arrays
    assert "x_sha256" not in found.meta


def test_an_index_from_0_fails_the_known_answer(
    study: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def from_0(values: npt.NDArray[np.int64], vocabulary: npt.NDArray[np.int64]) -> Any:
        return np.maximum(encode(values, vocabulary) - 1, 0)

    monkeypatch.setattr(ingest, "encode", from_0)
    out = tmp_path / "broken"
    out.mkdir()
    with pytest.raises(CountsMismatch, match=r"D073: columns \['x'\]"):
        run(study, VALIDATION, out)
    assert list(out.iterdir()) == []


def test_the_rows_meta_names_the_source_and_the_vocabularies(
    study: dict[str, Any], main_role: Path
) -> None:
    meta = read_rows(main_role / "rows-test").meta
    assert meta["source_sha256"] == sha256_file(held_out(study))
    record = json.loads((study["repo"] / "records" / "vocabulary.json").read_text("utf-8"))
    for field in FIELDS:
        name = f"vocabulary-{field}"
        assert meta[f"{name}_sha256"] == record["files"][f"{name}.npy"]["sha256"]
    assert meta["days"] == list(range(22, 29)) and meta["versions"] == {"python": "test"}


def test_a_value_outside_the_vocabulary_encodes_to_0(
    study: dict[str, Any], main_role: Path
) -> None:
    x = read_rows(main_role / "rows-test").columns["x"]
    outside = column(study, "cat1", 22, 28) == OUTSIDE
    assert outside.sum() == 10
    assert (x[outside, FIELDS.index("cat1")] == 0).all()
    assert (x[~outside, FIELDS.index("cat1")] > 0).any()


def bucket_index(study: dict[str, Any], main_role: Path) -> tuple[Any, Any]:
    x = read_rows(main_role / "rows-test").columns["x"]
    t = column(study, "time_since_last_click", 22, 28).astype(np.float64)
    edges = column(study, "cat2", 22, 28) == EDGE
    vocabulary = np.load(study["data"] / "features" / "vocabulary-time_bucket.npy")
    expected = encode(np.array([exact_bucket(v) for v in t[edges]]), vocabulary)
    return x[edges, FIELDS.index("time_bucket")], expected


def test_time_buckets_at_the_edges(study: dict[str, Any], main_role: Path) -> None:
    found, expected = bucket_index(study, main_role)
    assert found.size == len(EDGES) and (expected > 0).all()
    assert found.tolist() == expected.tolist()
    vocabulary = np.load(study["data"] / "features" / "vocabulary-time_bucket.npy")
    assert sorted(vocabulary.tolist()) == list(range(24))


def test_a_float_log2_bucket_fails_at_the_edges(
    study: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def by_log2(t: npt.NDArray[np.float64]) -> Any:
        return np.where(
            t < 0, 0, 1 + np.minimum(np.floor(np.log2(np.maximum(1 + t, 1))), 22)
        ).astype(np.int64)

    monkeypatch.setattr(ingest, "time_bucket", by_log2)
    run(study, TEST, tmp_path)
    found, expected = bucket_index(study, tmp_path)
    assert found.tolist() != expected.tolist()


def test_labels_hold_click_and_y_is_click_times_lc(study: dict[str, Any], main_role: Path) -> None:
    labels = read_labels(main_role / "labels-test")
    y = read_rows(main_role / "rows-test").columns["y"]
    click = column(study, "click", 22, 28)
    lc = column(study, "attribution", 22, 28) * (
        column(study, "click_pos", 22, 28) == column(study, "click_nb", 22, 28) - 1
    )
    assert labels.columns["click"].tolist() == click.tolist()
    assert y.tolist() == (click * lc).tolist() and y.sum() > 0
    assert (y <= labels.columns["click"]).all()


def test_y_from_attribution_stops_at_the_counts(
    study: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ingest, "last_click", lambda a, p, n: a)
    with pytest.raises(CountsMismatch, match=r"day 2\d lc"):
        run(study, TEST, tmp_path)
    assert list(tmp_path.iterdir()) == []


def expected_weights(study: dict[str, Any], lam: float) -> npt.NDArray[np.float64]:
    """Each attributed row's bid factor over the sum of its conversion's, over days 0 to 28."""
    a = column(study, "attribution", 0, 28) == 1
    ids = column(study, "conversion_id", 0, 28)[a]
    bf = bid_factor(column(study, "time_since_last_click", 0, 28)[a].astype(np.float64), lam)
    sums = {i: bf[ids == i].sum() for i in np.unique(ids).tolist()}
    weights = np.zeros(a.size)
    weights[a] = [b / sums[i] for b, i in zip(bf.tolist(), ids.tolist(), strict=True)]
    day = column(study, "timestamp", 0, 28) // DAY
    out: npt.NDArray[np.float64] = weights[day >= 22]
    return out


def test_ua_weights_normalise_over_both_files(study: dict[str, Any], main_role: Path) -> None:
    labels = read_labels(main_role / "labels-test")
    w = labels.columns["ua_weight"]
    np.testing.assert_allclose(w, expected_weights(study, synthetic.SYNTHETIC_LAMBDA), rtol=1e-12)
    # The same as the anchor read's weights of each test day (D025).
    files = Days([study["data"] / DEV_FILE, held_out(study)])
    attributed = anchor.attributed_rows(files)
    weights = attributed.weights(synthetic.SYNTHETIC_LAMBDA)
    attribution = column(study, "attribution", 22, 28)
    day = column(study, "timestamp", 22, 28) // DAY
    by_day = [
        anchor.day_weights(attributed, weights, d, attribution[day == d]) for d in range(22, 29)
    ]
    assert w.tolist() == np.concatenate(by_day).tolist()
    spanning = column(study, "conversion_id", 22, 28) == 10**9
    assert 0 < w[spanning].sum() < 1  # its other row is on day 21, in the other file
    assert labels.meta["normaliser_days"] == [0, 28]
    assert labels.meta["lambda"] == synthetic.SYNTHETIC_LAMBDA
    assert labels.meta["rows"] == read_rows(main_role / "rows-test").sha256
    assert labels.meta["parquet_sha256"] == [
        sha256_file(study["data"] / DEV_FILE),
        sha256_file(held_out(study)),
    ]


def test_a_normaliser_over_test_days_only_fails(
    study: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def test_days_only(files: Days) -> anchor.Attributed:
        found = anchor.attributed_rows(files)
        keep = found.day >= 22
        return anchor.Attributed(
            found.day[keep], found.conversion_id[keep], found.time_since_last_click[keep]
        )

    def weights_with(files: Days, lam: float, day: Any, attribution: Any) -> Any:
        found = test_days_only(files)
        w = found.weights(lam)
        out = np.zeros(day.size)
        for d in range(22, 29):
            out[day == d] = anchor.day_weights(found, w, d, attribution[day == d])
        return out

    monkeypatch.setattr(ingest, "ua_weights", weights_with)
    run(study, TEST, tmp_path)
    w = read_labels(tmp_path / "labels-test").columns["ua_weight"]
    expected = expected_weights(study, synthetic.SYNTHETIC_LAMBDA)
    assert not np.allclose(w, expected, rtol=1e-12)


def test_validation_labels_normalise_over_days_0_to_21(
    study: dict[str, Any], validation: Path
) -> None:
    labels = read_labels(validation / "labels-validation")
    assert labels.meta["normaliser_days"] == [0, 21]
    spanning = column(study, "conversion_id", 19, 21) == 10**9
    assert labels.columns["ua_weight"][spanning].tolist() == [1.0]
    counts = labels.meta["day_counts"]
    assert [c["day"] for c in counts] == [19, 20, 21]
    record = json.loads((study["repo"] / "records" / "vocabulary.json").read_text("utf-8"))
    by_day = {d["day"]: d for d in record["day_counts"]}
    assert [(c["rows"], c["clicks"], c["positives"]) for c in counts] == [
        (by_day[d]["rows"], by_day[d]["clicks"], by_day[d]["y"]) for d in (19, 20, 21)
    ]


def test_a_test_day_count_differing_stops_before_any_table(
    study: dict[str, Any], tmp_path: Path
) -> None:
    record = json.loads((study["repo"] / "records" / "counts.json").read_text("utf-8"))
    record["days"][24]["clicks"] += 1
    counts = tmp_path / "counts.json"
    counts.write_text(json.dumps(record), encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(CountsMismatch, match="day 24 clicks"):
        run(study, TEST, out, counts=counts)
    assert list(out.iterdir()) == []


def test_another_source_is_refused_before_any_row_is_read(
    study: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ingest, "Days", None)
    with pytest.raises(ChecksumMismatch):
        run(study, TEST, tmp_path, source_sha256="0" * 64)
    with pytest.raises(ValueError, match="validation role reads"):
        run(study, VALIDATION, tmp_path, source=held_out(study))
    with pytest.raises(ValueError, match="other than"):
        run(study, TEST, tmp_path, source=study["data"] / DEV_FILE)
    assert list(tmp_path.iterdir()) == []


def test_a_test_role_without_the_dev_file_is_refused(study: dict[str, Any], tmp_path: Path) -> None:
    record = json.loads((study["repo"] / "records" / "vocabulary.json").read_text("utf-8"))
    vocabularies, sha256 = ingest.frozen_vocabularies(study["data"] / "features", record)
    path = held_out(study)
    with pytest.raises(ValueError, match="normaliser"):
        ingest.ingest(
            TEST, [path], [sha256_file(path)], [], vocabularies, sha256, 1e-5, {}, tmp_path
        )


def test_the_rehearsal_source_is_ingested_with_its_own_counts(
    study: dict[str, Any], tmp_path: Path
) -> None:
    source = tmp_path / "rehearsal.parquet"
    days = synthetic.rehearsal_source(study["data"] / "features", source, rows=6_000)
    counts = tmp_path / "counts.json"
    counts.write_text(json.dumps({"days": days}), encoding="utf-8")
    assert [d["day"] for d in days] == list(range(22, 29))
    assert sum(d["rows"] for d in days) == 6_000 and all(d["click_lc"] > 0 for d in days)
    run(study, TEST, tmp_path, source=source, source_sha256=sha256_file(source), counts=counts)
    x = read_rows(tmp_path / "rows-test").columns["x"]
    assert (x > 0).all()  # every value inside its vocabulary
    labels = read_labels(tmp_path / "labels-test")
    assert labels.meta["normaliser_days"] == [0, 28] and labels.columns["ua_weight"].sum() > 0


def test_the_test_file_is_read_only_after_an_r6_entry(
    study: dict[str, Any], tmp_path: Path
) -> None:
    """D092: the test role refuses the file of test days of `records/checks.json` unless HEAD is
    the commit of an R6 entry without results."""
    repo = tmp_path / "repo"
    shutil.copytree(study["repo"], repo)

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.name", "Synthetic")
    git("config", "user.email", "synthetic")
    git("add", "-A")
    git("commit", "-q", "-m", "records")
    assert ENTRY_OPEN(repo) is False
    reads = repo / "records" / "reads.jsonl"
    entry = {"read": "R6", "utc": "2026-12-06T00:00:00Z"}
    reads.write_text(json.dumps(entry) + "\n", encoding="utf-8")
    assert ENTRY_OPEN(repo) is False  # not committed
    git("add", "-A")
    git("commit", "-q", "-m", "entry")
    assert ENTRY_OPEN(repo) is True
    anchor.write_json(repo / "results" / "main.json", {"read": entry})
    git("add", "-A")
    git("commit", "-q", "-m", "results")
    assert ENTRY_OPEN(repo) is False


def test_the_test_role_refuses_the_test_file_without_an_entry(
    study: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ingest, "entry_open", lambda repo: False)
    with pytest.raises(ValueError, match="only after an R6 entry"):
        run(study, TEST, tmp_path)
    assert list(tmp_path.iterdir()) == []
