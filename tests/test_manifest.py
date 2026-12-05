"""The manifest of the frozen set and its copy (D079, D090), on a synthetic frozen set."""

import builtins
import hashlib
import io
import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bidding_lab import features, hypotheses, manifest, pacing, pipeline, tables
from bidding_lab.checks import DEV_FILE, TEST_FILE, output_paths
from bidding_lab.manifest import MANIFEST, ManifestRefused, write_manifest

GIB = 1 << 30
Y_BAR = 136653 / 10270476
LAMBDA = 6.249999997923132e-06
STEMS = [
    *(
        f"final-{kind}-seed{s}"
        for kind in ("ctr-deepfm-37", "cvr-deepfm-64", "esmm-38")
        for s in range(5)
    ),
    "trial-lr-1",
]


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def commit_all(repo: Path, message: str) -> str:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def write(path: Path, data: bytes | str | dict[str, Any]) -> str:
    """Write bytes, text or a JSON record; return the file's SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, dict):
        data = json.dumps(data, indent=2) + "\n"
    if isinstance(data, str):
        data = data.encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def entry(path: Path, data: bytes) -> dict[str, Any]:
    return {"file": path.name, "bytes": len(data), "sha256": write(path, data)}


def stage_lines(peak: int = GIB, replicates: int = pipeline.REPLICATES) -> list[dict[str, Any]]:
    """D074's stage lines; each statistics stage's process at `replicates`."""
    lines = []
    for name in pipeline.STAGES:
        processes = []
        if name in pipeline.STATISTICS:
            argv = ["python", "-I", "-m", "bidding_lab.cli", "stage-stats", name]
            processes = [{"argv": [*argv, "--replicates", str(replicates)], "exit_code": 0}]
        line = {"stage": name, "status": "complete", "vm_hwm_bytes": peak, "exit_code": 0}
        lines.append(line | {"processes": processes})
    return lines


def inputs(repo: Path) -> dict[str, str]:
    """The SHA-256 of the records the pipeline reads, those the frozen set holds (D092)."""
    paths = [p.as_posix() for p in pipeline.INPUT_RECORDS if (repo / p).exists()]
    return {p: sha(repo / p) for p in paths}


def frozen_set(root: Path) -> tuple[Path, Path, str]:
    """A repository holding the records of a frozen set at the registered sizes (16 models,
    16 float32 and 16 int8 graphs, 11 vocabularies, 4 plan tables, 2 Parquet files), with a
    committed dry run and rehearsal, and a data directory holding the files: random bytes for
    models, graphs and vocabularies, small plan tables and Parquet files. Returns the
    repository, the data directory and the registration commit."""
    rng = np.random.default_rng(20261205)
    repo, data = root / "repo", root / "data"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "commit.gpgsign", "false")
    write(repo / "docs" / "PREREGISTRATION.md", "registered\n")
    registration = commit_all(repo, "Register")

    def random_bytes() -> bytes:
        return rng.integers(0, 256, int(rng.integers(40, 90)), dtype=np.uint8).tobytes()

    files = {
        f"{s}.pt": write(data / manifest.MODELS_DIR / f"{s}.pt", random_bytes()) for s in STEMS
    }
    files |= {f"{s}.npy": "0" * 64 for s in STEMS}
    graphs_dir = data / manifest.GRAPHS_DIR
    graphs = [
        {
            "model_file": f"{s}.pt",
            "outputs": ["pctr", "pcvr", "pctcvr"] if "esmm" in s else ["p"],
            "float32": entry(graphs_dir / f"{s}.onnx", random_bytes()),
            "int8": entry(graphs_dir / f"{s}.int8.onnx", random_bytes()),
        }
        for s in STEMS
    ]
    vocabulary = {
        f"vocabulary-{f}.npy": entry(
            data / manifest.FEATURES_DIR / f"vocabulary-{f}.npy", random_bytes()
        )
        for f in features.FIELDS
    }
    for e in vocabulary.values():
        del e["file"]
    vocabulary["x.npy"] = {"bytes": 1, "sha256": "1" * 64}
    plans = []
    for plan_days in pacing.PLAN_DAYS:
        for slices in pacing.SLICES:
            name = pacing.plan_name(plan_days, slices)
            w = rng.random((2, slices))
            sha256 = tables.write_table(
                data / pacing.M4_DIR / name,
                "plan",
                [
                    ("campaign", np.array([3, 7], dtype=np.int64)),
                    ("w", w),
                    ("W", np.cumsum(w, axis=1)),
                    ("default_w", np.full(slices, 1 / slices)),
                    ("default_W", np.cumsum(np.full(slices, 1 / slices))),
                ],
                {"plan_days": list(plan_days), "slices": slices},
            )
            plans.append(
                {
                    "plan_days": list(plan_days),
                    "slices": slices,
                    "table": name,
                    "header_sha256": sha256,
                }
            )
    parquet = {}
    for name, path in output_paths(data).items():
        path.parent.mkdir(parents=True, exist_ok=True)
        day = 0 if name == DEV_FILE else 22
        pq.write_table(pa.table({"timestamp": [day * 86400, day * 86400 + 7]}), path)
        parquet[name] = {
            "path": str(path.relative_to(data).as_posix()),
            "rows": 2,
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    config_sha256 = write(repo / pacing.CONFIG, {"y_bar": Y_BAR, "phi_low": -4.6, "mu_high": 99.0})
    selected = {
        model: {
            r: {
                "none": {"utility": 1.5},
                "pid": {"index": 23, "k_p": 4.0, "k_i": 1.0, "k_d": 0.5, "utility": 2.5},
                "dual": {"index": 21, "epsilon": 54.844165761210206, "utility": 3.5},
            }
            for r in ("0.25", "0.5")
        }
        for model in ("lr", "prod", "esmm")
    }
    records: dict[str, dict[str, Any]] = {
        "finals.json": {"files": files, "y_bar": {"value": Y_BAR}},
        "exports.json": {"graphs": graphs},
        "vocabulary.json": {"files": vocabulary, "y_bar": {"value": Y_BAR}},
        "plan.json": {"plans": plans},
        "checks.json": {"files": parquet},
        "counts.json": {"days": []},
        "selection.json": {
            "records_commit": "b" * 40,
            "esmm": {"index": 38, "ctcvr_log_loss": 0.0559},
            "prod": {"ctr_index": 37, "cvr_index": 64, "ctcvr_log_loss": 0.0559},
            "lr": {"index": 1, "c": 0.1, "ctcvr_log_loss": 0.0569},
        },
        "pacing.json": {
            "records_commit": "c" * 40,
            "config_sha256": config_sha256,
            "selected": selected,
        },
    }
    for name, record in records.items():
        write(repo / "records" / name, record)
    write(repo / "results" / "anchor.json", {"lambda": {"registered": {"lambda": LAMBDA}}})
    write(
        repo / "records" / "reads.jsonl",
        json.dumps({"read": "R4", "utc": "2026-12-05T02:07:31Z"}) + "\n",
    )
    write(repo / "docs" / "AMENDMENTS.md", "# Amendments\n")
    write(repo / "src" / "code.py", "x = 1\n")
    code = commit_all(repo, "Freeze")
    read = inputs(repo)
    write(
        repo / manifest.DRY_RUN,
        {"dry_run": True, "commit": code, "stages": stage_lines(), "inputs": read},
    )
    rehearsal_record = {
        "role": "test",
        "commit": code,
        "source": {"rows": manifest.REHEARSAL_ROWS},
        "exit_code": 0,
        "stages": stage_lines(),
        "inputs": read,
    }
    write(repo / manifest.REHEARSAL, rehearsal_record)
    commit_all(repo, "Record the dry run and the rehearsal")
    return repo, data, registration


@pytest.fixture
def frozen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """The synthetic frozen set; the dry run's record passes D075's check, which
    `test_a_dry_run_record_without_every_key_of_d075_refuses` runs for real."""
    monkeypatch.setattr(manifest, "check_versions", lambda: {"python": "test"})
    monkeypatch.setattr(manifest, "check_results", lambda record: None)
    repo, data, _ = frozen_set(tmp_path)
    return repo, data


def load(path: Path) -> dict[str, Any]:
    record: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return record


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_manifest_lists_the_frozen_set_and_copies_it(
    frozen: tuple[Path, Path], tmp_path: Path
) -> None:
    repo, data = frozen
    copy = tmp_path / "copy"
    record = write_manifest(repo, data, copy)
    assert load(repo / MANIFEST) == record
    kinds = [f["kind"] for f in record["files"]]
    assert {k: kinds.count(k) for k in manifest.KINDS} == manifest.KINDS
    checks = load(repo / "records" / "checks.json")["files"]
    for f in record["files"]:
        if f["kind"] == "parquet":
            assert {k: checks[Path(f["path"]).name][k] for k in ("path", "bytes", "sha256")} == {
                k: f[k] for k in ("path", "bytes", "sha256")
            }
            assert not (copy / f["path"]).exists()
            continue
        path = data / f["path"]
        assert (f["bytes"], f["sha256"]) == (path.stat().st_size, sha(path))
        assert sha(copy / f["path"]) == f["sha256"]
        if f["kind"] == "plan":
            tables.read_table((copy / f["path"]).parent, "plan", pacing.PLAN_SCHEMA)
    assert record["copied_and_checked"] == 63
    assert record["values"] == {"y_bar": Y_BAR, "lambda": LAMBDA}
    assert record["selection"] == {
        "esmm": {"index": 38},
        "prod": {"ctr_index": 37, "cvr_index": 64},
        "lr": {"index": 1, "c": 0.1},
        "records_commit": "b" * 40,
    }
    assert record["pacers"]["selected"]["prod"]["0.5"] == {
        "pid": {"index": 23, "k_p": 4.0, "k_i": 1.0, "k_d": 0.5},
        "dual": {"index": 21, "epsilon": 54.844165761210206},
    }
    assert record["pacers"]["records_commit"] == "c" * 40
    assert record["config_sha256"] == sha(repo / pacing.CONFIG)
    assert record["dry_run_sha256"] == sha(repo / manifest.DRY_RUN)
    assert record["rehearsal_sha256"] == sha(repo / manifest.REHEARSAL)
    assert record["commit"] == git(repo, "rev-parse", "HEAD")


def test_the_manifest_holds_names_sizes_hashes_indices_commits_and_values_only(
    frozen: tuple[Path, Path], tmp_path: Path
) -> None:
    repo, data = frozen
    record = write_manifest(repo, data, tmp_path / "copy")
    assert list(record) == [
        "format", "files", "values", "selection", "pacers", "config_sha256", "dry_run_sha256",
        "rehearsal_sha256", "commit", "versions", "copied_and_checked",
    ]  # fmt: skip
    assert {tuple(f) for f in record["files"]} == {("path", "bytes", "sha256", "kind")}
    text = json.dumps(record)
    for word in ("utility", "log_loss", "rows"):
        assert word not in text
    # No stored prediction: the only .npy files are the vocabularies.
    assert {f["kind"] for f in record["files"] if f["path"].endswith(".npy")} == {"vocabulary"}


def test_the_manifest_never_opens_the_parquet_files(
    frozen: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, data = frozen
    parquet = set(output_paths(data).values())
    opened: list[Path] = []
    for module, name in ((builtins, "open"), (io, "open"), (pq, "ParquetFile"), (pq, "read_table")):
        original = getattr(module, name)

        def spy(path: Any, *args: Any, _original: Any = original, **kwargs: Any) -> Any:
            if isinstance(path, str | Path) and Path(path) in parquet:
                opened.append(Path(path))
            return _original(path, *args, **kwargs)

        monkeypatch.setattr(module, name, spy)
    real = Path.open

    def path_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self in parquet:
            opened.append(self)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", path_open)
    write_manifest(repo, data, tmp_path / "copy")
    assert opened == []


def test_an_equal_copy_stays_and_a_changed_copy_is_replaced(
    frozen: tuple[Path, Path], tmp_path: Path
) -> None:
    repo, data = frozen
    copy = tmp_path / "copy"
    record = write_manifest(repo, data, copy)
    (repo / MANIFEST).unlink()
    graph = next(f for f in record["files"] if f["kind"] == "graph")
    plan = next(f for f in record["files"] if f["kind"] == "plan")
    column = (copy / plan["path"]).parent / "w.bin"
    column.write_bytes(b"changed")
    untouched = copy / graph["path"]
    before = untouched.stat().st_mtime_ns
    assert write_manifest(repo, data, copy) == record
    assert untouched.stat().st_mtime_ns == before
    tables.read_table(column.parent, "plan", pacing.PLAN_SCHEMA)


def flip(path: Path) -> None:
    raw = bytearray(path.read_bytes())
    raw[len(raw) // 2] ^= 1
    path.write_bytes(bytes(raw))


def changed_file(kind: str, column: str | None = None) -> Callable[[Path, Path], None]:
    def change(repo: Path, data: Path) -> None:
        files = manifest.frozen_files(repo)
        path = data / next(f for f in files if f["kind"] == kind)["path"]
        flip(path if column is None else path.parent / column)

    return change


def missing_file(repo: Path, data: Path) -> None:
    (data / manifest.MODELS_DIR / "final-esmm-38-seed3.pt").unlink()


def dirty_tree(repo: Path, data: Path) -> None:
    (repo / "notes.txt").write_text("x", encoding="utf-8")


def rehearsal(
    peak: int, status: str = "complete", drop: int | None = None
) -> Callable[[Path, Path], None]:
    def change(repo: Path, data: Path) -> None:
        record = load(repo / manifest.REHEARSAL)
        record["stages"][5] |= {"vm_hwm_bytes": peak, "status": status}
        if drop is not None:
            del record["stages"][drop]
        write(repo / manifest.REHEARSAL, record)
        commit_all(repo, "Change the rehearsal")

    return change


def run_change(
    path: Path, change: Callable[[dict[str, Any]], None]
) -> Callable[[Path, Path], None]:
    def apply(repo: Path, data: Path) -> None:
        record = load(repo / path)
        change(record)
        write(repo / path, record)
        commit_all(repo, f"Change {path}")

    return apply


def code_change(repo: Path, data: Path) -> None:
    write(repo / "src" / "code.py", "x = 2\n")
    commit_all(repo, "Change the code")


def dry_run_not_committed(repo: Path, data: Path) -> None:
    git(repo, "rm", "-q", "--cached", str(manifest.DRY_RUN))
    git(repo, "commit", "-q", "-m", "Untrack the dry run")
    (repo / ".git" / "info" / "exclude").write_text("records/dry-run.json\n", encoding="utf-8")


def not_a_dry_run(repo: Path, data: Path) -> None:
    write(
        repo / manifest.DRY_RUN,
        {"dry_run": False, "commit": load(repo / manifest.DRY_RUN)["commit"]},
    )
    commit_all(repo, "Change the dry run")


def record_change(
    name: str, change: Callable[[dict[str, Any]], None]
) -> Callable[[Path, Path], None]:
    def apply(repo: Path, data: Path) -> None:
        record = load(repo / "records" / name)
        change(record)
        write(repo / "records" / name, record)
        commit_all(repo, f"Change {name}")

    return apply


REFUSALS: dict[str, tuple[Callable[[Path, Path], None], str]] = {
    "a model file": (changed_file("model"), "SHA-256"),
    "a float32 graph": (changed_file("graph"), "SHA-256"),
    "an int8 graph": (changed_file("graph-int8"), "SHA-256"),
    "a vocabulary": (changed_file("vocabulary"), "SHA-256"),
    "a plan header": (changed_file("plan"), "SHA-256"),
    "a plan column": (changed_file("plan", "W.bin"), "the header has"),
    "a missing file": (missing_file, "missing"),
    "a dirty tree": (dirty_tree, "not clean"),
    "a dry run not committed": (dry_run_not_committed, "not committed"),
    "a results file that is no dry run": (not_a_dry_run, "not a dry run"),
    "a rehearsal stage at 2.5 GiB": (rehearsal(5 * GIB // 2), "expected complete under"),
    "a rehearsal stage over the limit": (rehearsal(GIB, "over memory limit"), "over memory limit"),
    "a rehearsal without a stage": (rehearsal(GIB, drop=4), "stages"),
    "code changed since the runs": (code_change, "code differs"),
    "a rehearsal of fewer rows": (
        run_change(manifest.REHEARSAL, lambda r: r["source"].update(rows=40_000)),
        "rows",
    ),
    "a rehearsal of the validation role": (
        run_change(manifest.REHEARSAL, lambda r: r.update(role="validation")),
        "role",
    ),
    "a rehearsal that stopped": (
        run_change(manifest.REHEARSAL, lambda r: r.update(exit_code=3)),
        "exit code",
    ),
    "a rehearsal at 20 replicates": (
        run_change(manifest.REHEARSAL, lambda r: r.update(stages=stage_lines(replicates=20))),
        "20 replicates",
    ),
    "a dry run at 20 replicates": (
        run_change(manifest.DRY_RUN, lambda r: r.update(stages=stage_lines(replicates=20))),
        "20 replicates",
    ),
    "a dry run with a stage over the limit": (
        run_change(manifest.DRY_RUN, lambda r: r["stages"][1].update(status="over memory limit")),
        "over memory limit",
    ),
    "a dry run with a stage that exited 3": (
        run_change(manifest.DRY_RUN, lambda r: r["stages"][4].update(exit_code=3)),
        "exit code 3",
    ),
    "a record read by the runs changed since": (
        record_change("pacing.json", lambda r: r.update(note="changed after the runs")),
        "changed since it ran",
    ),
    "a run that names no inputs": (
        run_change(manifest.DRY_RUN, lambda r: r.update(inputs={})),
        "not named",
    ),
    "ȳ differing from the configuration's": (
        record_change("vocabulary.json", lambda r: r["y_bar"].update(value=0.0133)),
        "ȳ",
    ),
    "a configuration file the pacers did not use": (
        record_change("pacing.json", lambda r: r.update(config_sha256="0" * 64)),
        "config",
    ),
    "15 model files": (
        record_change("finals.json", lambda r: r["files"].pop("trial-lr-1.pt")),
        "frozen files",
    ),
}


@pytest.mark.parametrize("name", REFUSALS)
def test_the_manifest_refuses(frozen: tuple[Path, Path], tmp_path: Path, name: str) -> None:
    repo, data = frozen
    change, match = REFUSALS[name]
    change(repo, data)
    with pytest.raises(ManifestRefused, match=match):
        write_manifest(repo, data, tmp_path / "copy")
    assert not (repo / MANIFEST).exists()


def test_a_stage_just_under_2_5_gib_and_changed_records_and_docs_pass(
    frozen: tuple[Path, Path], tmp_path: Path
) -> None:
    repo, data = frozen
    rehearsal(5 * GIB // 2 - 1)(repo, data)
    write(repo / "docs" / "AMENDMENTS.md", "# Amendments\n\nA later line.\n")
    write(repo / "results" / "other.json", {"x": 1})
    commit_all(repo, "Change records, results and docs")
    write_manifest(repo, data, tmp_path / "copy")


def test_a_dry_run_record_without_every_key_of_d075_refuses(
    frozen: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, data = frozen
    monkeypatch.setattr(manifest, "check_results", hypotheses.check_results)
    with pytest.raises(ManifestRefused, match="dry-run.json"):
        write_manifest(repo, data, tmp_path / "copy")


def test_the_manifest_command(
    frozen: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from bidding_lab import cli

    repo, data = frozen
    assert (
        cli.main(
            ["manifest", "--repo", str(repo), "--data", str(data), "--copy-to", str(tmp_path / "c")]
        )
        == 0
    )
    assert "65 files, 63 copied and checked" in capsys.readouterr().out
    assert TEST_FILE in load(repo / MANIFEST)["files"][-1]["path"]
