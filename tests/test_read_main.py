"""The main read R6 (PREREGISTRATION 12; D080, D091), on the synthetic frozen set of
test_manifest.py with the pipeline replaced by a spy."""

import builtins
import io
import json
import os
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest
from test_manifest import commit_all, flip, frozen_set, git, load, sha, write

from bidding_lab import cli, manifest, pipeline, reads
from bidding_lab.checks import DEV_FILE, TEST_FILE, output_paths
from bidding_lab.manifest import MANIFEST, write_manifest
from bidding_lab.reads import INTERRUPTED, OVER_LIMIT, ReadRefused, main_read, read_entries
from bidding_lab.versions import VersionMismatch

ENTRY = "Record the entry of the main read (R6)"
RESULTS = "Record the results of the main read (R6)"
GO_VERSIONS = {
    "go": "go1.27.4",
    "onnxruntime_go": "v1.38.0",
    "onnxruntime": "1.31.1",
    "library_sha256": "fc44112fbe06d7d689c57e11d3862031f64711007e4ee020f8eed5185fd2c1d3",
}


def subject(repo: Path) -> str:
    return git(repo, "log", "-1", "--format=%s")


def script(path: Path, body: str) -> Path:
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(0o755)
    return path


class Read:
    """A repository with the frozen set's manifest committed, its data directory, a Go command
    whose `versions` mode passes, and a library path."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(manifest, "check_versions", lambda: {"python": "test"})
        monkeypatch.setattr(manifest, "check_results", lambda record: None)
        monkeypatch.setattr(reads, "check_versions", lambda: {"python": "test"})
        # The code checks of D092 and the results check have tests of their own below.
        monkeypatch.setattr(pipeline, "check_code", lambda repo, commit, go: None)
        monkeypatch.setattr(reads, "check_results", lambda record: None)
        self.repo, self.data, registration = frozen_set(root)
        monkeypatch.setattr(reads, "REGISTRATION_COMMIT", registration)
        write_manifest(self.repo, self.data, root / "copy")
        commit_all(self.repo, "Add the manifest")
        self.replay = script(
            root / "replay",
            '[ "$1" = versions ] && [ "$2" = --library ] || exit 2\n'
            f"echo '{json.dumps(GO_VERSIONS)}'\n",
        )
        self.library = root / "libonnxruntime.so.1.31.1"

    def run(self, runner: Spy, rerun: str | None = None) -> int:
        return main_read(self.repo, self.data, self.replay, self.library, rerun, runner)


@pytest.fixture
def r6(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Read:
    return Read(tmp_path, monkeypatch)


class Spy:
    """The pipeline: records the repository's state when it starts, writes a table into the
    output directory, optionally opens the test file's rows, and returns its exit code and
    results (or None)."""

    def __init__(self, repo: Path, code: int = 0, results: bool = True, rows: bool = False) -> None:
        self.repo, self.code, self.results, self.rows = repo, code, results, rows
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self, setup: pipeline.Setup, read: dict[str, Any], entry_commit: str, manifest_sha256: str
    ) -> tuple[int, dict[str, Any] | None]:
        self.calls.append(
            {
                "setup": setup,
                "read": read,
                "entry_commit": entry_commit,
                "manifest_sha256": manifest_sha256,
                "head": git(self.repo, "rev-parse", "HEAD"),
                "subject": subject(self.repo),
                "status": git(self.repo, "status", "--porcelain", "--untracked-files=all"),
                "out_dir_existed": setup.out_dir.exists(),
            }
        )
        table = setup.out_dir / "rows-test"
        table.mkdir(parents=True)
        (table / "header.json").write_text("{}\n", encoding="utf-8")
        if self.rows:
            pq.ParquetFile(setup.source).read()
        if not self.results:
            return self.code, None
        return self.code, {"read": read, "entry_commit": entry_commit, "h1": {"family": []}}


def test_the_entry_is_committed_before_the_pipeline_and_the_results_once_after(r6: Read) -> None:
    repo, data = r6.repo, r6.data
    code_commit = git(repo, "rev-parse", "HEAD")
    spy = Spy(repo)
    assert r6.run(spy) == 0
    (call,) = spy.calls
    entry = read_entries(repo)[-1]
    checks = load(repo / "records" / "checks.json")["files"]
    assert entry == {
        "read": "R6",
        "utc": entry["utc"],
        "commit": code_commit,
        "manifest_sha256": sha(repo / MANIFEST),
        "dev_sha256": checks[DEV_FILE]["sha256"],
        "test_sha256": checks[TEST_FILE]["sha256"],
    }
    assert call["read"] == entry and call["manifest_sha256"] == entry["manifest_sha256"]
    assert (call["subject"], call["head"], call["status"]) == (ENTRY, call["entry_commit"], "")
    assert git(repo, "rev-parse", f"{call['entry_commit']}~1") == code_commit
    assert not call["out_dir_existed"]
    assert call["setup"] == pipeline.Setup(
        role=pipeline.TEST,
        repo=repo,
        data_dir=data,
        source=output_paths(data)[TEST_FILE],
        out_dir=data / "r6",
        replay=r6.replay,
        library=r6.library,
        commit=code_commit,
    )
    assert subject(repo) == RESULTS
    assert git(repo, "rev-parse", "HEAD~1") == call["entry_commit"]
    assert load(repo / "results" / "main.json")["read"] == entry
    assert git(repo, "status", "--porcelain", "--untracked-files=all") == ""
    out = data / "r6"
    assert not any(os.access(p, os.W_OK) for p in [out, *out.rglob("*")])


def append_r6_entry(r6: Read) -> None:
    with (r6.repo / "records" / "reads.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"read": "R6", "utc": "2026-12-06T01:00:00Z"}) + "\n")
    commit_all(r6.repo, "Add an R6 entry")


def change_record(path: str, change: Callable[[dict[str, Any]], None]) -> Callable[[Read], None]:
    def apply(r6: Read) -> None:
        record = load(r6.repo / path)
        change(record)
        write(r6.repo / path, record)
        commit_all(r6.repo, f"Change {path}")

    return apply


def frozen_file(kind: str, column: str | None = None) -> Callable[[Read], None]:
    def change(r6: Read) -> None:
        listed = load(r6.repo / MANIFEST)["files"]
        path = r6.data / next(f for f in listed if f["kind"] == kind)["path"]
        flip(path if column is None else path.parent / column)

    return change


def remove_manifest(r6: Read) -> None:
    git(r6.repo, "rm", "-q", str(MANIFEST))
    git(r6.repo, "commit", "-q", "-m", "Remove the manifest")


def failing_replay(r6: Read) -> None:
    script(r6.replay, 'echo "library: expected SHA-256 fc44" >&2\nexit 1\n')


def code_change(r6: Read) -> None:
    write(r6.repo / "src" / "code.py", "x = 2\n")
    commit_all(r6.repo, "Change the code")


REFUSALS: dict[str, tuple[Callable[[Read], object], str]] = {
    "a dirty tree": (lambda r6: write(r6.repo / "notes.txt", "x"), "not clean"),
    "an R6 entry": (append_r6_entry, "has an entry for R6"),
    "no manifest committed": (remove_manifest, "not committed"),
    "a manifest edited after it was added": (
        change_record(str(MANIFEST), lambda m: m.update(versions={"python": "other"})),
        "changed after the commit that added it",
    ),
    "a manifest edited in the tree": (
        lambda r6: write(r6.repo / MANIFEST, {"format": "edited"}),
        "not clean",
    ),
    "a changed model file": (frozen_file("model"), "SHA-256"),
    "a changed int8 graph": (frozen_file("graph-int8"), "SHA-256"),
    "a changed vocabulary": (frozen_file("vocabulary"), "SHA-256"),
    "a changed plan column": (frozen_file("plan", "w.bin"), "the header has"),
    "a missing frozen file": (
        lambda r6: (r6.data / manifest.GRAPHS_DIR / "final-esmm-38-seed0.onnx").unlink(),
        "missing",
    ),
    "a changed test file": (lambda r6: flip(output_paths(r6.data)[TEST_FILE]), "checks.json has"),
    "a changed dev file": (lambda r6: flip(r6.data / DEV_FILE), "checks.json has"),
    "code changed after the manifest": (code_change, "code differs"),
    "a pacer changed after the manifest": (
        change_record(
            "records/pacing.json", lambda r: r["selected"]["esmm"]["0.25"]["pid"].update(index=22)
        ),
        "pacers",
    ),
    "a selection changed after the manifest": (
        change_record("records/selection.json", lambda r: r["esmm"].update(index=37)),
        "selection",
    ),
    "a graph's record changed after the manifest": (
        change_record(
            "records/exports.json", lambda r: r["graphs"][0]["int8"].update(sha256="0" * 64)
        ),
        "files differ",
    ),
    "the dry run's record changed after the manifest": (
        change_record(str(manifest.DRY_RUN), lambda r: r.update(note="later")),
        "dry_run_sha256",
    ),
    "a Go command whose checks fail": (failing_replay, "replay versions: library"),
    "an output directory before the first read": (lambda r6: (r6.data / "r6").mkdir(), "exists"),
}


@pytest.mark.parametrize("name", REFUSALS)
def test_each_refusal_comes_before_the_entry(r6: Read, name: str) -> None:
    change, match = REFUSALS[name]
    change(r6)
    head = git(r6.repo, "rev-parse", "HEAD")
    spy = Spy(r6.repo)
    with pytest.raises(ReadRefused, match=match):
        r6.run(spy)
    assert spy.calls == []
    assert git(r6.repo, "rev-parse", "HEAD") == head


def test_the_python_versions_and_the_registration_are_checked_first(
    r6: Read, monkeypatch: pytest.MonkeyPatch
) -> None:
    head = git(r6.repo, "rev-parse", "HEAD")
    spy = Spy(r6.repo)

    def mismatch() -> dict[str, str]:
        raise VersionMismatch("numpy: expected 2.5.5, found 2.5.4")

    flip(output_paths(r6.data)[TEST_FILE])
    with monkeypatch.context() as m:
        m.setattr(reads, "check_versions", mismatch)
        with pytest.raises(VersionMismatch):
            r6.run(spy)
    monkeypatch.setattr(reads, "REGISTRATION_COMMIT", "f" * 40)
    with pytest.raises(ReadRefused, match="registration commit"):
        r6.run(spy)
    assert spy.calls == [] and git(r6.repo, "rev-parse", "HEAD") == head


def test_a_file_named_as_a_split_of_d074_may_change_after_the_manifest(r6: Read) -> None:
    write(r6.repo / "src" / "code.py", "x = 2\n")
    write(
        r6.repo / "docs" / "AMENDMENTS.md",
        "# Amendments\n\n- Change: `src/code.py` runs stats-h3 in two processes, a split of D074\n",
    )
    commit_all(r6.repo, "Split a statistics stage")
    assert r6.run(Spy(r6.repo)) == 0


TEST_OPENERS = (
    (pq, "ParquetFile"),
    (pq, "read_table"),
    (pq, "read_metadata"),
    (pq, "read_schema"),
    (builtins, "open"),
    (io, "open"),
)


def test_the_test_files_rows_are_read_only_after_the_entry(
    r6: Read, monkeypatch: pytest.MonkeyPatch
) -> None:
    test_path = output_paths(r6.data)[TEST_FILE]
    opened: list[tuple[str, str, bool]] = []
    for module, name in TEST_OPENERS:
        original = getattr(module, name)

        def spy(
            path: Any, *args: Any, _name: str = name, _original: Any = original, **kw: Any
        ) -> Any:
            if isinstance(path, str | Path) and Path(path) == test_path:
                hashing = any(f.name == "sha256_file" for f in traceback.extract_stack())
                opened.append((_name, subject(r6.repo), hashing))
            return _original(path, *args, **kw)

        monkeypatch.setattr(module, name, spy)
    real = Path.open

    def path_open(self: Path, *args: Any, **kw: Any) -> Any:
        if self == test_path:
            hashing = any(f.name == "sha256_file" for f in traceback.extract_stack())
            opened.append(("Path.open", subject(r6.repo), hashing))
        return real(self, *args, **kw)

    monkeypatch.setattr(Path, "open", path_open)
    assert r6.run(Spy(r6.repo, rows=True)) == 0
    before = [o for o in opened if o[1] == "Add the manifest"]
    after = [o for o in opened if o[1] != "Add the manifest"]
    assert before and all(hashing for _, _, hashing in before)
    assert after and {s for _, s, _ in after} == {ENTRY}
    assert any(name == "ParquetFile" for name, _, _ in after)


@pytest.mark.parametrize("results", [True, False])
def test_a_second_read_refuses_with_or_without_results(r6: Read, results: bool) -> None:
    r6.run(Spy(r6.repo, code=0 if results else 1, results=results))
    head = git(r6.repo, "rev-parse", "HEAD")
    with pytest.raises(ReadRefused, match="has an entry for R6"):
        r6.run(Spy(r6.repo))
    if results:
        with pytest.raises(ReadRefused, match="holds the results"):
            r6.run(Spy(r6.repo), INTERRUPTED)
    assert git(r6.repo, "rev-parse", "HEAD") == head


def test_a_killed_stage_leaves_no_results_and_a_rerun_needs_the_amendment(r6: Read) -> None:
    assert r6.run(Spy(r6.repo, code=pipeline.EXIT_FAILED, results=False)) == 1
    first = read_entries(r6.repo)[-1]
    assert subject(r6.repo) == ENTRY
    assert not (r6.repo / "results" / "main.json").exists()
    assert (r6.data / "r6" / "rows-test").exists()
    with pytest.raises(ReadRefused, match="does not name the read"):
        r6.run(Spy(r6.repo), INTERRUPTED)
    with pytest.raises(ReadRefused, match="only after an interruption"):
        r6.run(Spy(r6.repo), OVER_LIMIT)
    write(
        r6.repo / "docs" / "AMENDMENTS.md",
        f"# Amendments\n\nRerun of the read of {first['utc']}.\n",
    )
    commit_all(r6.repo, "Record the rerun")
    spy = Spy(r6.repo)
    assert r6.run(spy, INTERRUPTED) == 0
    (call,) = spy.calls
    assert not call["out_dir_existed"]
    assert call["subject"] == ENTRY + ", rerun after an interruption"
    assert call["read"]["rerun"] == INTERRUPTED and call["read"]["rerun_of"] == first["utc"]
    assert [e["read"] for e in read_entries(r6.repo)] == ["R4", "R6", "R6"]
    assert subject(r6.repo) == RESULTS


@pytest.mark.parametrize("results", [True, False])
def test_a_process_over_the_limit_exits_3(r6: Read, results: bool) -> None:
    code = r6.run(Spy(r6.repo, code=pipeline.EXIT_OVER_MEMORY, results=results))
    assert code == 3
    assert subject(r6.repo) == (RESULTS if results else ENTRY)


def test_read_main_command(
    r6: Read, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spy = Spy(r6.repo)
    monkeypatch.setattr(pipeline, "run", spy)
    argv = ["read-main", "--repo", str(r6.repo), "--data", str(r6.data)]
    argv += ["--replay", str(r6.replay), "--library", str(r6.library)]
    assert cli.main(argv) == 0
    assert len(spy.calls) == 1 and subject(r6.repo) == RESULTS
    assert "exit 0" in capsys.readouterr().out
    with pytest.raises(ReadRefused, match="has an entry for R6"):
        cli.main(argv)


def test_code_other_than_the_commits_is_refused_before_the_entry(
    r6: Read, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D092: a Go command built at another commit, or Python code from another tree."""

    def refuse(repo: Path, commit: str, go: dict[str, str]) -> None:
        raise pipeline.InputRefused(f"the Go command was built at another commit than {commit}")

    monkeypatch.setattr(pipeline, "check_code", refuse)
    spy = Spy(r6.repo)
    with pytest.raises(ReadRefused, match="another commit"):
        r6.run(spy)
    assert spy.calls == [] and [e["read"] for e in read_entries(r6.repo)] == ["R4"]


def test_results_without_every_key_are_not_committed(
    r6: Read, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bidding_lab import hypotheses

    monkeypatch.setattr(reads, "check_results", hypotheses.check_results)
    with pytest.raises(hypotheses.ResultsRefused):
        r6.run(Spy(r6.repo))
    assert subject(r6.repo) == ENTRY and not (r6.repo / reads.MAIN_RESULTS).exists()
