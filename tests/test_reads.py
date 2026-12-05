import builtins
import io
import json
import shutil
import subprocess
import traceback
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from bidding_lab import anchor, cli, reads
from bidding_lab.checks import DEV_FILE, TEST_FILE, output_paths, run_checks
from bidding_lab.counts import count_days
from bidding_lab.data import FILE_NAME, sha256_file
from bidding_lab.reads import INTERRUPTED, OVER_LIMIT, ReadRefused, anchor_read, read_entries
from bidding_lab.synthetic import random_rows, write_tsv_gz

SHA = "ab" * 32
GIB = 1 << 30
SUBJECT = "Record the entry of the anchor read (R4)"
RESULTS_SUBJECT = "Record the results of the anchor read (R4) at "


@pytest.fixture(scope="module")
def r2(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    """R2's two files from a synthetic 30-day archive, and R2's record of them."""
    data = tmp_path_factory.mktemp("r2") / "data"
    data.mkdir()
    archive = data / FILE_NAME
    write_tsv_gz(archive, random_rows(3_000, n_days=30, seed=21))
    record = run_checks(
        archive, data, {"sha256": SHA, "days": count_days(archive)}, SHA, {}, "c" * 40
    )
    archive.unlink()
    return data, record


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def commit_all(repo: Path, message: str) -> str:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def subject(repo: Path) -> str:
    return git(repo, "log", "-1", "--format=%s")


@pytest.fixture
def data(r2: tuple[Path, dict[str, Any]], tmp_path: Path) -> Path:
    copy = tmp_path / "data"
    shutil.copytree(r2[0], copy)
    return copy


@pytest.fixture
def repo(r2: tuple[Path, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository whose first commit stands in for the registration, then R2's record."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "commit.gpgsign", "false")
    (repo / "docs").mkdir()
    (repo / "docs" / "PREREGISTRATION.md").write_text("registered\n", encoding="utf-8")
    monkeypatch.setattr(reads, "REGISTRATION_COMMIT", commit_all(repo, "Register"))
    (repo / "records").mkdir()
    (repo / "records" / "checks.json").write_text(json.dumps(r2[1]), encoding="utf-8")
    (repo / "docs" / "AMENDMENTS.md").write_text("# Amendments\n", encoding="utf-8")
    commit_all(repo, "Add the anchor")
    monkeypatch.setattr(reads, "check_versions", lambda: {"python": "test"})
    return repo


class Spy:
    """A runner that records the repository's state when it starts to read the test file, then
    yields results after each of two runs."""

    def __init__(self, repo: Path, fail: bool = False, status: str = "complete") -> None:
        self.repo, self.fail, self.status = repo, fail, status
        self.calls: list[dict[str, Any]] = []

    def __call__(self, dev_path: Path, test_path: Path) -> Iterator[dict[str, Any]]:
        self.calls.append(
            {
                "paths": (dev_path, test_path),
                "subject": subject(self.repo),
                "entries": read_entries(self.repo),
                "status": git(self.repo, "status", "--porcelain", "--untracked-files=all"),
            }
        )
        if self.fail:
            raise RuntimeError("interrupted")
        results: dict[str, Any] = {
            "registered_status": self.status,
            "label": "not reproduced" if self.status == "complete" else None,
            "runs": {"2^18": {"status": self.status}},
        }
        yield results
        results["runs"]["2^24"] = {"status": "over memory limit"}
        yield results


def refused(repo: Path, data: Path, match: str, rerun: str | None = None) -> None:
    head = git(repo, "rev-parse", "HEAD")
    spy = Spy(repo)
    with pytest.raises(ReadRefused, match=match):
        anchor_read(repo, data, rerun, spy)
    assert spy.calls == []
    assert git(repo, "rev-parse", "HEAD") == head


def results_of(repo: Path) -> dict[str, Any]:
    record: dict[str, Any] = json.loads(
        (repo / "results" / "anchor.json").read_text(encoding="utf-8")
    )
    return record


def amend(repo: Path, utc: str) -> None:
    (repo / "docs" / "AMENDMENTS.md").write_text(f"Rerun: the read of {utc}.\n", encoding="utf-8")
    commit_all(repo, "Record the rerun")


def test_the_entry_is_committed_before_the_test_file_is_handed_over(repo: Path, data: Path) -> None:
    code_commit = git(repo, "rev-parse", "HEAD")
    spy = Spy(repo)
    assert anchor_read(repo, data, runner=spy) == 0
    (call,) = spy.calls
    assert call["paths"] == (data / DEV_FILE, output_paths(data)[TEST_FILE])
    assert call["subject"] == SUBJECT
    assert call["status"] == ""
    (entry,) = call["entries"]
    assert entry["read"] == "R4"
    assert entry["commit"] == code_commit
    assert entry["manifest_sha256"] is None
    assert entry["dev_sha256"] == sha256_file(data / DEV_FILE)
    assert entry["test_sha256"] == sha256_file(output_paths(data)[TEST_FILE])
    assert "rerun" not in entry


def test_results_are_committed_after_each_run(repo: Path, data: Path) -> None:
    anchor_read(repo, data, runner=Spy(repo))
    subjects = git(repo, "log", "-3", "--format=%s").splitlines()
    assert subjects == [RESULTS_SUBJECT + "2^24", RESULTS_SUBJECT + "2^18", SUBJECT]
    first = json.loads(git(repo, "show", "HEAD~1:results/anchor.json"))
    assert list(first["runs"]) == ["2^18"]
    results = results_of(repo)
    assert list(results["runs"]) == ["2^18", "2^24"]
    (entry,) = read_entries(repo)
    assert results["read"] == entry
    assert results["entry_commit"] == git(repo, "rev-parse", "HEAD~2")
    assert git(repo, "status", "--porcelain") == ""


def test_a_dirty_tree_refuses_before_the_entry(repo: Path, data: Path) -> None:
    (repo / "notes.txt").write_text("x", encoding="utf-8")
    refused(repo, data, "not clean")
    (repo / "notes.txt").unlink()
    (repo / "docs" / "AMENDMENTS.md").write_text("changed\n", encoding="utf-8")
    refused(repo, data, "not clean")


def test_a_head_without_the_registration_commit_refuses(
    repo: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    git(repo, "checkout", "-q", "-b", "other")
    (repo / "other.txt").write_text("x", encoding="utf-8")
    other = commit_all(repo, "Elsewhere")
    git(repo, "checkout", "-q", "main")
    monkeypatch.setattr(reads, "REGISTRATION_COMMIT", other)
    refused(repo, data, "not an ancestor")
    monkeypatch.setattr(reads, "REGISTRATION_COMMIT", "0" * 40)
    refused(repo, data, "not an ancestor")


def test_an_existing_entry_refuses(repo: Path, data: Path) -> None:
    anchor_read(repo, data, runner=Spy(repo))
    refused(repo, data, "has an entry for R4")


@pytest.mark.parametrize("change", ["bytes", "size", "missing"])
def test_a_changed_test_file_refuses_before_the_entry(repo: Path, data: Path, change: str) -> None:
    path = output_paths(data)[TEST_FILE]
    content = bytearray(path.read_bytes())
    if change == "bytes":
        content[len(content) // 2] ^= 1
        path.write_bytes(bytes(content))
    elif change == "size":
        path.write_bytes(bytes(content) + b"\0")
    else:
        path.unlink()
    refused(repo, data, "test-days-22-28.parquet")


def test_a_changed_dev_file_refuses_before_the_entry(repo: Path, data: Path) -> None:
    with (data / DEV_FILE).open("ab") as f:
        f.write(b"\0")
    refused(repo, data, DEV_FILE)


def test_versions_are_checked_before_anything_else(
    repo: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def wrong() -> dict[str, str]:
        raise RuntimeError("versions")

    def no_check(*args: Any) -> None:
        raise AssertionError("checked the repository before the versions")

    monkeypatch.setattr(reads, "check_versions", wrong)
    monkeypatch.setattr(reads, "check_repository", no_check)
    head = git(repo, "rev-parse", "HEAD")
    spy = Spy(repo)
    with pytest.raises(RuntimeError, match="versions"):
        anchor_read(repo, data, runner=spy)
    assert spy.calls == [] and git(repo, "rev-parse", "HEAD") == head


def test_an_interrupted_read_reruns_only_with_its_entry_and_an_amendment(
    repo: Path, data: Path
) -> None:
    refused(repo, data, "no entry", INTERRUPTED)
    with pytest.raises(RuntimeError, match="interrupted"):
        anchor_read(repo, data, runner=Spy(repo, fail=True))
    (first,) = read_entries(repo)
    assert subject(repo) == SUBJECT
    assert not (repo / "results").exists()
    refused(repo, data, "has an entry")
    refused(repo, data, "does not name", INTERRUPTED)
    amend(repo, first["utc"])
    spy = Spy(repo)
    assert anchor_read(repo, data, INTERRUPTED, spy) == 0
    (call,) = spy.calls
    assert call["subject"] == SUBJECT + ", rerun after an interruption"
    assert [(e.get("rerun"), e.get("rerun_of")) for e in call["entries"]] == [
        (None, None),
        ("interrupted", first["utc"]),
    ]


def test_a_read_interrupted_during_the_2_24_run_reruns_as_interrupted(
    repo: Path, data: Path
) -> None:
    spy = Spy(repo)
    runs = spy(data / DEV_FILE, output_paths(data)[TEST_FILE])

    def stops_after_2_18(dev_path: Path, test_path: Path) -> Iterator[dict[str, Any]]:
        yield next(runs)
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        anchor_read(repo, data, runner=stops_after_2_18)
    (first,) = read_entries(repo)
    assert list(results_of(repo)["runs"]) == ["2^18"]
    amend(repo, first["utc"])
    assert anchor_read(repo, data, INTERRUPTED, Spy(repo)) == 0


def test_a_finished_read_is_not_rerun_as_interrupted(repo: Path, data: Path) -> None:
    anchor_read(repo, data, runner=Spy(repo))
    (entry,) = read_entries(repo)
    amend(repo, entry["utc"])
    refused(repo, data, "the read finished", INTERRUPTED)


def test_a_registered_run_over_its_limit_reruns_with_over_limit_after_an_amendment(
    repo: Path, data: Path
) -> None:
    assert anchor_read(repo, data, runner=Spy(repo, status="over memory limit")) == 3
    (first,) = read_entries(repo)
    assert results_of(repo)["registered_status"] == "over memory limit"
    assert git(repo, "status", "--porcelain") == ""
    refused(repo, data, "has an entry")
    refused(repo, data, "does not name", OVER_LIMIT)
    amend(repo, first["utc"])
    spy = Spy(repo)
    assert anchor_read(repo, data, OVER_LIMIT, spy) == 0
    (call,) = spy.calls
    assert call["subject"] == SUBJECT + ", rerun after the memory limit (S8)"
    assert call["entries"][-1]["rerun"] == "over-limit"
    assert call["entries"][-1]["rerun_of"] == first["utc"]
    assert results_of(repo)["read"]["rerun_of"] == first["utc"]


def test_an_over_limit_rerun_needs_the_results_of_the_last_read(repo: Path, data: Path) -> None:
    anchor_read(repo, data, runner=Spy(repo, status="over memory limit"))
    amend(repo, read_entries(repo)[0]["utc"])
    with pytest.raises(RuntimeError, match="interrupted"):
        anchor_read(repo, data, OVER_LIMIT, Spy(repo, fail=True))
    # The committed results are those of the first read, not of the interrupted rerun.
    amend(repo, read_entries(repo)[-1]["utc"] + " (rerun)")
    refused(repo, data, "holds no results of the read", OVER_LIMIT)


def test_a_complete_read_is_not_rerun_as_over_limit(repo: Path, data: Path) -> None:
    refused(repo, data, "no entry", OVER_LIMIT)
    anchor_read(repo, data, runner=Spy(repo))
    (entry,) = read_entries(repo)
    amend(repo, entry["utc"])
    refused(repo, data, "was not over its limit", OVER_LIMIT)


def real_runner(**changes: Any) -> Any:
    def runner(dev_path: Path, test: Path) -> Iterator[dict[str, Any]]:
        values: dict[str, Any] = {
            "threads": 2,
            "spawn": False,
            "replicates": 10,
            "bits": (10, 11),
            "memory_limits": {10: 16 * GIB, 11: 16 * GIB},
        }
        return anchor.read_runs(dev_path, test, **(values | changes))

    return runner


TEST_OPENERS = (
    (pq, "ParquetFile"),
    (pq, "read_table"),
    (pq, "read_metadata"),
    (pq, "read_schema"),
    (pq, "ParquetDataset"),
    (builtins, "open"),
    (io, "open"),
)


def test_the_test_files_rows_are_read_only_after_the_entry(
    repo: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    test_path = output_paths(data)[TEST_FILE]
    opened: list[tuple[str, str, bool]] = []

    def watch(module: Any, name: str) -> None:
        original = getattr(module, name)

        def spy(path: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(path, str | Path) and Path(path) == test_path:
                hashing = any(f.name == "sha256_file" for f in traceback.extract_stack())
                opened.append((name, subject(repo), hashing))
            return original(path, *args, **kwargs)

        monkeypatch.setattr(module, name, spy)

    for module, name in TEST_OPENERS:
        watch(module, name)
    assert anchor_read(repo, data, runner=real_runner()) == 0
    before = [o for o in opened if o[1] == "Add the anchor"]
    after = [o for o in opened if o[1] != "Add the anchor"]
    # Before the entry only the hash reads the file's bytes; its rows are read after.
    assert before and all(hashing for _, _, hashing in before)
    assert after and {s for _, s, _ in after} <= {SUBJECT, RESULTS_SUBJECT + "2^10"}
    assert any(name == "ParquetFile" for name, _, _ in after)
    results = results_of(repo)
    assert results["label"] == results["runs"]["2^10"]["statistics"]["label"]
    assert "label" not in results["runs"]["2^11"]["statistics"]
    assert results["runs"]["2^11"]["variants"] == {}
    assert set(results["runs"]["2^10"]["variants"]) == set(anchor.VARIANTS)
    assert [d["day"] for d in results["runs"]["2^10"]["days"]] == list(range(22, 29))
    assert results["runs"]["2^10"]["normaliser"]["days"] == [0, 28]
    assert results["lambda"]["registered"]["lambda"] == results["runs"]["2^10"]["lambda"]


def test_the_2_24_run_starts_after_the_2_18_results_are_committed(
    repo: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[tuple[int, str, list[str]]] = []
    run_guarded = anchor.run_guarded

    def spy(job: anchor.AnchorJob, spawn: bool = True) -> dict[str, Any]:
        committed = git(repo, "show", "HEAD:results/anchor.json") if job.bits == 11 else "{}"
        started.append((job.bits, subject(repo), list(json.loads(committed).get("runs", {}))))
        return run_guarded(job, spawn)

    monkeypatch.setattr(anchor, "run_guarded", spy)
    assert anchor_read(repo, data, runner=real_runner(replicates=5)) == 0
    assert started == [(10, SUBJECT, []), (11, RESULTS_SUBJECT + "2^10", ["2^10"])]


def test_a_failed_2_24_run_keeps_the_2_18_results(
    repo: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_guarded = anchor.run_guarded

    def killed(job: anchor.AnchorJob, spawn: bool = True) -> dict[str, Any]:
        if job.bits == 11:
            raise anchor.RunFailed(11, -9)
        return run_guarded(job, spawn)

    monkeypatch.setattr(anchor, "run_guarded", killed)
    assert anchor_read(repo, data, runner=real_runner(replicates=5)) == 0
    results = results_of(repo)
    assert results["runs"]["2^11"] == {"bits": 11, "status": "failed", "exit_code": -9}
    assert results["runs"]["2^10"]["status"] == "complete"
    assert results["label"] == results["runs"]["2^10"]["statistics"]["label"]
    assert subject(repo) == RESULTS_SUBJECT + "2^11"


def test_no_2_24_run_after_a_registered_run_over_its_limit(
    repo: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def over(job: anchor.AnchorJob, spawn: bool = True) -> dict[str, Any]:
        assert job.bits == 10
        return {"bits": 10, "status": "over memory limit", "memory": {"over_limit": True}}

    monkeypatch.setattr(anchor, "run_guarded", over)
    assert anchor_read(repo, data, runner=real_runner()) == anchor.EXIT_OVER_MEMORY
    results = results_of(repo)
    assert results["label"] is None
    assert results["runs"]["2^11"]["status"] == "not started"


def test_read_anchor_command(repo: Path, data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Path, Path, int]] = []

    def read_runs(dev_path: Path, test_path: Path, threads: int) -> Iterator[dict[str, Any]]:
        calls.append((dev_path, test_path, threads))
        yield {"registered_status": "over memory limit", "label": None, "runs": {"2^18": {}}}

    monkeypatch.setattr(anchor, "read_runs", read_runs)
    args = ["read-anchor", "--repo", str(repo), "--data", str(data), "--threads", "3"]
    assert cli.main(args) == anchor.EXIT_OVER_MEMORY
    assert calls == [(data / DEV_FILE, output_paths(data)[TEST_FILE], 3)]
    assert subject(repo) == RESULTS_SUBJECT + "2^18"
    with pytest.raises(SystemExit):
        cli.main([*args, "--interrupted", "--over-limit"])
    (entry,) = read_entries(repo)
    amend(repo, entry["utc"])
    assert cli.main([*args, "--over-limit"]) == anchor.EXIT_OVER_MEMORY
    assert read_entries(repo)[-1]["rerun"] == "over-limit"
