import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from bidding_lab import anchor, cli, reads
from bidding_lab.checks import DEV_FILE, TEST_FILE, output_paths, run_checks
from bidding_lab.counts import count_days
from bidding_lab.data import FILE_NAME, sha256_file
from bidding_lab.reads import ReadRefused, anchor_read, read_entries
from bidding_lab.synthetic import random_rows, write_tsv_gz

SHA = "ab" * 32
GIB = 1 << 30
SUBJECT = "Record the entry of the anchor read (R4)"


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
    """A runner that records the repository's state when it is handed the test file."""

    def __init__(self, repo: Path, fail: bool = False) -> None:
        self.repo, self.fail = repo, fail
        self.calls: list[dict[str, Any]] = []

    def __call__(self, dev_path: Path, test_path: Path) -> dict[str, Any]:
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
        return {"registered_status": "complete", "label": "not reproduced", "runs": {}}


def refused(repo: Path, data: Path, match: str, interrupted: bool = False) -> None:
    head = git(repo, "rev-parse", "HEAD")
    spy = Spy(repo)
    with pytest.raises(ReadRefused, match=match):
        anchor_read(repo, data, interrupted, spy)
    assert spy.calls == []
    assert git(repo, "rev-parse", "HEAD") == head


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
    results = json.loads((repo / "results" / "anchor.json").read_text(encoding="utf-8"))
    assert results["read"] == entry
    assert results["entry_commit"] == git(repo, "rev-parse", "HEAD")
    assert git(repo, "show", "--name-only", "--format=", "HEAD") == "records/reads.jsonl"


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
    commit_all(repo, "Add the results")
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
    refused(repo, data, "no entry", interrupted=True)
    with pytest.raises(RuntimeError, match="interrupted"):
        anchor_read(repo, data, runner=Spy(repo, fail=True))
    (first,) = read_entries(repo)
    assert subject(repo) == SUBJECT
    assert not (repo / "results").exists()
    refused(repo, data, "has an entry", interrupted=False)
    refused(repo, data, "does not name", interrupted=True)
    amendments = repo / "docs" / "AMENDMENTS.md"
    amendments.write_text(f"Interrupted run: the read of {first['utc']}.\n", encoding="utf-8")
    commit_all(repo, "Record the interrupted read")
    spy = Spy(repo)
    assert anchor_read(repo, data, interrupted=True, runner=spy) == 0
    (call,) = spy.calls
    assert call["subject"] == SUBJECT + ", rerun after an interruption"
    assert [e.get("rerun_of") for e in call["entries"]] == [None, first["utc"]]


def test_a_read_with_results_is_not_rerun_as_interrupted(repo: Path, data: Path) -> None:
    anchor_read(repo, data, runner=Spy(repo))
    (entry,) = read_entries(repo)
    (repo / "docs" / "AMENDMENTS.md").write_text(entry["utc"], encoding="utf-8")
    commit_all(repo, "Results and an amendment")
    refused(repo, data, "was not interrupted", interrupted=True)


def test_the_anchor_opens_the_test_file_only_after_the_entry(
    repo: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    test_path = output_paths(data)[TEST_FILE]
    opened: list[str] = []
    parquet_file = pq.ParquetFile

    def spy(path: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(path) == test_path:
            opened.append(subject(repo))
        return parquet_file(path, *args, **kwargs)

    monkeypatch.setattr(pq, "ParquetFile", spy)

    def runner(dev_path: Path, test: Path) -> dict[str, Any]:
        limits = {10: 16 * GIB, 11: 16 * GIB}
        return anchor.read_runs(
            dev_path, test, 2, spawn=False, replicates=10, bits=(10, 11), memory_limits=limits
        )

    assert anchor_read(repo, data, runner=runner) == 0
    assert opened and set(opened) == {SUBJECT}
    results = json.loads((repo / "results" / "anchor.json").read_text(encoding="utf-8"))
    assert results["label"] == results["runs"]["2^10"]["statistics"]["label"]
    assert "label" not in results["runs"]["2^11"]["statistics"]
    assert results["runs"]["2^11"]["variants"] == {}
    assert set(results["runs"]["2^10"]["variants"]) == set(anchor.VARIANTS)
    assert [d["day"] for d in results["runs"]["2^10"]["days"]] == list(range(22, 29))
    assert results["runs"]["2^10"]["normaliser"]["days"] == [0, 28]
    assert results["lambda"]["registered"]["lambda"] == results["runs"]["2^10"]["lambda"]


def test_read_anchor_command(repo: Path, data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Path, Path, int]] = []

    def read_runs(dev_path: Path, test_path: Path, threads: int) -> dict[str, Any]:
        calls.append((dev_path, test_path, threads))
        return {"registered_status": "over memory limit", "label": None, "runs": {}}

    monkeypatch.setattr(anchor, "read_runs", read_runs)
    args = ["read-anchor", "--repo", str(repo), "--data", str(data), "--threads", "3"]
    assert cli.main(args) == anchor.EXIT_OVER_MEMORY
    assert calls == [(data / DEV_FILE, output_paths(data)[TEST_FILE], 3)]
    assert subject(repo) == SUBJECT
