"""The anchor read, step R4 (PREREGISTRATION 4 and 12; D024).

The only code besides checks.py that names the test file (D021). The command checks, writes and
commits the read entry, and only then opens the test file.
"""

import json
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bidding_lab import anchor
from bidding_lab.checks import DEV_FILE, TEST_FILE, output_paths
from bidding_lab.data import ChecksumMismatch
from bidding_lab.versions import check_versions

# The commit of PREREGISTRATION.md (R1).
REGISTRATION_COMMIT = "3f2c5808f3f2e44b36f8d39e3878ba7faad7e531"
READS = Path("records/reads.jsonl")
CHECKS = Path("records/checks.json")
AMENDMENTS = Path("docs/AMENDMENTS.md")
RESULTS = Path("results/anchor.json")
ANCHOR_READ = "R4"

# Opens the test file: given the two files, returns the aggregate results.
Runner = Callable[[Path, Path], dict[str, Any]]


class ReadRefused(RuntimeError):
    """A check of PREREGISTRATION 12 failed; the test file was not opened."""


def git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    )
    return result.stdout


def read_entries(repo: Path) -> list[dict[str, Any]]:
    path = repo / READS
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def check_repository(repo: Path, interrupted: bool) -> dict[str, Any] | None:
    """PREREGISTRATION 12: the registration commit is an ancestor of HEAD, the working tree is
    clean and `records/reads.jsonl` has no entry for R4. With `interrupted`, an earlier R4 entry
    must exist, without results, and docs/AMENDMENTS.md must name its UTC time; that entry is
    returned."""
    ancestor = subprocess.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", REGISTRATION_COMMIT, "HEAD"],
        capture_output=True,
    )
    if ancestor.returncode != 0:
        raise ReadRefused(
            f"the registration commit {REGISTRATION_COMMIT} is not an ancestor of HEAD"
        )
    dirty = git(repo, "status", "--porcelain", "--untracked-files=all")
    if dirty:
        raise ReadRefused(f"the working tree is not clean:\n{dirty}")
    earlier = [e for e in read_entries(repo) if e.get("read") == ANCHOR_READ]
    if not interrupted:
        if earlier:
            raise ReadRefused(f"{READS} has an entry for {ANCHOR_READ}: {earlier[-1]}")
        return None
    if not earlier:
        raise ReadRefused(f"--interrupted: {READS} has no entry for {ANCHOR_READ}")
    if (repo / RESULTS).exists():
        raise ReadRefused(f"--interrupted: {RESULTS} exists, so the read was not interrupted")
    last = earlier[-1]
    amendments = repo / AMENDMENTS
    text = amendments.read_text(encoding="utf-8") if amendments.exists() else ""
    if last["utc"] not in text:
        raise ReadRefused(
            f"--interrupted: {AMENDMENTS} does not name the interrupted read of {last['utc']}"
        )
    return last


def check_files(repo: Path, data_dir: Path) -> dict[str, tuple[Path, str]]:
    """Both Parquet files at the paths, sizes and SHA-256 that R2 recorded."""
    recorded = json.loads((repo / CHECKS).read_text(encoding="utf-8"))["files"]
    found: dict[str, tuple[Path, str]] = {}
    for name, path in output_paths(data_dir).items():
        expected = recorded[name]
        if path != data_dir / expected["path"]:
            raise ReadRefused(f"{name}: {CHECKS} places it at {expected['path']}, not {path}")
        try:
            found[name] = (path, anchor.checked_file(path, expected))
        except (FileNotFoundError, ChecksumMismatch) as error:
            raise ReadRefused(str(error)) from None
    return found


def commit_entry(repo: Path, entry: dict[str, Any]) -> str:
    """Append the entry to records/reads.jsonl and commit it; return the new commit."""
    path = repo / READS
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry) + "\n")
    git(repo, "add", str(READS))
    subject = f"Record the entry of the anchor read ({ANCHOR_READ})"
    if "rerun_of" in entry:
        subject += ", rerun after an interruption"
    git(repo, "commit", "--quiet", "-m", subject)
    if git(repo, "status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError("the working tree is not clean after the entry commit")
    return git(repo, "rev-parse", "HEAD").strip()


def run_anchor_read(dev_path: Path, test_path: Path) -> dict[str, Any]:
    return anchor.read_runs(dev_path, test_path)


def anchor_read(
    repo: Path,
    data_dir: Path,
    interrupted: bool = False,
    runner: Runner = run_anchor_read,
    out: Path = RESULTS,
) -> int:
    """Step R4: the checks, the entry committed, then the anchor on the test file. Writes the
    aggregate results to `out` (relative to `repo`); returns 0, or 3 if the registered run went
    over its memory limit."""
    versions = check_versions()
    earlier = check_repository(repo, interrupted)
    files = check_files(repo, data_dir)
    code_commit = git(repo, "rev-parse", "HEAD").strip()
    entry: dict[str, Any] = {
        "read": ANCHOR_READ,
        "utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": code_commit,
        # The manifest belongs to the main read's frozen set (PREREGISTRATION 6).
        "manifest_sha256": None,
        "dev_sha256": files[DEV_FILE][1],
        "test_sha256": files[TEST_FILE][1],
    }
    if earlier is not None:
        entry["rerun_of"] = earlier["utc"]
    entry_commit = commit_entry(repo, entry)
    results = runner(files[DEV_FILE][0], files[TEST_FILE][0])
    record = {
        "read": entry,
        "entry_commit": entry_commit,
        "versions": versions,
        **results,
    }
    anchor.write_json(repo / out, record)
    return 0 if results["registered_status"] == "complete" else anchor.EXIT_OVER_MEMORY
