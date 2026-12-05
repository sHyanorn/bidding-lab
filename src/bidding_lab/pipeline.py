"""One pipeline for the dry run, the rehearsal and the main read (PREREGISTRATION 4, 12 and S8;
D073 to D075, D085 to D088).

A role (validation or test) sets the days, the plan tables and the count record; the caller
passes the source file and the output directory, so only `reads.py` names the test file. Stages
run in order, every step a child process of its own, one at a time, each started through
`guard.py` under the memory limit of S8; each stage appends one line to `stages.jsonl` in the
output directory.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bidding_lab import guard
from bidding_lab.anchor import utc_now

GIB = 1 << 30
LIMIT_BYTES = 3 * GIB  # PREREGISTRATION S8
EXIT_FAILED = 1
EXIT_OVER_MEMORY = guard.EXIT_OVER_MEMORY
COMPLETE = "complete"
OVER_LIMIT = "over memory limit"
FAILED = "failed"
STAGES_FILE = "stages.jsonl"
# The stages of D074, in the order they run.
STAGES = (
    "ingest",
    "score-python",
    "score-go",
    "compare-scores",
    "replay",
    "stats-h1",
    "stats-h2",
    "stats-h3",
    "stats-pacing",
)
# Every child runs on one thread (D074): ONNX Runtime's session options fix its own.
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "GOMAXPROCS")


@dataclass(frozen=True)
class Process:
    """One child process of a stage. `outputs` are the tables and files it writes, removed after
    it goes over the limit, so that no result of such a process is used and its rerun starts
    from nothing. `model` and `scorer` name what S8 leaves not computed when a scoring or replay
    process stays over the limit (D074); a process without a model stops the pipeline then."""

    argv: tuple[str, ...]
    outputs: tuple[Path, ...] = ()
    model: str | None = None
    scorer: str | None = None


@dataclass(frozen=True)
class ProcessRun:
    argv: list[str]
    attempt: int
    exit_code: int
    vm_hwm_bytes: int
    wall_seconds: float


@dataclass
class StageResult:
    line: dict[str, Any]
    # Processes that stayed over the limit after their rerun.
    over: list[Process] = field(default_factory=list)

    @property
    def status(self) -> str:
        status: str = self.line["status"]
        return status


def child_environment() -> dict[str, str]:
    return {**os.environ, **dict.fromkeys(THREAD_VARIABLES, "1")}


def run_process(argv: Sequence[str], attempt: int, limit: int) -> ProcessRun:
    """Run `argv` through the guard; a guard that ends without its record counts as a failed
    process."""
    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp) / "process.json"
        start = time.monotonic()
        done = subprocess.run(
            [sys.executable, "-I", "-m", "bidding_lab.guard", str(limit), str(result), "--", *argv],
            env=child_environment(),
        )
        if done.returncode != 0 or not result.exists():
            wall = round(time.monotonic() - start, 3)
            return ProcessRun(list(argv), attempt, done.returncode or EXIT_FAILED, 0, wall)
        found = json.loads(result.read_text(encoding="utf-8"))
    return ProcessRun(
        list(argv), attempt, found["exit_code"], found["vm_hwm_bytes"], found["wall_seconds"]
    )


def remove(paths: Sequence[Path]) -> None:
    for path in paths:
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


def sha256_of(path: Path) -> str:
    """A table by the SHA-256 of its `header.json` (D057), any other file by its own."""
    file = path / "header.json" if path.is_dir() else path
    return hashlib.sha256(file.read_bytes()).hexdigest()


def shown(argv: Sequence[str], places: dict[str, Path]) -> list[str]:
    """The command line with each place's path written as its name (`<data>`, `<out>`, ...), so
    that stage lines hold no directory of the machine (results are committed)."""
    ordered = sorted(places.items(), key=lambda item: -len(str(item[1])))
    out = []
    for arg in argv:
        for name, path in ordered:
            prefix = str(path)
            if arg == prefix or arg.startswith(prefix + os.sep):
                arg = name + arg[len(prefix) :]
                break
        out.append(arg)
    return out


def run_stage(
    out_dir: Path,
    name: str,
    processes: Sequence[Process],
    limit: int = LIMIT_BYTES,
    places: dict[str, Path] | None = None,
) -> StageResult:
    """Run the processes one at a time; a process over the limit is rerun once, at once
    (PREREGISTRATION S8). A process over the limit again leaves its model not computed when it
    has one, and otherwise stops the stage; any other failure stops the stage. Appends the stage
    line of D074 to `stages.jsonl` and returns it."""
    places = {"python": Path(sys.executable), **(places or {})}
    utc_start, start = utc_now(), time.monotonic()
    runs: list[ProcessRun] = []
    over: list[Process] = []
    status, exit_code = COMPLETE, 0
    for process in processes:
        for attempt in (1, 2):
            run = run_process(process.argv, attempt, limit)
            runs.append(run)
            if run.exit_code != EXIT_OVER_MEMORY:
                break
            remove(process.outputs)
        if run.exit_code == 0:
            continue
        exit_code = exit_code or run.exit_code
        if run.exit_code == EXIT_OVER_MEMORY:
            over.append(process)
            status = OVER_LIMIT
            if process.model is not None:
                continue
        else:
            status = FAILED
        break
    outputs = {
        str(path.relative_to(out_dir)): sha256_of(path)
        for process in processes
        for path in process.outputs
        if path.exists()
    }
    line = {
        "stage": name,
        "status": status,
        "processes": [
            {
                "argv": shown(r.argv, places),
                "attempt": r.attempt,
                "exit_code": r.exit_code,
                "vm_hwm_bytes": r.vm_hwm_bytes,
                "wall_seconds": r.wall_seconds,
            }
            for r in runs
        ],
        "utc_start": utc_start,
        "utc_end": utc_now(),
        "wall_seconds": round(time.monotonic() - start, 1),
        "vm_hwm_bytes": max((r.vm_hwm_bytes for r in runs), default=0),
        "limit_bytes": limit,
        "exit_code": exit_code,
        "outputs": outputs,
    }
    with (out_dir / STAGES_FILE).open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(line) + "\n")
    return StageResult(line, over)


def read_stage_lines(out_dir: Path) -> list[dict[str, Any]]:
    path = out_dir / STAGES_FILE
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


# Roles and the pipeline's inputs (D074).


@dataclass(frozen=True)
class Role:
    """The days a role reads, the plan days its replays use (METHODS 10) and the days the `U_A`
    normaliser sums over (D025, D073)."""

    name: str
    days: tuple[int, int]
    plan_days: tuple[int, int]
    normaliser_days: tuple[int, int]


VALIDATION = Role("validation", (19, 21), (0, 18), (0, 21))
TEST = Role("test", (22, 28), (0, 21), (0, 28))
REPLICATES = 2_000


@dataclass(frozen=True)
class Setup:
    """What a caller passes. `source` is the Parquet file of the role's rows: the file of days 0
    to 21 for the validation role, the test file (or the rehearsal's synthetic file) for the
    test role. `counts` is the count record of D073 for the test role (default
    `records/counts.json`; the rehearsal passes its own); the validation role uses
    `records/vocabulary.json`. `replay` is the Go command built at `commit` with GOAMD64=v1 and
    `library` the ONNX Runtime library of D070."""

    role: Role
    repo: Path
    data_dir: Path
    source: Path
    out_dir: Path
    replay: Path
    library: Path
    commit: str
    counts: Path | None = None
    replicates: int = REPLICATES
    limit: int = LIMIT_BYTES


def run(
    setup: Setup,
    read: dict[str, Any] | None = None,
    entry_commit: str | None = None,
    manifest_sha256: str | None = None,
) -> tuple[int, dict[str, Any] | None]:
    """Every stage of D074 into `setup.out_dir`, which must not exist. Returns the exit code
    (0 every stage complete, 3 a process stayed over the limit, 1 a process failed) and the
    results object of D075, or None when the pipeline stopped before its end. The caller writes
    the results file; `read`, `entry_commit` and `manifest_sha256` are null in the dry run."""
    raise NotImplementedError("the stages follow in the next commits")
