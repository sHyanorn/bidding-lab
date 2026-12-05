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
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import bidding_lab
from bidding_lab import design, guard, pacing, serving, synthetic, tables
from bidding_lab import hypotheses as hy
from bidding_lab.anchor import utc_now, write_json
from bidding_lab.checks import DEV_FILE
from bidding_lab.data import sha256_file
from bidding_lab.versions import check_versions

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
    """One child process of a stage. `outputs` are the tables and files the stage line lists,
    `records` other files it writes; both are removed after it goes over the limit, so that no
    result of such a process is used and its rerun starts from nothing. `model` and `scorer`
    name what S8 leaves not computed when a scoring or replay process stays over the limit
    (D074); a process without a model stops the pipeline then."""

    argv: tuple[str, ...]
    outputs: tuple[Path, ...] = ()
    records: tuple[Path, ...] = ()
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
            remove(process.outputs + process.records)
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
    `library` the ONNX Runtime library of D070. `source_sha256` is the source's SHA-256, or None
    for the one `records/checks.json` lists for the file at that path (D086)."""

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
    source_sha256: str | None = None


# Names, paths and the inputs every stage reads.

GRAPHS_DIR = Path("m4/graphs")
DRY_RUN_DIR = Path("m5/dry-run")
FEATURES_DIR = Path("features")
SCORES_DIRS = {"python": "scores-python", "go": "scores-go"}
REPLAYS_DIR = "replays"
REPLAY_RECORDS_DIR = "replay-records"
COMPARE_FILE = "compare-scores.json"
STATISTICS = ("stats-h1", "stats-h2", "stats-h3", "stats-pacing")
CHECKS = Path("records/checks.json")
COUNTS = Path("records/counts.json")
SELECTION = Path("records/selection.json")
ANCHOR_RESULTS = Path("results/anchor.json")
DRY_RUN = Path("records/dry-run.json")
VOCABULARY = Path("records/vocabulary.json")
# Every file of the repository the pipeline's processes read; the results name each by SHA-256,
# and `manifest` and `read-main` refuse when one has changed since (D092). The test role also
# reads `records/dry-run.json` when it exists.
INPUT_RECORDS = (
    CHECKS,
    VOCABULARY,
    COUNTS,
    SELECTION,
    serving.EXPORTS,
    pacing.PACING,
    pacing.PLAN_RECORD,
    pacing.CONFIG,
    ANCHOR_RESULTS,
)
# Kinds of tables S8 can leave a model without (D074): Python's float32 scores (H1 to H3), Go's
# scores and replays (H4, H5), int8 scores (the int8 change).
PYTHON, GO, INT8 = "python", "go", "int8"
KINDS = {hy.LR: ("lr",), hy.PROD: ("ctr-deepfm", "cvr-deepfm"), hy.ESMM: ("esmm",)}


class InputRefused(ValueError):
    """An input of the pipeline differs from the record that names it; nothing was run."""


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def seeds_of(model: str) -> list[int | None]:
    return [None] if model == hy.LR else list(hy.SEEDS)


def model_graphs(graphs: hy.Graphs, model: str, seed: int | None, int8: bool = False) -> list[str]:
    """The graph files a model scores with at `seed`; PROD's CTR-DeepFM, then CVR-DeepFM."""
    return [graphs.file(kind, seed, int8) for kind in KINDS[model]]


def graph_list(graphs: hy.Graphs) -> list[tuple[str, str, bool]]:
    """The 32 frozen graphs as (file, model, int8): per model and seed, float32 then int8."""
    return [
        (file, model, int8)
        for model in hy.MODELS
        for seed in seeds_of(model)
        for int8 in (False, True)
        for file in model_graphs(graphs, model, seed, int8)
    ]


def model_of(file: str) -> str:
    for model, kinds in KINDS.items():
        if any(file.startswith(f"{'trial' if k == 'lr' else 'final'}-{k}-") for k in kinds):
            return model
    raise ValueError(f"{file}: not a graph of LR, PROD or ESMM")


def pacer_index(selected: dict[str, Any], model: str, r: float, pacer: str) -> int:
    """`none` is index 0; `pid` and `dual` are those `records/pacing.json` selects (D054)."""
    if pacer == hy.NONE:
        return 0
    index: int = selected[model][str(r)][pacer]["index"]
    return index


def replay_name(model: str, seed: int | None, r: float, pacer: str, index: int, slices: int) -> str:
    seed_part = "" if seed is None else f"-seed{seed}"
    return f"replay-{model}{seed_part}-r{r}-{pacer}-{index}-s{slices}-go"


def plan_dir(data_dir: Path, role: Role, slices: int) -> Path:
    return data_dir / pacing.M4_DIR / pacing.plan_name(role.plan_days, slices)


def plan_sha256(repo: Path, role: Role, slices: int) -> str:
    """The header SHA-256 `records/plan.json` lists for the role's plan days and `slices`."""
    entries = [
        p["header_sha256"]
        for p in load(repo / pacing.PLAN_RECORD)["plans"]
        if p["plan_days"] == list(role.plan_days) and p["slices"] == slices
    ]
    if len(entries) != 1:
        raise InputRefused(f"{pacing.PLAN_RECORD}: {len(entries)} plans of days {role.plan_days}")
    found: str = entries[0]
    return found


def source_sha256(setup: Setup) -> str:
    """The SHA-256 the caller passes, or that `records/checks.json` lists for the file at the
    source's path (D086)."""
    if setup.source_sha256 is not None:
        return setup.source_sha256
    entries = [
        e["sha256"]
        for e in load(setup.repo / CHECKS)["files"].values()
        if setup.data_dir / e["path"] == setup.source
    ]
    if len(entries) != 1:
        raise InputRefused(f"{setup.source}: not a file of {CHECKS}")
    found: str = entries[0]
    return found


def checked_inputs(setup: Setup) -> tuple[hy.Graphs, dict[str, Any], str]:
    """Before any stage: the graphs that `records/selection.json` names are the graphs of
    `records/exports.json`; `config/pacing.json` is the file `records/pacing.json` was selected
    with; the role's plan tables have the headers `records/plan.json` lists. Returns the graphs,
    the selected pacers and the source's SHA-256."""
    repo = setup.repo
    graphs = hy.Graphs.from_selection(load(repo / SELECTION))
    listed = set(serving.graphs_of_record(load(repo / serving.EXPORTS)))
    expected = {file for file, _, _ in graph_list(graphs)}
    if listed != expected:
        raise InputRefused(
            f"{serving.EXPORTS} lists {sorted(listed ^ expected)} beside or without the graphs "
            f"of {SELECTION}"
        )
    record = load(repo / pacing.PACING)
    if sha256_file(repo / pacing.CONFIG) != record["config_sha256"]:
        raise InputRefused(f"{pacing.CONFIG} is not the file {pacing.PACING} was selected with")
    for slices in pacing.SLICES:
        directory = plan_dir(setup.data_dir, setup.role, slices)
        if tables.read_header(directory)[1] != plan_sha256(repo, setup.role, slices):
            raise InputRefused(f"{directory}: header differs from {pacing.PLAN_RECORD}'s")
    selected: dict[str, Any] = record["selected"]
    return graphs, selected, source_sha256(setup)


def input_hashes(repo: Path, role: Role) -> dict[str, str]:
    """The SHA-256 of every repository file the pipeline reads, by path (D092)."""
    paths = [*INPUT_RECORDS, *([DRY_RUN] if role == TEST and (repo / DRY_RUN).exists() else [])]
    return {p.as_posix(): sha256_file(repo / p) for p in paths}


def check_code(repo: Path, commit: str, go: dict[str, str]) -> None:
    """D092: the Go command was built at `commit` from an unchanged tree, as `replay versions`
    prints it, and the `bidding_lab` this process imports, and every child imports with
    `python -I`, is the repository's `src/bidding_lab`."""
    built = (go.get("vcs_revision"), go.get("vcs_modified"))
    if built != (commit, "false"):
        raise InputRefused(f"the Go command was built at {built}; expected ({commit}, false)")
    expected = (repo / "src" / "bidding_lab").resolve()
    child = subprocess.run(
        [sys.executable, "-I", "-c", "import bidding_lab; print(bidding_lab.__file__)"],
        capture_output=True,
        text=True,
    )
    found = {
        Path(bidding_lab.__file__).resolve().parent,
        Path(child.stdout.strip()).resolve().parent,
    }
    if child.returncode != 0 or found != {expected}:
        raise InputRefused(f"the code that runs is {sorted(map(str, found))}, not {expected}")


def go_versions(setup: Setup) -> dict[str, str]:
    """The Go command's checks of D070, as `replay versions` prints them."""
    done = subprocess.run(
        [str(setup.replay), "versions", "--library", str(setup.library)],
        capture_output=True,
        text=True,
    )
    if done.returncode != 0:
        raise InputRefused(f"replay versions: {done.stderr.strip()}")
    found: dict[str, str] = json.loads(done.stdout)
    return found


def cpu_model() -> str:
    with open("/proc/cpuinfo", encoding="utf-8") as f:
        for line in f:
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    raise RuntimeError("no model name in /proc/cpuinfo")


def python_step(*args: str | Path) -> tuple[str, ...]:
    return (sys.executable, "-I", "-m", "bidding_lab.cli", *(str(a) for a in args))


# The stages (D074).


class Pipeline:
    """One run of the stages into `setup.out_dir`."""

    def __init__(self, setup: Setup, graphs: hy.Graphs, selected: dict[str, Any]) -> None:
        self.setup = setup
        self.graphs = graphs
        self.selected = selected
        self.out = setup.out_dir
        self.rows = self.out / f"rows-{setup.role.name}"
        self.labels = self.out / f"labels-{setup.role.name}"
        self.not_computed: dict[str, set[str]] = {PYTHON: set(), GO: set(), INT8: set()}
        self.places = {
            "<repo>": setup.repo,
            "<data>": setup.data_dir,
            "<out>": setup.out_dir,
            "<replay>": setup.replay,
            "<library>": setup.library,
            "<source>": setup.source,
        }

    def stage(self, name: str, processes: Sequence[Process]) -> int | None:
        """Runs a stage; returns the pipeline's exit code if it must stop, None otherwise."""
        result = run_stage(self.out, name, processes, self.setup.limit, self.places)
        for process in result.over:
            if process.model is None or process.scorer is None:
                return EXIT_OVER_MEMORY
            self.not_computed[process.scorer].add(process.model)
        if result.status == FAILED:
            return EXIT_FAILED
        return None

    def ingest(self, source_sha256: str) -> list[Process]:
        s = self.setup
        # The validation role's rows table must equal M4's column by column (D073).
        m4 = s.data_dir / pacing.M4_DIR / pacing.ROWS_TABLE
        m4_rows: tuple[str | Path, ...] = ("--m4-rows", m4) if s.role == VALIDATION else ()
        argv = python_step(
            "stage-ingest",
            "--repo",
            s.repo,
            "--role",
            s.role.name,
            "--dev",
            s.data_dir / DEV_FILE,
            "--source",
            s.source,
            "--source-sha256",
            source_sha256,
            "--vocabularies",
            s.data_dir / FEATURES_DIR,
            "--counts",
            s.counts or s.repo / COUNTS,
            "--out-dir",
            self.out,
            *m4_rows,
        )
        return [Process(argv, outputs=(self.rows, self.labels))]

    def score_python(self) -> list[Process]:
        scores = self.out / SCORES_DIRS[PYTHON]
        s = self.setup
        return [
            Process(
                python_step(
                    "score",
                    "--repo",
                    s.repo,
                    "--graphs",
                    s.data_dir / GRAPHS_DIR,
                    "--rows",
                    self.rows,
                    "--scores",
                    scores,
                    "--graph",
                    file,
                ),
                outputs=(scores / Path(file).stem,),
                model=model,
                scorer=INT8 if int8 else PYTHON,
            )
            for file, model, int8 in graph_list(self.graphs)
        ]

    def score_go(self) -> list[Process]:
        scores = self.out / SCORES_DIRS[GO]
        s = self.setup
        return [
            Process(
                (
                    str(s.replay),
                    "score",
                    "--library",
                    str(s.library),
                    "--exports",
                    str(s.repo / serving.EXPORTS),
                    "--rows",
                    str(self.rows),
                    "--graph",
                    str(s.data_dir / GRAPHS_DIR / file),
                    "--out",
                    str(scores / Path(file).stem),
                ),
                outputs=(scores / Path(file).stem,),
                model=model,
                scorer=GO,
            )
            for file, model, int8 in graph_list(self.graphs)
            if not int8
        ]

    def compared(self) -> tuple[list[str], list[str]]:
        """The float32 graphs both scorers computed, and those S8 left without one of them."""
        skipped = self.not_computed[PYTHON] | self.not_computed[GO]
        files = [f for f, model, int8 in graph_list(self.graphs) if not int8]
        return [f for f in files if model_of(f) not in skipped], [
            f for f in files if model_of(f) in skipped
        ]

    def compare_scores(self) -> list[Process]:
        files, _ = self.compared()
        if not files:
            return []
        argv = python_step(
            "stage-compare",
            "--repo",
            self.setup.repo,
            "--rows",
            self.rows,
            "--python",
            self.out / SCORES_DIRS[PYTHON],
            "--go",
            self.out / SCORES_DIRS[GO],
            "--out",
            self.out / COMPARE_FILE,
            "--graph",
            *files,
        )
        return [Process(argv, outputs=(self.out / COMPARE_FILE,))]

    def replay(self) -> list[Process]:
        s = self.setup
        replays, records = self.out / REPLAYS_DIR, self.out / REPLAY_RECORDS_DIR
        processes = []
        for model, seed, r, pacer, slices in hy.replay_keys():
            if model in self.not_computed[GO]:
                continue
            index = pacer_index(self.selected, model, r, pacer)
            name = replay_name(model, seed, r, pacer, index, slices)
            scores: list[str] = []
            for file in model_graphs(self.graphs, model, seed):
                scores += ["--scores", str(self.out / SCORES_DIRS[GO] / Path(file).stem)]
            argv = (
                str(s.replay),
                "run",
                "--library",
                str(s.library),
                "--rows",
                str(self.rows),
                *scores,
                "--plan",
                str(plan_dir(s.data_dir, s.role, slices)),
                "--config",
                str(s.repo / pacing.CONFIG),
                "--pacer",
                pacer,
                "--index",
                str(index),
                "--r",
                str(r),
                "--model",
                model,
                *(() if seed is None else ("--seed", str(seed))),
                "--commit",
                s.commit,
                "--out",
                str(replays / name),
                "--record",
                str(records / f"{name}.json"),
            )
            processes.append(
                Process(
                    argv,
                    outputs=(replays / name,),
                    records=(records / f"{name}.json",),
                    model=model,
                    scorer=GO,
                )
            )
        return processes

    def statistics(self, stage: str) -> list[Process]:
        s = self.setup
        options: list[str | Path] = []
        for kind, models in self.not_computed.items():
            if models:
                options += [f"--{kind}-not-computed", *sorted(models)]
        argv = python_step(
            "stage-stats",
            stage,
            "--repo",
            s.repo,
            "--role",
            s.role.name,
            "--out-dir",
            self.out,
            "--replicates",
            str(s.replicates),
            *options,
        )
        return [Process(argv, outputs=(self.out / f"{stage}.json",))]


def validation_ratio(repo: Path) -> dict[str, Any] | None:
    """`R` on validation days, from the dry run's record named by SHA-256 (D075); None without
    one (the rehearsal)."""
    path = repo / DRY_RUN
    if not path.exists():
        return None
    ratio = load(path)["h2"]["ratio"]
    return {
        "value": ratio["value"],
        "interval_95": ratio["interval_95"],
        "dry_run_sha256": sha256_file(path),
    }


def conditions(repo: Path) -> dict[str, Any]:
    """S3, S4 (PREREGISTRATION 10 and 11, from `records/counts.json`) and the anchor's label
    (`results/anchor.json`), each with its source."""
    found = design.design(load(repo / COUNTS)["days"])
    mdd = found.mdd[(design.S3_A, design.S3_RHO)]
    ratios = found.conversion_rate_ratio
    return {
        "s3": {
            "design_mdd": mdd,
            "limit": design.S3_MDD,
            "triggered": design.s3_triggered(mdd),
            "source": str(COUNTS),
        },
        "s4": {
            "ratios": {str(d): r for d, r in ratios.items()},
            "flagged": design.s4_flagged(ratios),
            "not_computable": found.rate_problem,
            "source": str(COUNTS),
        },
        "anchor": {"label": load(repo / ANCHOR_RESULTS)["label"], "source": str(ANCHOR_RESULTS)},
    }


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
    versions = check_versions()
    graphs, selected, source = checked_inputs(setup)
    go = go_versions(setup)
    check_code(setup.repo, setup.commit, go)
    inputs = input_hashes(setup.repo, setup.role)
    setup.out_dir.mkdir(parents=True)
    for directory in (*SCORES_DIRS.values(), REPLAYS_DIR, REPLAY_RECORDS_DIR):
        (setup.out_dir / directory).mkdir()
    p = Pipeline(setup, graphs, selected)
    steps: list[tuple[str, Callable[[], list[Process]]]] = [
        ("ingest", lambda: p.ingest(source)),
        ("score-python", p.score_python),
        ("score-go", p.score_go),
        ("compare-scores", p.compare_scores),
        ("replay", p.replay),
        *((stage, lambda stage=stage: p.statistics(stage)) for stage in STATISTICS),
    ]
    for name, processes in steps:
        code = p.stage(name, processes())
        if code is not None:
            return code, None
    if input_hashes(setup.repo, setup.role) != inputs:
        raise InputRefused("a record the pipeline reads changed while it ran")
    compared, skipped = p.compared()
    compare_file = setup.out_dir / COMPARE_FILE
    if compared and not compare_file.exists():
        raise InputRefused(f"{COMPARE_FILE} is missing after the stage compare-scores")
    comparison = load(compare_file) if compared else {}
    parts = {stage: load(setup.out_dir / f"{stage}.json") for stage in STATISTICS}
    dry_run = setup.role == VALIDATION
    found = hy.hypotheses(parts, None if dry_run else validation_ratio(setup.repo))
    labels, labels_sha256 = tables.read_header(p.labels)
    results: dict[str, Any] = {
        "format": hy.FORMAT,
        "role": setup.role.name,
        "dry_run": dry_run,
        "read": read,
        "entry_commit": entry_commit,
        "manifest_sha256": manifest_sha256,
        "commit": setup.commit,
        "versions": {"python": versions, "go": go},
        "cpu": cpu_model(),
        "rows": {
            "rows_sha256": tables.read_header(p.rows)[1],
            "labels_sha256": labels_sha256,
            "days": labels["meta"]["day_counts"],
        },
        "conditions": conditions(setup.repo),
        "scores_comparison": {**comparison, "not_computed": skipped},
        **{key: found[key] for key in ("h1", "h2", "h3", "h4", "h5", "int8")},
        "stages": read_stage_lines(setup.out_dir),
        "inputs": inputs,
    }
    if dry_run:
        results["labels"] = hy.DRY_RUN_LABELS
    code = EXIT_OVER_MEMORY if any(p.not_computed.values()) else 0
    return code, results


def clean_head(repo: Path) -> str:
    """HEAD of `repo`, after its working tree is clean (D079: the dry run and the rehearsal run
    on a clean tree)."""

    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
        )
        return done.stdout

    dirty = git("status", "--porcelain", "--untracked-files=all")
    if dirty:
        raise InputRefused(f"the working tree is not clean:\n{dirty}")
    return git("rev-parse", "HEAD").strip()


def still(repo: Path, commit: str) -> None:
    """The tree is still clean at `commit`, so the record names the code that ran (D092)."""
    if clean_head(repo) != commit:
        raise InputRefused(f"HEAD moved from {commit} while the pipeline ran")


def dry_run(
    repo: Path,
    data_dir: Path,
    replay: Path,
    library: Path,
    out_dir: Path,
    replicates: int = REPLICATES,
    out: Path = DRY_RUN,
) -> int:
    """The `dry-run` command (PREREGISTRATION 4, R5): the pipeline with the validation role on
    the file of days 0 to 21, at a clean tree's HEAD; writes `records/dry-run.json` once every
    key of D075 is in it. Returns the pipeline's exit code."""
    commit = clean_head(repo)
    setup = Setup(
        VALIDATION,
        repo,
        data_dir,
        data_dir / DEV_FILE,
        out_dir,
        replay,
        library,
        commit,
        replicates=replicates,
    )
    code, results = run(setup)
    if results is None:
        return code
    hy.check_results(results)
    still(repo, commit)
    write_json(repo / out, results)
    return code


REHEARSAL_DIR = Path("m5/rehearsal")
REHEARSAL_SOURCE = Path("m5/rehearsal-source/synthetic-days-22-28.parquet")
REHEARSAL = Path("records/rehearsal.json")


def rehearse(
    repo: Path,
    data_dir: Path,
    replay: Path,
    library: Path,
    out_dir: Path,
    rows: int = synthetic.REHEARSAL_ROWS,
    replicates: int = REPLICATES,
    out: Path = REHEARSAL,
) -> int:
    """The `rehearse` command (D079, D088): at a clean tree's HEAD, a synthetic source of `rows`
    rows on days 22 to 28 inside the frozen vocabularies, with its own counts, then the pipeline
    with the test role on it beside the real file of days 0 to 21, graphs and plan tables.
    Writes `records/rehearsal.json` with the stage lines and no statistic, whether or not the
    pipeline reached its end. Returns the pipeline's exit code."""
    commit = clean_head(repo)
    source = data_dir / REHEARSAL_SOURCE
    days = synthetic.rehearsal_source(data_dir / FEATURES_DIR, source, rows)
    counts = source.with_name(source.stem + "-counts.json")
    write_json(counts, {"days": days})
    sha256 = sha256_file(source)
    setup = Setup(
        TEST,
        repo,
        data_dir,
        source,
        out_dir,
        replay,
        library,
        commit,
        counts=counts,
        replicates=replicates,
        source_sha256=sha256,
    )
    inputs = input_hashes(repo, TEST)
    code, _ = run(setup)
    still(repo, commit)
    record = {
        "format": "bidding-lab rehearsal 1",
        "role": TEST.name,
        "commit": commit,
        "cpu": cpu_model(),
        "source": {"rows": rows, "sha256": sha256, "days": days},
        "replicates": replicates,
        "exit_code": code,
        "stages": read_stage_lines(out_dir),
        "inputs": inputs,
    }
    write_json(repo / out, record)
    return code
