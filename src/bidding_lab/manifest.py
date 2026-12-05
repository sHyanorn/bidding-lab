"""The manifest of the frozen set and its copy outside WSL (PREREGISTRATION 6 and 12; D049,
D079, D090).

`manifest` lists every frozen file with its size and SHA-256, the values, indices and commits
of the frozen set, and copies the files outside WSL. The main read (`reads.main_read`) checks
the committed manifest against the records and the files with `check_manifest` before its
entry. The Parquet files' sizes and SHA-256 come from `records/checks.json`: this module never
opens them.
"""

import json
import shutil
import subprocess
from collections.abc import Collection
from pathlib import Path
from typing import Any

from bidding_lab import pacing, pipeline, synthetic, tables
from bidding_lab.anchor import write_json
from bidding_lab.data import sha256_file
from bidding_lab.hypotheses import ResultsRefused, check_results
from bidding_lab.selection import FINALS_SUMMARY, SELECTION
from bidding_lab.versions import check_versions

MANIFEST = Path("records/manifest.json")
DRY_RUN = Path("records/dry-run.json")
REHEARSAL = Path("records/rehearsal.json")
CHECKS = Path("records/checks.json")
EXPORTS = Path("records/exports.json")
VOCABULARY = Path("records/vocabulary.json")
ANCHOR_RESULTS = Path("results/anchor.json")
AMENDMENTS = Path("docs/AMENDMENTS.md")
FORMAT = "bidding-lab manifest 1"
# Where the frozen files live in the data directory (DATA.md).
MODELS_DIR = "m3"
GRAPHS_DIR = "m4/graphs"
FEATURES_DIR = "features"
# The frozen set of PREREGISTRATION 6 by kind (D079).
KINDS = {"model": 16, "graph": 16, "graph-int8": 16, "vocabulary": 11, "plan": 4, "parquet": 2}
# A rehearsal stage at 2.5 GiB or more is split before the manifest (D079).
REHEARSAL_LIMIT = 5 * (1 << 30) // 2
# The registered scale (D079, METHODS 12); tests on small synthetic runs patch both (D092).
REHEARSAL_ROWS = synthetic.REHEARSAL_ROWS
REPLICATES = pipeline.REPLICATES
# A change under these directories leaves the code that ran the same (D079, D080).
NOT_CODE = ("records", "results", "docs")
# A line of docs/AMENDMENTS.md with these words names the files of a split of D074's work.
SPLIT = "split of D074"


class ManifestRefused(RuntimeError):
    """A condition of D079 or D080 failed; no manifest was written, no read entry made."""


def git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], check=False, capture_output=True, text=True
    )
    if result.returncode != 0:
        raise ManifestRefused(f"git {' '.join(args)}: {result.stderr.strip()}")
    return result.stdout


def load(repo: Path, path: Path) -> dict[str, Any]:
    record: dict[str, Any] = json.loads((repo / path).read_text(encoding="utf-8"))
    return record


def committed(repo: Path, path: Path) -> None:
    """Tracked by git and equal to HEAD's copy."""
    tracked = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "--error-unmatch", str(path)], capture_output=True
    )
    if tracked.returncode != 0:
        raise ManifestRefused(f"{path} is not committed")
    if git(repo, "status", "--porcelain", "--", str(path)):
        raise ManifestRefused(f"{path} differs from its last commit")


def frozen_files(repo: Path) -> list[dict[str, Any]]:
    """The frozen files as the records list them: model files (`records/finals.json`), float32
    and int8 graphs (`records/exports.json`), vocabularies (`records/vocabulary.json`), plan
    tables by their `header.json` (`records/plan.json`) and the Parquet files
    (`records/checks.json`). Each has `path` relative to the data directory, `bytes` where the
    record gives it, `sha256` and `kind`."""
    finals = load(repo, FINALS_SUMMARY)
    exports = load(repo, EXPORTS)["graphs"]
    vocabulary = load(repo, VOCABULARY)["files"]
    files: list[dict[str, Any]] = [
        {"path": f"{MODELS_DIR}/{name}", "sha256": sha256, "kind": "model"}
        for name, sha256 in finals["files"].items()
        if name.endswith(".pt")
    ]
    for kind, key in (("graph", "float32"), ("graph-int8", "int8")):
        files += [
            {
                "path": f"{GRAPHS_DIR}/{g[key]['file']}",
                "bytes": g[key]["bytes"],
                "sha256": g[key]["sha256"],
                "kind": kind,
            }
            for g in exports
            if "file" in g[key]
        ]
    files += [
        {
            "path": f"{FEATURES_DIR}/{name}",
            "bytes": e["bytes"],
            "sha256": e["sha256"],
            "kind": "vocabulary",
        }
        for name, e in vocabulary.items()
        if name.startswith("vocabulary-")
    ]
    files += [
        {
            "path": f"{pacing.M4_DIR}/{p['table']}/{tables.HEADER}",
            "sha256": p["header_sha256"],
            "kind": "plan",
        }
        for p in load(repo, pacing.PLAN_RECORD)["plans"]
    ]
    files += [
        {"path": e["path"], "bytes": e["bytes"], "sha256": e["sha256"], "kind": "parquet"}
        for e in load(repo, CHECKS)["files"].values()
    ]
    found = {kind: sum(f["kind"] == kind for f in files) for kind in KINDS}
    if found != KINDS:
        raise ManifestRefused(f"the records list {found} frozen files; expected {KINDS}")
    return files


def frozen_values(repo: Path) -> dict[str, Any]:
    """ȳ, the registered λ, the selected indices, the selected pacers and the configuration
    file's SHA-256, each from the record that holds it."""
    y_bar = load(repo, VOCABULARY)["y_bar"]["value"]
    config = load(repo, pacing.CONFIG)
    if y_bar != config["y_bar"]:
        raise ManifestRefused(f"ȳ {y_bar} in {VOCABULARY}, {config['y_bar']} in {pacing.CONFIG}")
    config_sha256 = sha256_file(repo / pacing.CONFIG)
    pacers = load(repo, pacing.PACING)
    if pacers["config_sha256"] != config_sha256:
        raise ManifestRefused(
            f"{pacing.PACING} names {pacing.CONFIG} by {pacers['config_sha256']}, not by its "
            f"SHA-256 {config_sha256}"
        )
    selection = load(repo, SELECTION)
    lr = selection["lr"]
    return {
        "values": {
            "y_bar": y_bar,
            "lambda": load(repo, ANCHOR_RESULTS)["lambda"]["registered"]["lambda"],
        },
        "selection": {
            "esmm": {"index": selection["esmm"]["index"]},
            "prod": {k: selection["prod"][k] for k in ("ctr_index", "cvr_index")},
            "lr": {"index": lr["index"], "c": lr["c"]},
            "records_commit": selection["records_commit"],
        },
        "pacers": {
            "selected": {
                model: {
                    r: {
                        pacer: {k: v for k, v in by_r[pacer].items() if k != "utility"}
                        for pacer in ("pid", "dual")
                    }
                    for r, by_r in by_model.items()
                }
                for model, by_model in pacers["selected"].items()
            },
            "records_commit": pacers["records_commit"],
        },
        "config_sha256": config_sha256,
    }


def checked(data_dir: Path, entry: dict[str, Any]) -> int:
    """The file's size, after its SHA-256, and its size where the entry has one, match the
    entry; a plan table's column files are checked against its header too."""
    path: Path = data_dir / entry["path"]
    if not path.is_file():
        raise ManifestRefused(f"{path}: missing")
    size, sha256 = path.stat().st_size, sha256_file(path)
    if (sha256, size) != (entry["sha256"], entry.get("bytes", size)):
        raise ManifestRefused(
            f"{path}: {size} bytes, SHA-256 {sha256}; expected {entry.get('bytes')} and "
            f"{entry['sha256']}"
        )
    if entry["kind"] == "plan":
        try:
            tables.read_table(path.parent, "plan", pacing.PLAN_SCHEMA)
        except tables.TableRefused as error:
            raise ManifestRefused(str(error)) from None
    return size


def code_unchanged(repo: Path, commit: str, what: str, excused: Collection[str] = ()) -> None:
    """No file outside records/, results/ and docs/ differs between `commit` and HEAD, apart
    from `excused`."""
    excluded = [f":(exclude){d}" for d in NOT_CODE]
    changed = set(git(repo, "diff", "--name-only", commit, "HEAD", "--", ".", *excluded).split())
    if changed - set(excused):
        raise ManifestRefused(
            f"{what}: code differs between {commit} and HEAD: {sorted(changed - set(excused))}"
        )


def check_stages(
    stages: list[dict[str, Any]], path: Path = REHEARSAL, limit: int | None = REHEARSAL_LIMIT
) -> None:
    """Every stage of D074, in order, complete with exit code 0, each under 2.5 GiB in the
    rehearsal (D079); every statistics stage at the registered number of replicates (D092)."""
    names = [s["stage"] for s in stages]
    if names != list(pipeline.STAGES):
        raise ManifestRefused(f"{path}: stages {names}; expected {list(pipeline.STAGES)}")
    for s in stages:
        over = limit is not None and s["vm_hwm_bytes"] >= limit
        if s["status"] != pipeline.COMPLETE or s.get("exit_code") != 0 or over:
            raise ManifestRefused(
                f"{path}: stage {s['stage']} {s['status']}, exit code {s.get('exit_code')}, at "
                f"{s['vm_hwm_bytes']} bytes; expected complete"
                + (f" under {limit}" if limit is not None else "")
                + " with exit code 0"
            )
        if s["stage"] not in pipeline.STATISTICS:
            continue
        for process in s["processes"]:
            argv = process["argv"]
            found = argv[argv.index("--replicates") + 1] if "--replicates" in argv else None
            if found != str(REPLICATES):
                raise ManifestRefused(
                    f"{path}: stage {s['stage']} ran {found} replicates; expected {REPLICATES}"
                )


def check_runs(repo: Path, dry_run: dict[str, Any], rehearsal: dict[str, Any]) -> None:
    """D092: the dry run and the rehearsal ran at the registered scale (the rehearsal on
    3,537,873 rows with the test role and exit code 0; every stage of both complete; 2,000
    replicates) and every record they read is unchanged since."""
    check_stages(dry_run["stages"], DRY_RUN, None)
    check_stages(rehearsal["stages"])
    found = (rehearsal.get("role"), rehearsal.get("exit_code"), rehearsal["source"]["rows"])
    if found != (pipeline.TEST.name, 0, REHEARSAL_ROWS):
        raise ManifestRefused(
            f"{REHEARSAL}: role, exit code and rows {found}; expected "
            f"({pipeline.TEST.name!r}, 0, {REHEARSAL_ROWS})"
        )
    for path, record in ((DRY_RUN, dry_run), (REHEARSAL, rehearsal)):
        inputs = record.get("inputs") or {}
        missing = sorted(set(map(Path.as_posix, pipeline.INPUT_RECORDS)) - set(inputs))
        changed = sorted(f for f, sha in inputs.items() if sha256_file(repo / f) != sha)
        if missing or changed:
            raise ManifestRefused(
                f"{path}: records it read changed since it ran: {changed}; not named: {missing}"
            )


def copy_checked(source: Path, target: Path, sha256: str) -> None:
    if target.is_file() and sha256_file(target) == sha256:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    found = sha256_file(target)
    if found != sha256:
        raise ManifestRefused(f"{target}: SHA-256 {found}; expected {sha256}")


def copy_frozen(data_dir: Path, files: list[dict[str, Any]], copy_to: Path) -> int:
    """D049 extended (D079): each frozen file but the Parquet files to the same path under
    `copy_to`, unless an equal copy is there, each copy checked against its SHA-256; a plan
    table as its whole directory, each column file checked against its header. Returns the
    number of files so copied and checked."""
    n = 0
    for entry in files:
        if entry["kind"] == "parquet":
            continue
        source, target = data_dir / entry["path"], copy_to / entry["path"]
        copy_checked(source, target, entry["sha256"])
        if entry["kind"] == "plan":
            for column in tables.read_header(source.parent)[0]["columns"]:
                name = column["file"]
                copy_checked(source.parent / name, target.parent / name, column["sha256"])
            checked(copy_to, entry)
        n += 1
    return n


def write_manifest(repo: Path, data_dir: Path, copy_to: Path) -> dict[str, Any]:
    """The `manifest` command (D079, D090): refuses unless the tree is clean, the dry run's
    record is committed and holds every key of D075, the rehearsal's record is committed with
    every stage complete under 2.5 GiB, the code of both runs equals HEAD's, and every frozen
    file but the Parquet files has the SHA-256 (and size) its record gives; then copies the
    files and writes `records/manifest.json`, which the owner's repository commits."""
    versions = check_versions()
    dirty = git(repo, "status", "--porcelain", "--untracked-files=all")
    if dirty:
        raise ManifestRefused(f"the working tree is not clean:\n{dirty}")
    for path in (DRY_RUN, REHEARSAL):
        committed(repo, path)
    dry_run = load(repo, DRY_RUN)
    try:
        check_results(dry_run)
    except ResultsRefused as error:
        raise ManifestRefused(f"{DRY_RUN}: {error}") from None
    if dry_run["dry_run"] is not True:
        raise ManifestRefused(f"{DRY_RUN}: not a dry run")
    rehearsal = load(repo, REHEARSAL)
    for path, record in ((DRY_RUN, dry_run), (REHEARSAL, rehearsal)):
        code_unchanged(repo, record["commit"], str(path))
    files = frozen_files(repo)
    values = frozen_values(repo)
    check_runs(repo, dry_run, rehearsal)
    for entry in files:
        if entry["kind"] != "parquet":
            entry["bytes"] = checked(data_dir, entry)
    copied = copy_frozen(data_dir, files, copy_to)
    record = {
        "format": FORMAT,
        "files": [{k: f[k] for k in ("path", "bytes", "sha256", "kind")} for f in files],
        **values,
        "dry_run_sha256": sha256_file(repo / DRY_RUN),
        "rehearsal_sha256": sha256_file(repo / REHEARSAL),
        "commit": git(repo, "rev-parse", "HEAD").strip(),
        "versions": versions,
        "copied_and_checked": copied,
    }
    write_json(repo / MANIFEST, record)
    return record


def split_files(repo: Path) -> set[str]:
    """Paths named on lines of docs/AMENDMENTS.md that record a split of D074's work."""
    path = repo / AMENDMENTS
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return {word.strip("`.,;:()") for line in lines if SPLIT in line for word in line.split()}


def check_manifest(repo: Path, data_dir: Path) -> str:
    """The main read's checks of the manifest (D080, D091), before its entry: committed once and
    unchanged since; the frozen set the records give now equal to the manifest's; every listed
    file but the Parquet files (the read checks those against `records/checks.json`) with its
    size and SHA-256; and no code changed since the manifest's commit and the commit that added
    it, apart from files a split of D074 names. Returns the manifest's SHA-256."""
    committed(repo, MANIFEST)
    commits = git(repo, "log", "--format=%H", "--", str(MANIFEST)).split()
    if len(commits) != 1:
        raise ManifestRefused(f"{MANIFEST} changed after the commit that added it: {commits}")
    manifest = load(repo, MANIFEST)
    if manifest.get("format") != FORMAT:
        raise ManifestRefused(f"{MANIFEST}: format {manifest.get('format')!r}")
    expected = frozen_files(repo)
    listed = [{k: f[k] for k in ("path", "sha256", "kind")} for f in manifest["files"]]
    if listed != [{k: f[k] for k in ("path", "sha256", "kind")} for f in expected] or any(
        "bytes" in e and e["bytes"] != f["bytes"]
        for e, f in zip(expected, manifest["files"], strict=True)
    ):
        raise ManifestRefused(f"{MANIFEST}: its files differ from those the records list")
    now = {
        **frozen_values(repo),
        "dry_run_sha256": sha256_file(repo / DRY_RUN),
        "rehearsal_sha256": sha256_file(repo / REHEARSAL),
    }
    differ = sorted(k for k, v in now.items() if manifest.get(k) != v)
    if differ:
        raise ManifestRefused(f"{MANIFEST}: {differ} differ from the records")
    check_runs(repo, load(repo, DRY_RUN), load(repo, REHEARSAL))
    for entry in manifest["files"]:
        if entry["kind"] != "parquet":
            checked(data_dir, entry)
    excused = split_files(repo)
    code_unchanged(repo, commits[0], str(MANIFEST), excused)
    code_unchanged(repo, manifest["commit"], str(MANIFEST), excused)
    return sha256_file(repo / MANIFEST)
