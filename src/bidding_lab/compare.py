"""The comparisons of M4.4 (METHODS 11; PREREGISTRATION S7; D053 to D055, D062).

`scores-check` compares, per graph and output, Go's scores of record with Python's bit for bit
and adds the result to `records/exports.json` (D055). `replay-check` compares each run of the Go
command `replay` with the Python reference run of the same model, seed, `r`, pacer,
configuration and slices on the same tables, and writes `records/replay-check.json` (D053).
`pacing-trials` writes `records/pacing-trials.jsonl` from the Go command's records of the tuning
runs once `records/replay-check.json` lists each of them as identical (D054, D062).
"""

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from bidding_lab import pacing, serving, tables
from bidding_lab.anchor import utc_now, write_json

REPLAY_CHECK = Path("records/replay-check.json")
SCORERS = ("python", "go")
# A run of D053: one model, seed, r, pacer, configuration and number of slices.
RUN_KEY = ("model", "seed", "r", "pacer", "index", "slices")
INPUTS = ("rows_sha256", "scores_sha256", "plan_sha256", "config_sha256")
INT_TOTALS = ("campaign_days", "binding", "wins")
FLOAT_TOTALS = ("utility", "value", "spend")
# Exit code of `replay-check` when a run differs: a failed S7 check (D053).
EXIT_DIFFERS = serving.EXIT_S7

RunKey = tuple[Any, ...]


# Go's scores of record against Python's (D055).


def compared_scores(a: npt.NDArray[np.float32], b: npt.NDArray[np.float32]) -> dict[str, Any]:
    differ = a.view(np.uint32) != b.view(np.uint32)
    difference = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {
        "equal": not bool(differ.any()),
        "rows_differ": int(differ.sum()),
        "largest_difference": float(difference.max(initial=0.0)),
    }


def compared_graphs(
    python_dir: Path, go_dir: Path, graphs: dict[str, tuple[str, list[str]]]
) -> dict[str, Any]:
    """For each graph of `graphs` (file: SHA-256 and outputs) and each of its outputs, whether
    Go's scores of record equal Python's bit for bit and, if not, the largest difference and the
    number of rows that differ (METHODS 11; D055). Both tables must be scores of record of that
    graph, all from one rows table and one Go version."""
    rows: set[tuple[str, int]] = set()
    go_versions: set[str] = set()
    found_graphs: list[dict[str, Any]] = []
    for file, (sha256, outputs) in graphs.items():
        found = {
            scorer: serving.read_scores(directory, file, sha256, outputs, scorer)
            for scorer, directory in zip(SCORERS, (python_dir, go_dir), strict=True)
        }
        for table in found.values():
            rows.add((table.meta["rows"], table.columns[outputs[0]].shape[0]))
        go_versions.add(json.dumps(found["go"].meta["versions"], sort_keys=True))
        found_graphs.append(
            {
                "file": file,
                "scores_sha256": {scorer: table.sha256 for scorer, table in found.items()},
                "outputs": {
                    o: compared_scores(found["python"].columns[o], found["go"].columns[o])
                    for o in outputs
                },
            }
        )
    if len(rows) != 1 or len(go_versions) != 1:
        raise ValueError(
            f"the scores come from {len(rows)} rows tables and {len(go_versions)} Go versions; "
            "expected one of each"
        )
    ((rows_table, n),) = rows
    return {
        "rows_table": rows_table,
        "rows": n,
        "equal": all(o["equal"] for g in found_graphs for o in g["outputs"].values()),
        "graphs": found_graphs,
        "go_versions": json.loads(go_versions.pop()),
    }


def scores_check(
    repo: Path, python_dir: Path, go_dir: Path, versions: dict[str, str], commit: str
) -> dict[str, Any]:
    """`compared_graphs` over every graph of `records/exports.json`. Adds `go_python` to the
    record and returns it; a difference is reported, not a stop."""
    path = repo / serving.EXPORTS
    record = json.loads(path.read_text(encoding="utf-8"))
    result: dict[str, Any] = {
        **compared_graphs(python_dir, go_dir, serving.graphs_of_record(record)),
        "versions": versions,
        "commit": commit,
        "utc": utc_now(),
    }
    record["go_python"] = result
    write_json(path, record)
    return result


# The Go replay against the Python reference (D053).


def run_key(meta: dict[str, Any]) -> RunKey:
    return tuple(meta[k] for k in RUN_KEY)


def run_order(key: RunKey) -> tuple[Any, ...]:
    model, seed, r, pacer, index, slices = key
    return (
        pacing.MODELS.index(model),
        -1 if seed is None else seed,
        slices,
        r,
        pacing.PACERS.index(pacer),
        index,
    )


def replay_tables(directory: Path) -> dict[RunKey, dict[str, tables.Table]]:
    """Every replay table in `directory`, checked against its header, by run and replayer."""
    found: dict[RunKey, dict[str, tables.Table]] = {}
    for path in sorted(directory.iterdir()):
        if path.name.endswith(".part") or not (path / tables.HEADER).is_file():
            continue
        meta = tables.read_header(path)[0]["meta"]
        table = tables.read_table(path, "replay", pacing.replay_schema(meta["pacer"]))
        runs = found.setdefault(run_key(meta), {})
        replayer = meta["replayer"]
        if replayer not in SCORERS or replayer in runs:
            raise ValueError(
                f"{path}: replayer {replayer!r}; expected one table of each of {SCORERS} per run"
            )
        runs[replayer] = table
    return found


def compared_columns(python: tables.Table, go: tables.Table) -> list[str]:
    """The columns that differ in any bit, with how many campaign-days differ; the `pid`
    multipliers are left out (D053)."""
    differs = []
    for name, a in python.columns.items():
        if name == "multiplier":
            continue
        b = go.columns[name]
        if a.shape != b.shape:
            differs.append(f"{name}: shape {list(a.shape)} against {list(b.shape)}")
        elif a.tobytes() != b.tobytes():
            m = a.shape[0]
            rows = (a.view(np.uint8).reshape(m, -1) != b.view(np.uint8).reshape(m, -1)).any(1)
            differs.append(f"{name}: {int(rows.sum())} campaign-days")
    return differs


def compared_totals(python: dict[str, Any], go: dict[str, Any]) -> list[str]:
    differs = [f"totals {k}" for k in INT_TOTALS if python[k] != go[k]]
    return differs + [
        f"totals {k}"
        for k in FLOAT_TOTALS
        if struct.pack("<d", float(python[k])) != struct.pack("<d", float(go[k]))
    ]


def multiplier_ulp(python: tables.Table, go: tables.Table) -> int | None:
    """The largest difference of the `pid` multipliers in units in the last place; None for
    other pacers or when the campaign-days differ. Multipliers are positive, so the difference of
    their bits as integers counts the units."""
    if "multiplier" not in python.columns:
        return None
    a, b = python.columns["multiplier"], go.columns["multiplier"]
    if a.shape != b.shape:
        return None
    return int(np.abs(a.view(np.int64) - b.view(np.int64)).max(initial=0))


def replay_check(
    replays_dir: Path, out: Path, versions: dict[str, str], commit: str
) -> dict[str, Any]:
    """D053: each run's Python and Go replay tables in `replays_dir`, which must have read the
    same rows, scores, plan and configuration, compared column by column and in their totals as
    bits. Every run needs both tables, and all runs one rows table and one configuration file.
    Writes the record to `out` and returns it."""
    runs = replay_tables(replays_dir)
    if not runs:
        raise ValueError(f"{replays_dir}: no replay tables")
    results = []
    shared: dict[str, set[str]] = {"rows_sha256": set(), "config_sha256": set()}
    for key in sorted(runs, key=run_order):
        run = dict(zip(RUN_KEY, key, strict=True))
        missing = [s for s in SCORERS if s not in runs[key]]
        if missing:
            raise ValueError(f"run {run}: no {missing} replay table")
        python, go = runs[key]["python"], runs[key]["go"]
        inputs = {k: python.meta[k] for k in INPUTS}
        if inputs != {k: go.meta[k] for k in INPUTS}:
            raise ValueError(f"run {run}: the two replays read other tables")
        for k, used in shared.items():
            used.add(inputs[k])
        differs = compared_columns(python, go)
        differs += compared_totals(python.meta["totals"], go.meta["totals"])
        results.append(
            {
                **run,
                "scores_sha256": inputs["scores_sha256"],
                "plan_sha256": inputs["plan_sha256"],
                "campaign_days": python.meta["totals"]["campaign_days"],
                "python": python.sha256,
                "go": go.sha256,
                "identical": not differs,
                "differs": differs,
                "multiplier_ulp": multiplier_ulp(python, go),
            }
        )
    mixed = [k for k, used in shared.items() if len(used) != 1]
    if mixed:
        raise ValueError(f"{replays_dir}: the runs differ in {mixed}; expected one of each")
    ulps = [r["multiplier_ulp"] for r in results if r["multiplier_ulp"] is not None]
    record: dict[str, Any] = {
        **{k: used.pop() for k, used in shared.items()},
        "compared": len(results),
        "identical": sum(r["identical"] for r in results),
        "all_identical": all(r["identical"] for r in results),
        "multiplier_ulp": max(ulps, default=None),
        "runs": results,
        "versions": versions,
        "commit": commit,
        "utc": utc_now(),
    }
    write_json(out, record)
    return record


# The tuning records (D054, D062).


def pacing_trials(repo: Path, runs_dir: Path, check_path: Path) -> list[dict[str, Any]]:
    """`records/pacing-trials.jsonl` from the Go command's records of the tuning runs in
    `runs_dir` (seed 0, LR without a seed, 24 slices; records of other runs are passed over),
    one line per (model, `r`, pacer, index) in D054's order with D062's keys. Refused unless
    every line D054 asks for is there once and `check_path` lists its run as identical, with the
    Go replay table that the record names. The file is written once."""
    out = repo / pacing.PACING_TRIALS
    if out.exists():
        raise FileExistsError(f"{out} exists; it is written once")
    check = json.loads(check_path.read_text(encoding="utf-8"))
    checked = {run_key(run): run for run in check["runs"]}
    found: dict[tuple[str, float, str, int], dict[str, Any]] = {}
    for path in sorted(runs_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["slices"] != pacing.SLICES[0] or record["seed"] not in (None, 0):
            continue
        if sorted(record) != sorted(pacing.TRIAL_KEYS):
            raise ValueError(f"{path}: keys {sorted(record)}; expected {pacing.TRIAL_KEYS}")
        key = (record["model"], record["r"], record["pacer"], record["index"])
        if key in found:
            raise ValueError(f"{path}: a second record of {key}")
        run = checked.get(run_key(record))
        if run is None or not run["identical"] or run["go"] != record["replay_sha256"]:
            raise ValueError(f"{path}: {check_path} does not list its run as identical")
        found[key] = record
    expected = pacing.expected_trials()
    if set(found) != set(expected):
        absent, extra = set(expected) - set(found), set(found) - set(expected)
        raise ValueError(f"{runs_dir}: missing {sorted(absent)}; not expected {sorted(extra)}")
    lines = [{k: found[key][k] for k in pacing.TRIAL_KEYS} for key in expected]
    out.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(line) + "\n" for line in lines)
    out.write_text(text, encoding="utf-8", newline="\n")
    return lines
