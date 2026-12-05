"""The pipeline's steps that read its tables: `compare-scores` and the four statistics steps
(D074, D075, D087). Each runs as a child process of the pipeline, checks every table it reads
against its header and against the tables and records it must come from, and writes one JSON
file into the output directory. Opens no Parquet file.
"""

from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from bidding_lab import compare, ingest, pacing, pipeline, serving, tables
from bidding_lab import hypotheses as hy
from bidding_lab.anchor import write_json
from bidding_lab.data import sha256_file
from bidding_lab.pipeline import GO, INT8, PYTHON, SCORES_DIRS, Role, load
from bidding_lab.versions import check_versions

ROWS_COLUMNS = ("timestamp", "campaign", "cost", "cpo", "y")
REPLAY_COLUMNS = ("day", "campaign", "budget", "utility", "value", "spend", "tau", "binding")
ROLES = {r.name: r for r in (pipeline.VALIDATION, pipeline.TEST)}

Float32Array = npt.NDArray[np.float32]


class StepRefused(ValueError):
    """A table read by a step does not come from the tables or records it must."""


def compare_scores(
    repo: Path, rows: Path, python_dir: Path, go_dir: Path, files: Sequence[str], out: Path
) -> None:
    """The step `compare-scores`: Go's scores of record against Python's for each float32 graph
    of `files`, per output, by `compare.compared_graphs`, into `out`; no record is changed."""
    check_versions()
    graphs = serving.graphs_of_record(load(repo / serving.EXPORTS))
    unknown = [f for f in files if f not in graphs or f.endswith(".int8.onnx")]
    if unknown:
        raise StepRefused(f"{unknown}: not float32 graphs of {serving.EXPORTS}")
    result = compare.compared_graphs(python_dir, go_dir, {f: graphs[f] for f in files})
    rows_sha256 = tables.read_header(rows)[1]
    if result["rows_table"] != rows_sha256:
        raise StepRefused(f"the scores come from rows table {result['rows_table']}, not {rows}")
    write_json(out, result)


def role_rows(out_dir: Path, role: Role) -> tuple[hy.Rows, str]:
    """`hy.Rows` from the rows and labels tables of the role, and the rows table's SHA-256."""
    rows = tables.read_table(out_dir / f"rows-{role.name}", "rows", tables.ROWS, ROWS_COLUMNS)
    labels = tables.read_table(out_dir / f"labels-{role.name}", "labels", ingest.LABELS)
    if labels.meta.get("rows") != rows.sha256:
        raise StepRefused(f"labels-{role.name} names rows table {labels.meta.get('rows')}")
    c = rows.columns
    found = hy.Rows(
        timestamp=c["timestamp"],
        campaign=c["campaign"],
        cost=c["cost"],
        cpo=c["cpo"],
        y=c["y"],
        click=labels.columns["click"],
        ua_weight=labels.columns["ua_weight"],
    )
    return found, rows.sha256


def read_scores(
    directory: Path,
    keys: Sequence[hy.ScoreKey],
    record: dict[str, tuple[str, list[str]]],
    rows_sha256: str,
    n: int,
    scorer: str,
    skip: Callable[[str], bool],
) -> dict[str, dict[str, Float32Array]]:
    """The outputs `keys` names of each graph's scores table of record by `scorer`, scored from
    the rows table `rows_sha256` (D055, D072), except graphs that `skip` leaves out."""
    wanted: dict[str, list[str]] = {}
    for file, output in keys:
        if not skip(file):
            wanted.setdefault(file, []).append(output)
    found: dict[str, dict[str, Float32Array]] = {}
    for file, outputs in wanted.items():
        sha256, recorded = record[file]
        schema = [(o, "float32", ("n",)) for o in recorded]
        table = tables.read_table(directory / Path(file).stem, "scores", schema, outputs)
        meta = table.meta
        found_meta = tuple(meta[k] for k in ("graph", "graph_sha256", "batch", "scorer", "rows"))
        if found_meta != (file, sha256, serving.BATCH, scorer, rows_sha256):
            raise StepRefused(
                f"{directory / Path(file).stem}: not {scorer}'s scores of record of {file} on "
                f"rows table {rows_sha256}"
            )
        if table.columns[outputs[0]].shape != (n,):
            raise StepRefused(f"{directory / Path(file).stem}: not {n} rows")
        found[file] = table.columns
    return found


def read_replays(
    repo: Path,
    out_dir: Path,
    role: Role,
    rows_sha256: str,
    not_computed: Collection[str],
) -> dict[hy.ReplayKey, hy.Replay]:
    """The 132 replay tables of the stage `replay`, each checked against what it must have read:
    the role's rows table, Go's scores tables of its model and seed, the role's plan table of
    `records/plan.json` at its slices, `config/pacing.json` and the selected configuration."""
    graphs = hy.Graphs.from_selection(load(repo / pipeline.SELECTION))
    selected = load(repo / pacing.PACING)["selected"]
    config_sha256 = sha256_file(repo / pacing.CONFIG)
    plans = {s: pipeline.plan_sha256(repo, role, s) for s in pacing.SLICES}
    found: dict[hy.ReplayKey, hy.Replay] = {}
    for key in hy.replay_keys():
        model, seed, r, pacer, slices = key
        if model in not_computed:
            continue
        index = pipeline.pacer_index(selected, model, r, pacer)
        name = pipeline.replay_name(model, seed, r, pacer, index, slices)
        directory = out_dir / pipeline.REPLAYS_DIR / name
        table = tables.read_table(directory, "replay", pacing.replay_schema(pacer), REPLAY_COLUMNS)
        scores = [
            tables.read_header(out_dir / SCORES_DIRS[GO] / Path(f).stem)[1]
            for f in pipeline.model_graphs(graphs, model, seed)
        ]
        meta = table.meta
        expected = {
            "model": model,
            "seed": seed,
            "r": r,
            "pacer": pacer,
            "index": index,
            "slices": slices,
            "replayer": "go",
            "rows_sha256": rows_sha256,
            "scores_sha256": scores,
            "plan_sha256": plans[slices],
            "config_sha256": config_sha256,
        }
        wrong = {k: meta.get(k) for k, v in expected.items() if meta.get(k) != v}
        if wrong:
            raise StepRefused(f"{name}: meta {wrong}; expected {expected}")
        c = table.columns
        found[key] = hy.Replay(
            day=c["day"],
            campaign=c["campaign"],
            budget=c["budget"],
            utility=c["utility"],
            value=c["value"],
            spend=c["spend"],
            tau=c["tau"],
            binding=c["binding"],
            totals=meta["totals"],
        )
    return found


def statistics(
    stage: str,
    repo: Path,
    role: Role,
    out_dir: Path,
    replicates: int,
    not_computed: dict[str, Collection[str]],
) -> None:
    """One statistics step of D074: reads and checks its tables, calls its function of
    `hypotheses` (which opens no file) and writes `<stage>.json`. `not_computed` holds, per
    kind of table (`python`, `go`, `int8`), the models S8 left without them."""
    check_versions()
    rows, rows_sha256 = role_rows(out_dir, role)
    n = rows.timestamp.shape[0]
    graphs = hy.Graphs.from_selection(load(repo / pipeline.SELECTION))
    record = serving.graphs_of_record(load(repo / serving.EXPORTS))
    python_nc, go_nc, int8_nc = (not_computed.get(k, ()) for k in (PYTHON, GO, INT8))

    def scores(scorer: str, models: Collection[str], int8: Collection[str] = ()) -> Any:
        def skip(file: str) -> bool:
            left = int8 if file.endswith(".int8.onnx") else models
            return pipeline.model_of(file) in left

        keys = hy.score_keys(stage, graphs)
        directory = out_dir / SCORES_DIRS[scorer]
        return read_scores(directory, keys, record, rows_sha256, n, scorer, skip)

    part: dict[str, Any]
    if stage == "stats-h1":
        part = hy.stats_h1(
            rows, scores(PYTHON, python_nc, int8_nc), graphs, replicates, python_nc, int8_nc
        )
    elif stage == "stats-h2":
        part = hy.stats_h2(rows, scores(PYTHON, python_nc), graphs, replicates, python_nc)
    elif stage == "stats-h3":
        y_bar = load(repo / pacing.CONFIG)["y_bar"]
        comparison = out_dir / pipeline.COMPARE_FILE
        compared = set(hy.MODELS) - set(python_nc) - set(go_nc)
        if compared and not comparison.exists():
            raise StepRefused(f"{comparison} is missing; the stage compare-scores ran")
        differ = bool(compared) and load(comparison)["equal"] is False
        go = scores(GO, go_nc) if differ else None
        part = hy.stats_h3(
            rows, scores(PYTHON, python_nc), graphs, y_bar, replicates, python_nc, go, go_nc
        )
    elif stage == "stats-pacing":
        replays = read_replays(repo, out_dir, role, rows_sha256, go_nc)
        part = hy.stats_pacing(rows, replays, replicates, go_nc)
    else:
        raise ValueError(f"{stage!r}: expected one of {pipeline.STATISTICS}")
    write_json(out_dir / f"{stage}.json", part)


# The dry run's known answers against M4 on the validation rows (plan M5.3; D087).


def columns_of(directory: Path) -> dict[str, tuple[str, list[int], str]]:
    """Each column's dtype, shape and SHA-256 from a table's header."""
    header, _ = tables.read_header(directory)
    return {c["name"]: (c["dtype"], c["shape"], c["sha256"]) for c in header["columns"]}


def differing_columns(found: Path, m4: Path) -> list[str]:
    a, b = columns_of(found), columns_of(m4)
    return sorted(name for name in a.keys() | b.keys() if a.get(name) != b.get(name))


def check_dry_run(repo: Path, dry_dir: Path, m4_dir: Path) -> dict[str, Any]:
    """The dry run's tables against M4's of the same validation rows, column by column by the
    SHA-256 their headers hold (header SHA-256 differ, since the metas name other inputs): the
    rows table; the 32 Python and 16 Go scores tables; the 132 replay tables, `multiplier`
    reported apart (D053's update); the seed-0 totals at 24 slices against the utilities of
    `records/pacing.json` as float64 values; each int8 graph's largest difference from its
    float32 graph against `records/exports.json`. Returns the differences found, by check."""
    role = pipeline.VALIDATION
    graphs = hy.Graphs.from_selection(load(repo / pipeline.SELECTION))
    found: dict[str, Any] = {}
    found["rows"] = differing_columns(dry_dir / f"rows-{role.name}", m4_dir / pacing.ROWS_TABLE)
    scores: dict[str, list[str]] = {}
    for file, _, is_int8 in pipeline.graph_list(graphs):
        for scorer in (PYTHON, GO) if not is_int8 else (PYTHON,):
            stem = Path(file).stem
            name = f"{SCORES_DIRS[scorer]}/{stem}"
            differ = differing_columns(dry_dir / name, m4_dir / SCORES_DIRS[scorer] / stem)
            if differ:
                scores[name] = differ
    found["scores"] = scores
    selected = load(repo / pacing.PACING)["selected"]
    replays: dict[str, list[str]] = {}
    multipliers: list[str] = []
    totals: dict[str, Any] = {}
    for model, seed, r, pacer, slices in hy.replay_keys():
        index = pipeline.pacer_index(selected, model, r, pacer)
        name = pipeline.replay_name(model, seed, r, pacer, index, slices)
        directory = dry_dir / pipeline.REPLAYS_DIR / name
        differ = differing_columns(directory, m4_dir / pipeline.REPLAYS_DIR / name)
        if "multiplier" in differ:
            multipliers.append(name)
        if [d for d in differ if d != "multiplier"]:
            replays[name] = [d for d in differ if d != "multiplier"]
        if seed in (None, 0) and slices == 24:
            utility = tables.read_header(directory)[0]["meta"]["totals"]["utility"]
            recorded = selected[model][str(r)][pacer]["utility"]
            if utility != recorded:
                totals[name] = {"dry_run": utility, "records/pacing.json": recorded}
    found |= {"replays": replays, "multipliers_differ": multipliers, "totals": totals}
    record = {
        Path(g["model_file"]).stem: g["int8_float32"]
        for g in load(repo / serving.EXPORTS)["agreement"]["graphs"]
        if "int8_float32" in g
    }
    int8_found: dict[str, Any] = {}
    for file, _, is_int8 in pipeline.graph_list(graphs):
        if is_int8:
            continue
        stem = Path(file).stem
        f32 = tables.read_header(dry_dir / SCORES_DIRS[PYTHON] / stem)[0]
        outputs = [c["name"] for c in f32["columns"]]
        schema = [(o, "float32", ("n",)) for o in outputs]
        a = tables.read_table(dry_dir / SCORES_DIRS[PYTHON] / stem, "scores", schema)
        b = tables.read_table(dry_dir / SCORES_DIRS[PYTHON] / f"{stem}.int8", "scores", schema)
        for o in outputs:
            largest = serving.largest(b.columns[o], a.columns[o])[0]
            if largest != record[stem][o]["largest_difference"]:
                expected = record[stem][o]["largest_difference"]
                int8_found[f"{stem} {o}"] = {"dry_run": largest, "records/exports.json": expected}
    found["int8_largest_difference"] = int8_found
    found["equal"] = not any(v for k, v in found.items() if k != "multipliers_differ")
    return found
