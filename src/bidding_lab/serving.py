"""ONNX and int8 exports, scores of record and S7's agreement of torch and ONNX Runtime
(METHODS 11; PREREGISTRATION 5, 6 and S7; D035, D055, D057).

`export` writes the float32 graph of every frozen model named in `records/finals.json` and its
int8 version, and `records/exports.json` with each graph's SHA-256 and operator counts. `score`
scores the rows of a rows table with the session of record into one scores table per graph.
`agree` compares, on every row, torch's stored validation predictions with Python's float32
scores of record and adds the result to `records/exports.json`. Graphs and scores stay outside
the repository (DATA.md).
"""

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

from bidding_lab import models, tables
from bidding_lab.anchor import utc_now, write_json
from bidding_lab.data import sha256_file
from bidding_lab.selection import FINALS_SUMMARY

EXPORTS = Path("records/exports.json")
# D055: rows per call of every score of record, Python's and Go's.
BATCH = 16_384
# PREREGISTRATION S7.
TOLERANCE = 1e-5
EXIT_S7 = 4
FLOAT32, INT8 = "float32", "int8"

Float32Array = npt.NDArray[np.float32]
Int64Array = npt.NDArray[np.int64]


def checked_sha256(path: Path, expected: str) -> str:
    found = sha256_file(path)
    if found != expected:
        raise ValueError(f"{path}: SHA-256 {found}; its record has {expected}")
    return found


def graph_file(model_file: str, kind: str) -> str:
    """`final-esmm-38-seed0.pt` gives `final-esmm-38-seed0.onnx` and
    `final-esmm-38-seed0.int8.onnx`; the scores table of a graph takes the graph's stem."""
    stem = Path(model_file).stem
    return f"{stem}.onnx" if kind == FLOAT32 else f"{stem}.int8.onnx"


def operator_counts(path: Path) -> dict[str, int]:
    """How many nodes of each operator type the graph holds, by type name."""
    graph = onnx.load(str(path)).graph
    return dict(sorted(Counter(node.op_type for node in graph.node).items()))


def described(path: Path) -> dict[str, Any]:
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "operators": operator_counts(path),
    }


def quantize(source: Path, target: Path) -> None:
    """D055: the registered call with int8 weights, every other argument at its default and no
    pre-processing step."""
    quantize_dynamic(source, target, weight_type=QuantType.QInt8)


def export(
    repo: Path, models_dir: Path, graphs_dir: Path, versions: dict[str, str], commit: str
) -> None:
    """Every model file of `records/finals.json` (the 15 final networks and LR's selected trial),
    its SHA-256 checked, exported by `models.export_onnx` and quantized by `quantize`. A
    quantization that raises is recorded for LR, which then has no int8 graph, and stops the
    export for a network (D055)."""
    finals = json.loads((repo / FINALS_SUMMARY).read_text(encoding="utf-8"))
    graphs_dir.mkdir(parents=True, exist_ok=True)
    graphs = []
    for name in sorted(n for n in finals["files"] if n.endswith(".pt")):
        source = models_dir / name
        sha256 = checked_sha256(source, finals["files"][name])
        model = models.load(source)
        if not isinstance(model, models.DeepFM | models.ESMM | models.LR):
            raise TypeError(f"{source}: a {type(model).__name__}; expected a model of models.KINDS")
        path = graphs_dir / graph_file(name, FLOAT32)
        models.export_onnx(model, path)
        entry: dict[str, Any] = {
            "model_file": name,
            "model_sha256": sha256,
            "kind": model.kind,
            "outputs": models.output_names(model),
            FLOAT32: described(path),
        }
        int8_path = graphs_dir / graph_file(name, INT8)
        try:
            quantize(path, int8_path)
        except Exception as error:
            if model.kind != models.LR.kind:
                raise
            entry[INT8] = {"error": f"{type(error).__name__}: {error}"}
        else:
            entry[INT8] = described(int8_path)
        graphs.append(entry)
    write_json(
        repo / EXPORTS,
        {
            "finals_sha256": sha256_file(repo / FINALS_SUMMARY),
            "graphs": graphs,
            "versions": versions,
            "commit": commit,
            "utc": utc_now(),
        },
    )


# Scores of record (D055).


def session_of_record(graph: bytes) -> ort.InferenceSession:
    """D055: CPU execution provider only, one intra-op and one inter-op thread, sequential
    execution, every graph optimisation, no other option."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"])


def score_rows(session: Any, x: Int64Array, batch: int = BATCH) -> dict[str, Float32Array]:
    """Every output of the graph on the rows of `x` in order, in calls of `batch` rows from the
    first row, the last partial call kept, joined in row order. Any other batch is refused: a
    row's int8 score depends on the rows scored with it (D055)."""
    if batch != BATCH:
        raise ValueError(f"batch {batch}: scores of record take {BATCH} rows per call (D055)")
    names = [o.name for o in session.get_outputs()]
    parts: dict[str, list[Float32Array]] = {name: [] for name in names}
    for start in range(0, x.shape[0], batch):
        chunk = x[start : start + batch]
        for name, out in zip(names, session.run(names, {models.ONNX_INPUT: chunk}), strict=True):
            if out.dtype != np.float32 or out.shape != (chunk.shape[0],):
                raise ValueError(f"output {name}: {out.dtype} {out.shape}; expected float32 [n]")
            parts[name].append(out)
    return {name: np.concatenate(p) for name, p in parts.items()}


def graphs_of_record(record: dict[str, Any]) -> dict[str, tuple[str, list[str]]]:
    """Every graph file `export` wrote, with its SHA-256 and output names."""
    found = {}
    for graph in record["graphs"]:
        for kind in (FLOAT32, INT8):
            if "file" in graph[kind]:
                found[graph[kind]["file"]] = (graph[kind]["sha256"], graph["outputs"])
    return found


def scores_meta(file: str, sha256: str, rows: str, versions: dict[str, str]) -> dict[str, Any]:
    return {
        "graph": file,
        "graph_sha256": sha256,
        "rows": rows,
        "batch": BATCH,
        "scorer": "python",
        "versions": versions,
    }


def score(
    repo: Path,
    graphs_dir: Path,
    rows_dir: Path,
    scores_dir: Path,
    versions: dict[str, str],
    only: Sequence[str] = (),
) -> list[str]:
    """Scores of record of every graph in `records/exports.json`, or of the graph files `only`
    names, each checked against its SHA-256, into `<scores_dir>/<graph stem>`. A table already
    written for the same graph, rows and versions is kept, so a job split by graphs resumes;
    one written otherwise is refused. Returns the graph files scored."""
    graphs = graphs_of_record(json.loads((repo / EXPORTS).read_text(encoding="utf-8")))
    unknown = sorted(set(only) - set(graphs))
    if unknown:
        raise ValueError(f"{unknown}: not graphs of {EXPORTS}")
    rows = tables.read_table(rows_dir, "rows", tables.ROWS)
    x = rows.columns["x"]
    scored = []
    for file in only or sorted(graphs):
        sha256, outputs = graphs[file]
        meta = scores_meta(file, sha256, rows.sha256, versions)
        target = scores_dir / Path(file).stem
        if target.exists():
            if tables.read_header(target)[0]["meta"] != meta:
                raise FileExistsError(f"{target} holds other scores than {file} on {rows_dir}")
            continue
        data = (graphs_dir / file).read_bytes()
        found = hashlib.sha256(data).hexdigest()
        if found != sha256:
            raise ValueError(f"{graphs_dir / file}: SHA-256 {found}; {EXPORTS} has {sha256}")
        out = score_rows(session_of_record(data), x)
        if list(out) != outputs:
            raise ValueError(f"{file}: outputs {list(out)}; {EXPORTS} has {outputs}")
        tables.write_table(target, "scores", list(out.items()), meta)
        scored.append(file)
    return scored


def read_scores(
    scores_dir: Path, file: str, sha256: str, outputs: list[str], scorer: str = "python"
) -> tables.Table:
    """The scores table of `file`, refused unless it holds the scores of record of that graph
    by `scorer`, `python` or `go`."""
    table = tables.read_table(
        scores_dir / Path(file).stem, "scores", [(o, "float32", ("n",)) for o in outputs]
    )
    meta = table.meta
    if (meta["graph"], meta["graph_sha256"], meta["batch"], meta["scorer"]) != (
        file,
        sha256,
        BATCH,
        scorer,
    ):
        raise tables.TableRefused(
            f"{scores_dir / Path(file).stem}: not the scores of record of {file} by {scorer}"
        )
    return table


def checked_predictions(models_dir: Path, name: str, sha256: str) -> Float32Array:
    """torch's stored validation predictions, refused unless their SHA-256 is the record's."""
    checked_sha256(models_dir / name, sha256)
    out: Float32Array = np.load(models_dir / name, allow_pickle=False)
    return out


def largest(a: Float32Array, b: Float32Array) -> tuple[float, int]:
    """The largest `|a - b|` in float64 and the number of rows above TOLERANCE; a NaN difference
    counts as above."""
    difference = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return float(difference.max(initial=0.0)), int((~(difference <= TOLERANCE)).sum())


def agree(
    repo: Path, models_dir: Path, scores_dir: Path, versions: dict[str, str], commit: str
) -> int:
    """S7: for each float32 graph and each output, every row of Python's scores of record within
    TOLERANCE of torch's stored prediction (D055); beside it, without a rule, the largest
    difference of each int8 graph's scores from its float32 graph's. Every scores table must
    come from one rows table. Adds `agreement` to `records/exports.json`; returns 0, or EXIT_S7
    when a row is outside TOLERANCE."""
    record = json.loads((repo / EXPORTS).read_text(encoding="utf-8"))
    if sha256_file(repo / FINALS_SUMMARY) != record["finals_sha256"]:
        raise ValueError(f"{FINALS_SUMMARY} changed after {EXPORTS} was written")
    files = json.loads((repo / FINALS_SUMMARY).read_text(encoding="utf-8"))["files"]
    rows: set[tuple[str, int]] = set()
    results = []
    for graph in record["graphs"]:
        outputs = graph["outputs"]
        name = f"{Path(graph['model_file']).stem}.npy"
        expected = checked_predictions(models_dir, name, files[name])
        f32 = read_scores(scores_dir, graph[FLOAT32]["file"], graph[FLOAT32]["sha256"], outputs)
        n = f32.columns[outputs[0]].shape[0]
        rows.add((f32.meta["rows"], n))
        expected = expected.reshape(len(outputs), -1)
        if expected.shape[1] != n:
            raise ValueError(f"{name}: {expected.shape[1]} rows per output; the scores have {n}")
        torch_float32 = {}
        for k, output in enumerate(outputs):
            difference, above = largest(expected[k], f32.columns[output])
            torch_float32[output] = {
                "largest_difference": difference,
                "rows_above": above,
                "passed": above == 0,
            }
        result: dict[str, Any] = {
            "model_file": graph["model_file"],
            "predictions_sha256": files[name],
            "scores_sha256": {FLOAT32: f32.sha256},
            "torch_float32": torch_float32,
        }
        if "file" in graph[INT8]:
            q = read_scores(scores_dir, graph[INT8]["file"], graph[INT8]["sha256"], outputs)
            rows.add((q.meta["rows"], q.columns[outputs[0]].shape[0]))
            result["scores_sha256"][INT8] = q.sha256
            result["int8_float32"] = {
                output: {"largest_difference": largest(q.columns[output], f32.columns[output])[0]}
                for output in outputs
            }
        results.append(result)
    if len(rows) != 1:
        raise ValueError(f"the scores tables come from {len(rows)} rows tables; expected one")
    ((rows_table, n),) = rows
    passed = all(o["passed"] for r in results for o in r["torch_float32"].values())
    record["agreement"] = {
        "rows_table": rows_table,
        "rows": n,
        "tolerance": TOLERANCE,
        "passed": passed,
        "graphs": results,
        "versions": versions,
        "commit": commit,
        "utc": utc_now(),
    }
    write_json(repo / EXPORTS, record)
    return 0 if passed else EXIT_S7
