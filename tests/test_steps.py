"""The checks of the pipeline's table-reading steps and of the dry run against M4 (D087)."""

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from bidding_lab import hypotheses as hy
from bidding_lab import ingest, pacing, pipeline, serving, steps, tables
from bidding_lab.anchor import write_json
from bidding_lab.data import sha256_file

GRAPHS = hy.Graphs(lr=2, ctr=5, cvr=7, esmm=3)
ROLE = pipeline.VALIDATION
N = 4
ESMM0 = GRAPHS.file(hy.ESMM, 0)
KEY = (hy.LR, None, 0.5, hy.PID, 24)
INDEX = 23


def write_rows(directory: Path, cost: float = 1.0) -> str:
    t = np.array([19, 19, 20, 21]) * pacing.DAY
    return pacing.write_rows(
        directory,
        np.ones((N, 11), dtype=np.int64),
        t,
        np.arange(N),
        np.full(N, cost),
        np.full(N, 2.0),
        np.array([0, 1, 0, 1], dtype=np.int8),
        {},
    )


def write_scores(
    directory: Path, rows: str, scorer: str = "python", change: dict[str, Any] | None = None
) -> str:
    meta = {"graph": ESMM0, "graph_sha256": "ab" * 32, "rows": rows, "batch": serving.BATCH}
    columns = [(o, np.full(N, 0.1 * (k + 1), dtype=np.float32)) for k, o in enumerate(OUTPUTS)]
    return tables.write_table(
        directory, "scores", columns, {**meta, "scorer": scorer, **(change or {})}
    )


OUTPUTS = ["pctr", "pcvr", "pctcvr"]


@pytest.fixture
def run(tmp_path: Path) -> dict[str, Any]:
    """A repository of records and an output directory with a rows, a labels and a scores
    table, and LR's pid replay at r 0.5 on 24 slices."""
    repo, out = tmp_path / "repo", tmp_path / "out"
    write_json(
        repo / pipeline.SELECTION,
        {"lr": {"index": 2}, "prod": {"ctr_index": 5, "cvr_index": 7}, "esmm": {"index": 3}},
    )
    graphs = [
        {
            "model_file": Path(file).stem.removesuffix(".int8") + ".pt",
            "outputs": OUTPUTS if model == hy.ESMM else ["p"],
            "float32": {"file": file, "sha256": "ab" * 32},
            "int8": {"file": file.replace(".onnx", ".int8.onnx"), "sha256": "cd" * 32},
        }
        for file, model, int8 in pipeline.graph_list(GRAPHS)
        if not int8
    ]
    write_json(repo / serving.EXPORTS, {"graphs": graphs})
    (repo / "config").mkdir()
    (repo / pacing.CONFIG).write_text("{}\n", encoding="utf-8")
    selected = {
        m: {str(r): {"pid": {"index": INDEX}, "dual": {"index": 9}} for r in (0.25, 0.5)}
        for m in hy.MODELS
    }
    write_json(repo / pacing.PACING, {"selected": selected})
    plans = [{"plan_days": [0, 18], "slices": s, "header_sha256": f"{s:064x}"} for s in (24, 96)]
    write_json(repo / pacing.PLAN_RECORD, {"plans": plans})
    rows = write_rows(out / "rows-validation")
    labels: list[tuple[str, npt.NDArray[Any]]] = [
        ("click", np.ones(N, dtype=np.int8)),
        ("ua_weight", np.zeros(N)),
    ]
    tables.write_table(out / "labels-validation", "labels", labels, {"rows": rows})
    write_scores(out / "scores-python" / Path(ESMM0).stem, rows)
    go = write_scores(out / "scores-go" / Path(GRAPHS.file(hy.LR, None)).stem, rows, "go")
    meta = {
        "model": "lr",
        "seed": None,
        "r": 0.5,
        "pacer": "pid",
        "index": INDEX,
        "slices": 24,
        "replayer": "go",
        "rows_sha256": rows,
        "scores_sha256": [go],
        "plan_sha256": f"{24:064x}",
        "config_sha256": sha256_file(repo / pacing.CONFIG),
        "totals": {"utility": 1.5},
    }
    write_replay(
        out / pipeline.REPLAYS_DIR / pipeline.replay_name("lr", None, 0.5, "pid", 23, 24), meta
    )
    return {"repo": repo, "out": out, "rows": rows, "replay_meta": meta}


def write_replay(directory: Path, meta: dict[str, Any], multiplier: float = 1.0) -> str:
    m, s = 2, 24
    columns: list[tuple[str, Any]] = []
    for name, dtype, shape in pacing.replay_schema("pid"):
        size = [m if d == "m" else s if d == "S" else d for d in shape]
        value = multiplier if name == "multiplier" else 1
        columns.append((name, np.full(size, value, dtype=dtype)))
    return tables.write_table(directory, "replay", columns, meta)


def read(run: dict[str, Any], scorer: str = "python") -> Any:
    record = serving.graphs_of_record(json.loads((run["repo"] / serving.EXPORTS).read_text()))
    keys = [(ESMM0, "pcvr"), (ESMM0, "pctr")]
    directory = run["out"] / pipeline.SCORES_DIRS[scorer]
    return steps.read_scores(directory, keys, record, run["rows"], N, scorer, lambda f: False)


def test_a_step_keeps_only_the_outputs_it_uses(run: dict[str, Any]) -> None:
    found = read(run)
    assert list(found) == [ESMM0] and sorted(found[ESMM0]) == ["pctr", "pcvr"]
    assert found[ESMM0]["pcvr"].tolist() == np.full(N, 0.2, dtype=np.float32).tolist()


@pytest.mark.parametrize(
    "change",
    [{"rows": "0" * 64}, {"graph_sha256": "ef" * 32}, {"scorer": "go"}, {"batch": 256}],
)
def test_a_scores_table_from_other_rows_graph_scorer_or_batch_is_refused(
    run: dict[str, Any], change: dict[str, Any]
) -> None:
    directory = run["out"] / "scores-python" / Path(ESMM0).stem
    shutil.rmtree(directory)
    meta = {k: v for k, v in change.items() if k != "scorer"}
    write_scores(directory, run["rows"], change.get("scorer", "python"), meta)
    with pytest.raises(steps.StepRefused, match="scores of record"):
        read(run)


def test_a_changed_column_of_a_column_not_kept_is_refused(run: dict[str, Any]) -> None:
    file = run["out"] / "scores-python" / Path(ESMM0).stem / "pctcvr.bin"
    file.write_bytes(np.zeros(N, dtype=np.float32).tobytes())
    with pytest.raises(tables.TableRefused, match="pctcvr.bin"):
        read(run)


def test_the_labels_must_name_the_rows_table(run: dict[str, Any]) -> None:
    rows, sha256 = steps.role_rows(run["out"], ROLE)
    assert sha256 == run["rows"] and rows.click.tolist() == [1] * N
    shutil.rmtree(run["out"] / "rows-validation")
    write_rows(run["out"] / "rows-validation", cost=2.0)
    with pytest.raises(steps.StepRefused, match="names rows table"):
        steps.role_rows(run["out"], ROLE)


def replays(run: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(hy, "replay_keys", lambda: [KEY])
    monkeypatch.setattr(pipeline, "plan_sha256", lambda repo, role, s: f"{s:064x}")
    return steps.read_replays(run["repo"], run["out"], ROLE, run["rows"], ())


def test_a_replay_is_read_with_its_totals(
    run: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    found = replays(run, monkeypatch)
    assert list(found) == [KEY] and found[KEY].totals == {"utility": 1.5}
    assert found[KEY].binding.dtype == np.uint8 and found[KEY].day.tolist() == [1, 1]


@pytest.mark.parametrize(
    "change",
    [
        {"plan_sha256": f"{96:064x}"},
        {"index": 22},
        {"rows_sha256": "0" * 64},
        {"scores_sha256": ["0" * 64]},
        {"config_sha256": "0" * 64},
        {"replayer": "python"},
    ],
)
def test_a_replay_of_other_inputs_is_refused(
    run: dict[str, Any], monkeypatch: pytest.MonkeyPatch, change: dict[str, Any]
) -> None:
    name = pipeline.replay_name("lr", None, 0.5, "pid", INDEX, 24)
    shutil.rmtree(run["out"] / pipeline.REPLAYS_DIR / name)
    write_replay(run["out"] / pipeline.REPLAYS_DIR / name, {**run["replay_meta"], **change})
    with pytest.raises(steps.StepRefused, match="meta"):
        replays(run, monkeypatch)


def test_the_check_against_m4_reports_each_differing_column(
    run: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hy, "replay_keys", lambda: [KEY])
    monkeypatch.setattr(pipeline, "graph_list", lambda graphs: [(ESMM0, hy.ESMM, False)])
    out, m4 = run["out"], tmp_path / "m4"
    name = pipeline.replay_name("lr", None, 0.5, "pid", INDEX, 24)
    shutil.copytree(out / "rows-validation", m4 / pacing.ROWS_TABLE)
    shutil.copytree(out / "scores-python", m4 / "scores-python")
    write_scores(out / "scores-python" / f"{Path(ESMM0).stem}.int8", run["rows"])
    write_scores(out / "scores-go" / Path(ESMM0).stem, run["rows"], "go")
    shutil.copytree(out / "scores-go", m4 / "scores-go")
    write_replay(m4 / pipeline.REPLAYS_DIR / name, {}, multiplier=1.0)
    selected = json.loads((run["repo"] / pacing.PACING).read_text())["selected"]
    selected["lr"]["0.5"]["pid"]["utility"] = 1.5
    write_json(run["repo"] / pacing.PACING, {"selected": selected})
    differences = {o: {"largest_difference": 0.0} for o in OUTPUTS}
    agreement = {"graphs": [{"model_file": "final-esmm-3-seed0.pt", "int8_float32": differences}]}
    exports = json.loads((run["repo"] / serving.EXPORTS).read_text())
    write_json(run["repo"] / serving.EXPORTS, {**exports, "agreement": agreement})
    found = steps.check_dry_run(run["repo"], out, m4)
    assert found["equal"] is True, found
    # Broken variants: one column, the multiplier alone, a total, an int8 difference.
    shutil.rmtree(m4 / "rows-validation")
    write_rows(m4 / "rows-validation", cost=2.0)
    shutil.rmtree(m4 / pipeline.REPLAYS_DIR / name)
    write_replay(m4 / pipeline.REPLAYS_DIR / name, {}, multiplier=1.5)
    selected["lr"]["0.5"]["pid"]["utility"] = 1.25
    write_json(run["repo"] / pacing.PACING, {"selected": selected})
    differences["pcvr"]["largest_difference"] = 0.5
    write_json(run["repo"] / serving.EXPORTS, {**exports, "agreement": agreement})
    found = steps.check_dry_run(run["repo"], out, m4)
    assert found["rows"] == ["cost"] and found["replays"] == {}
    assert found["multipliers_differ"] == [name]
    assert found["totals"] == {name: {"dry_run": 1.5, "records/pacing.json": 1.25}}
    assert list(found["int8_largest_difference"]) == ["final-esmm-3-seed0 pcvr"]
    assert found["equal"] is False


def test_the_ingest_labels_schema_is_the_steps() -> None:
    assert [name for name, _, _ in ingest.LABELS] == ["click", "ua_weight"]
