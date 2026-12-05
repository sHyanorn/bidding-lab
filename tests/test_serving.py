import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt
import onnx
import onnxruntime as ort
import pytest
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from bidding_lab import cli, models, serving, tables, train, versions
from bidding_lab.anchor import write_json
from bidding_lab.data import sha256_file
from bidding_lab.models import ESMM, LR, DeepFM
from bidding_lab.selection import FINALS_SUMMARY
from bidding_lab.versions import installed_versions

SIZES = [5, 3, 4, 2, 6, 3, 2, 4, 3, 5, 24]
# One full call of the scorer and a partial one.
N = serving.BATCH + 5
COMMIT = "0" * 40
DEEPFM = "final-ctr-deepfm-1-seed0.pt"
NETWORK_ESMM = "final-esmm-2-seed0.pt"
LR_FILE = "trial-lr-0.pt"


def synthetic_models() -> dict[str, DeepFM | ESMM | LR]:
    """Small models with weights spread so that probabilities are away from 0.5."""
    torch.manual_seed(0)
    deepfm, esmm, lr = DeepFM(SIZES, 4, [16, 8], 0.5), ESMM(SIZES, 4, [16, 8], 0.5), LR(SIZES)
    with torch.no_grad():
        for network in (deepfm, esmm):
            for p in network.parameters():
                p.normal_(0, 0.3)
        lr.coef.normal_(0, 0.5)
        lr.intercept.fill_(-2.0)
    return {DEEPFM: deepfm, NETWORK_ESMM: esmm, LR_FILE: lr}


def rows_columns(n: int, seed: int) -> list[tuple[str, npt.NDArray[Any]]]:
    rng = np.random.default_rng(seed)
    x = np.stack([rng.integers(0, s, n) for s in SIZES], 1).astype(np.int64)
    return [
        ("x", x),
        ("timestamp", np.sort(rng.integers(19 * 86_400, 22 * 86_400, n))),
        ("campaign", rng.integers(0, 20, n)),
        ("cost", rng.random(n) * 1e-3),
        ("cpo", rng.random(n) * 10),
        ("y", (rng.random(n) < 0.05).astype(np.int8)),
    ]


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """What `export` reads and writes, as the final fits leave it: model files and their stored
    predictions at batch 16,384 from the reloaded weights (`train.fit_network`), the files'
    SHA-256 in `records/finals.json`, a rows table, then the graphs and `records/exports.json`."""
    root = tmp_path_factory.mktemp("frozen")
    (root / "m3").mkdir()
    columns = rows_columns(N, seed=1)
    x = columns[0][1]
    files = {}
    for name, model in synthetic_models().items():
        path = root / "m3" / name
        models.save(model, path)
        predictions = train.predict(models.load(path), x.astype(np.int32), serving.BATCH)
        np.save(path.with_suffix(".npy"), predictions, allow_pickle=False)
        for p in (path, path.with_suffix(".npy")):
            files[p.name] = sha256_file(p)
    write_json(root / "repo" / FINALS_SUMMARY, {"files": files})
    tables.write_table(root / "rows", "rows", columns, {"days": [19, 20, 21]})
    serving.export(root / "repo", root / "m3", root / "graphs", installed_versions(), COMMIT)
    return root


@pytest.fixture
def frozen(built: Path, tmp_path: Path) -> Path:
    shutil.copytree(built, tmp_path / "frozen")
    return tmp_path / "frozen"


def exports(root: Path) -> dict[str, Any]:
    record: dict[str, Any] = json.loads((root / "repo" / serving.EXPORTS).read_text())
    return record


def graph_entry(root: Path, model_file: str) -> dict[str, Any]:
    entry: dict[str, Any]
    (entry,) = [g for g in exports(root)["graphs"] if g["model_file"] == model_file]
    return entry


def score(root: Path) -> list[str]:
    return serving.score(
        root / "repo", root / "graphs", root / "rows", root / "scores", installed_versions()
    )


def agree(root: Path) -> int:
    return serving.agree(root / "repo", root / "m3", root / "scores", installed_versions(), COMMIT)


def moved(path: Path, output: str, delta: float) -> None:
    """Add `delta` to the graph output `output` only: its producer and consumers are renamed to
    an unmoved copy, and an Add node writes the output."""
    model = onnx.load(str(path))
    unmoved = f"{output}_unmoved"
    for node in model.graph.node:
        for field in (node.input, node.output):
            names = [unmoved if name == output else name for name in field]
            del field[:]
            field.extend(names)
    delta_name = f"{output}_delta"
    model.graph.initializer.append(
        onnx.numpy_helper.from_array(np.array(delta, dtype=np.float32), delta_name)
    )
    model.graph.node.append(onnx.helper.make_node("Add", [unmoved, delta_name], [output]))
    onnx.save(model, str(path))


def replace_graph(root: Path, model_file: str) -> None:
    """Record the float32 graph of `model_file` as it now is, as if `export` had written it."""
    record = exports(root)
    for graph in record["graphs"]:
        if graph["model_file"] == model_file:
            graph[serving.FLOAT32] = serving.described(
                root / "graphs" / graph[serving.FLOAT32]["file"]
            )
    write_json(root / "repo" / serving.EXPORTS, record)


# The commands, end to end on synthetic models.


def test_export_score_and_agree_pass_on_synthetic_models(frozen: Path) -> None:
    def run(*args: str) -> int:
        return cli.main([*args, "--repo", str(frozen / "repo")])

    record_before = exports(frozen)
    shutil.rmtree(frozen / "graphs")
    graphs, m3 = str(frozen / "graphs"), str(frozen / "m3")
    assert run("export", "--models", m3, "--graphs", graphs, "--commit", COMMIT) == 0
    record = exports(frozen)
    assert [g["model_file"] for g in record["graphs"]] == [DEEPFM, NETWORK_ESMM, LR_FILE]
    for kind in (serving.FLOAT32, serving.INT8):  # the same bytes as the first export
        assert [g[kind]["sha256"] for g in record["graphs"]] == [
            g[kind]["sha256"] for g in record_before["graphs"]
        ]
    assert [g["outputs"] for g in record["graphs"]] == [["p"], ["pctr", "pcvr", "pctcvr"], ["p"]]
    assert record["finals_sha256"] == sha256_file(frozen / "repo" / FINALS_SUMMARY)
    assert record["commit"] == COMMIT and record["versions"] == installed_versions()
    scores = str(frozen / "scores")
    assert run("score", "--graphs", graphs, "--rows", str(frozen / "rows"), "--scores", scores) == 0
    assert sorted(p.name for p in (frozen / "scores").iterdir()) == sorted(
        Path(g[k]["file"]).stem for g in record["graphs"] for k in (serving.FLOAT32, serving.INT8)
    )
    assert run("agree", "--models", m3, "--scores", scores, "--commit", COMMIT) == 0
    agreement = exports(frozen)["agreement"]
    assert agreement["passed"] and agreement["rows"] == N and agreement["tolerance"] == 1e-5
    assert agreement["rows_table"] == tables.read_header(frozen / "rows")[1]
    for result in agreement["graphs"]:
        for output in result["torch_float32"].values():
            assert output["rows_above"] == 0 and output["largest_difference"] <= 1e-5
        assert set(result["scores_sha256"]) == {serving.FLOAT32, serving.INT8}
        assert set(result["int8_float32"]) == set(result["torch_float32"])


@pytest.mark.parametrize(("model_file", "output"), [(DEEPFM, "p"), (NETWORK_ESMM, "pcvr")])
def test_a_graph_whose_output_is_moved_by_2e_5_fails_agree(
    frozen: Path, model_file: str, output: str
) -> None:
    path = frozen / "graphs" / graph_entry(frozen, model_file)[serving.FLOAT32]["file"]
    moved(path, output, 2e-5)
    replace_graph(frozen, model_file)
    score(frozen)
    assert agree(frozen) == serving.EXIT_S7
    agreement = exports(frozen)["agreement"]
    assert not agreement["passed"]
    for result in agreement["graphs"]:
        for name, found in result["torch_float32"].items():
            if (result["model_file"], name) == (model_file, output):
                assert found["rows_above"] == N and not found["passed"]
                assert found["largest_difference"] == pytest.approx(2e-5, abs=1e-6)
            else:
                assert found["passed"]


def test_a_predictions_file_with_another_sha256_is_refused(frozen: Path) -> None:
    score(frozen)
    path = frozen / "m3" / "final-esmm-2-seed0.npy"
    predictions = np.load(path)
    predictions[0, 0] += np.float32(0.25)
    np.save(path, predictions, allow_pickle=False)
    with pytest.raises(ValueError, match="final-esmm-2-seed0.npy: SHA-256"):
        agree(frozen)
    assert "agreement" not in exports(frozen)


def test_scores_that_are_not_of_record_are_refused(frozen: Path) -> None:
    score(frozen)
    table = frozen / "scores" / Path(graph_entry(frozen, DEEPFM)[serving.FLOAT32]["file"]).stem
    header = json.loads((table / tables.HEADER).read_text())
    header["meta"]["batch"] = 256
    (table / tables.HEADER).write_text(json.dumps(header, indent=2) + "\n")
    with pytest.raises(tables.TableRefused, match="not the scores of record"):
        agree(frozen)


def test_a_changed_finals_record_is_refused(frozen: Path) -> None:
    score(frozen)
    path = frozen / "repo" / FINALS_SUMMARY
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="changed after"):
        agree(frozen)


def test_a_nan_score_counts_as_a_row_above_the_tolerance() -> None:
    torch_out = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    onnx_out = np.array([0.5, np.nan, 0.5 + 2e-5], dtype=np.float32)
    largest, above = serving.largest(torch_out, onnx_out)
    assert above == 2 and np.isnan(largest)
    assert serving.largest(torch_out, torch_out) == (0.0, 0)


# Scores of record (D055).


def test_the_scorer_refuses_any_batch_other_than_16384(frozen: Path) -> None:
    graph = (frozen / "graphs" / graph_entry(frozen, DEEPFM)[serving.FLOAT32]["file"]).read_bytes()
    session = serving.session_of_record(graph)
    x = rows_columns(10, seed=2)[0][1]
    for batch in (256, 1, 16_383, 16_385):
        with pytest.raises(ValueError, match=f"batch {batch}"):
            serving.score_rows(session, x, batch)


class Recording:
    """A session that records the rows of each call and returns each row's first index."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, ...]] = []

    def get_outputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="a"), SimpleNamespace(name="b")]

    def run(self, names: list[str], feeds: dict[str, npt.NDArray[np.int64]]) -> list[Any]:
        x = feeds[models.ONNX_INPUT]
        self.calls.append(x.shape)
        return [x[:, 0].astype(np.float32), -x[:, 0].astype(np.float32)]


def test_scores_of_record_are_calls_of_16384_rows_from_the_first_row_joined_in_order() -> None:
    n = 2 * serving.BATCH + 3
    x = np.zeros((n, 11), dtype=np.int64)
    x[:, 0] = np.arange(n)
    session = Recording()
    out = serving.score_rows(session, x)
    assert session.calls == [(serving.BATCH, 11), (serving.BATCH, 11), (3, 11)]
    assert list(out) == ["a", "b"]
    assert np.array_equal(out["a"], np.arange(n, dtype=np.float32))
    assert np.array_equal(out["b"], -np.arange(n, dtype=np.float32))


def test_the_session_of_record_has_d055s_options_and_no_other(frozen: Path) -> None:
    graph = (frozen / "graphs" / graph_entry(frozen, DEEPFM)[serving.FLOAT32]["file"]).read_bytes()
    session = serving.session_of_record(graph)
    assert session.get_providers() == ["CPUExecutionProvider"]
    options, default = session.get_session_options(), ort.SessionOptions()
    set_ = {
        "intra_op_num_threads": 1,
        "inter_op_num_threads": 1,
        "execution_mode": ort.ExecutionMode.ORT_SEQUENTIAL,
        "graph_optimization_level": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }
    for name, value in set_.items():
        assert getattr(options, name) == value
    others = [
        n for n in dir(default) if not n.startswith("_") and not callable(getattr(default, n))
    ]
    assert others and set(set_) <= set(others)
    for name in set(others) - set(set_):
        assert getattr(options, name) == getattr(default, name), name


def test_score_refuses_a_graph_with_another_sha256(frozen: Path) -> None:
    path = frozen / "graphs" / graph_entry(frozen, DEEPFM)[serving.FLOAT32]["file"]
    moved(path, "p", 2e-5)
    with pytest.raises(ValueError, match=f"{path.name}: SHA-256"):
        score(frozen)


def test_score_keeps_its_own_tables_and_refuses_others(frozen: Path) -> None:
    first = score(frozen)
    assert len(first) == 6 and score(frozen) == []
    shutil.rmtree(frozen / "rows")
    tables.write_table(frozen / "rows", "rows", rows_columns(N, seed=3), {"days": [19, 20, 21]})
    with pytest.raises(FileExistsError, match="holds other scores"):
        score(frozen)


def test_score_runs_only_the_graphs_named(frozen: Path) -> None:
    file = graph_entry(frozen, NETWORK_ESMM)[serving.INT8]["file"]
    found = serving.score(
        frozen / "repo",
        frozen / "graphs",
        frozen / "rows",
        frozen / "scores",
        installed_versions(),
        [file],
    )
    assert found == [file]
    assert [p.name for p in (frozen / "scores").iterdir()] == [Path(file).stem]
    with pytest.raises(ValueError, match="not graphs of"):
        serving.score(
            frozen / "repo",
            frozen / "graphs",
            frozen / "rows",
            frozen / "scores",
            installed_versions(),
            ["other.onnx"],
        )


# int8 (D055).


def test_int8_of_a_synthetic_deepfm_has_quantized_nodes(frozen: Path) -> None:
    entry = graph_entry(frozen, DEEPFM)
    before, after = entry[serving.FLOAT32]["operators"], entry[serving.INT8]["operators"]
    assert before.get("Gemm", 0) > 0 and "Gemm" not in after
    assert after["MatMulInteger"] == before["Gemm"]
    assert after["DynamicQuantizeLinear"] > 0
    quantized = onnx.load(str(frozen / "graphs" / entry[serving.INT8]["file"]))
    assert any(i.data_type == onnx.TensorProto.INT8 for i in quantized.graph.initializer)


def test_lr_has_an_int8_graph_with_nothing_quantized(frozen: Path) -> None:
    entry = graph_entry(frozen, LR_FILE)
    assert entry[serving.INT8]["operators"] == entry[serving.FLOAT32]["operators"]
    assert entry["kind"] == "lr"


def test_the_int8_bytes_depend_only_on_the_weights(frozen: Path) -> None:
    source = frozen / "graphs" / graph_entry(frozen, DEEPFM)[serving.FLOAT32]["file"]
    (frozen / "a").mkdir()
    serving.quantize(source, frozen / "a" / "other-name.onnx")
    expected = frozen / "graphs" / graph_entry(frozen, DEEPFM)[serving.INT8]["file"]
    assert (frozen / "a" / "other-name.onnx").read_bytes() == expected.read_bytes()
    assert [p.name for p in (frozen / "a").iterdir()] == ["other-name.onnx"]
    moved(source, "p", 2e-5)
    serving.quantize(source, frozen / "a" / "changed.onnx")
    assert (frozen / "a" / "changed.onnx").read_bytes() != expected.read_bytes()


def test_quantize_is_the_registered_call(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def recording(*args: Any, **kwargs: Any) -> None:
        calls.append((args, kwargs))

    monkeypatch.setattr(serving, "quantize_dynamic", recording)
    serving.quantize(tmp_path / "a.onnx", tmp_path / "b.onnx")
    assert calls == [((tmp_path / "a.onnx", tmp_path / "b.onnx"), {"weight_type": QuantType.QInt8})]


def raising_for(names: tuple[str, ...]) -> Any:
    def quantize(source: Path, target: Path) -> None:
        if any(n in source.name for n in names):
            raise ValueError("refused")
        quantize_dynamic(source, target, weight_type=QuantType.QInt8)

    return quantize


def test_a_quantization_that_raises_is_recorded_for_lr(
    frozen: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(serving, "quantize", raising_for(("lr",)))
    shutil.rmtree(frozen / "graphs")
    serving.export(frozen / "repo", frozen / "m3", frozen / "graphs", installed_versions(), COMMIT)
    assert graph_entry(frozen, LR_FILE)[serving.INT8] == {"error": "ValueError: refused"}
    assert not (frozen / "graphs" / "trial-lr-0.int8.onnx").exists()
    assert "file" in graph_entry(frozen, DEEPFM)[serving.INT8]
    score(frozen)
    assert agree(frozen) == 0
    (lr,) = [g for g in exports(frozen)["agreement"]["graphs"] if g["model_file"] == LR_FILE]
    assert "int8_float32" not in lr


def test_a_quantization_that_raises_stops_the_export_for_a_network(
    frozen: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(serving, "quantize", raising_for(("esmm",)))
    record = (frozen / "repo" / serving.EXPORTS).read_bytes()
    with pytest.raises(ValueError, match="refused"):
        serving.export(
            frozen / "repo", frozen / "m3", frozen / "graphs", installed_versions(), COMMIT
        )
    assert (frozen / "repo" / serving.EXPORTS).read_bytes() == record


def test_export_refuses_a_model_file_with_another_sha256(frozen: Path) -> None:
    path = frozen / "m3" / DEEPFM
    models.save(models.ESMM(SIZES, 4, [8], 0.0), path)
    with pytest.raises(ValueError, match=f"{DEEPFM}: SHA-256"):
        serving.export(
            frozen / "repo", frozen / "m3", frozen / "graphs", installed_versions(), COMMIT
        )


@pytest.mark.parametrize("command", ["export", "score", "agree"])
def test_the_commands_check_versions_before_reading(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(versions, "PYTHON", "3.0.0")
    paths = ["--repo", str(tmp_path / "missing")]
    extra = {
        "export": ["--commit", COMMIT],
        "score": ["--rows", str(tmp_path / "rows"), "--scores", str(tmp_path / "s")],
        "agree": ["--scores", str(tmp_path / "s"), "--commit", COMMIT],
    }[command]
    with pytest.raises(versions.VersionMismatch, match="python"):
        cli.main([command, *paths, *extra])
