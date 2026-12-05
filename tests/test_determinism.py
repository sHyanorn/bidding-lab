"""METHODS 1 before the search: two fits at 4 threads give identical predictions (D019, D047).

Each network is fitted on 20,000 synthetic rows by the search's own code, once in a new process
and twice in a row in another one, each process with its threads set before torch loads. The
second fit of a process starts after the first has used torch's generator, so state left over
from an earlier fit (a seed not reset, a generator kept across fits) changes it.
"""

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bidding_lab import cli, determinism, synthetic, train
from bidding_lab.train import CTR, CVR, ESMM, TIME_KEYS, FitJob

SIZES = [40, 10, 64, 120, 18, 52, 31, 300, 12, 31, 23]
COMMIT = "d0" * 20
# k 8, [128, 64], dropout 0.5, learning rate 1e-3, λ_emb 1e-5: dropout and the penalty both act.
INDEX = 14
SPEC = dataclasses.replace(train.REGISTERED, max_epochs=2, threads=4)


@pytest.fixture(scope="module")
def arrays(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    path = tmp_path_factory.mktemp("arrays")
    return path, synthetic.encoded_features(path, 16_000, 4_000, SIZES, 3)


@pytest.mark.parametrize("model", [CTR, CVR, ESMM])
def test_two_fits_at_4_threads_give_identical_predictions_and_records(
    model: str, arrays: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    path, vocabulary = arrays

    def job(stem: str) -> FitJob:
        return FitJob(model, INDEX, 0, SPEC, str(path), vocabulary, str(tmp_path), stem, COMMIT)

    (alone,) = train.run_guarded_fits([job("alone")])
    first, second = train.run_guarded_fits([job("first"), job("second")])
    outputs = [np.load(tmp_path / r["predictions_file"]) for r in (alone, first, second)]
    assert outputs[0].dtype == np.float32 and outputs[0].shape[-1] == 4_000
    for out in outputs[1:]:
        assert np.array_equal(out, outputs[0])
    kept = [k for k in train.TRIAL_KEYS if k not in (*TIME_KEYS, "model_file", "predictions_file")]
    for record in (first, second):
        assert {k: record[k] for k in kept} == {k: alone[k] for k in kept}
    assert alone["threads"] == 4 and alone["epochs"] == 2


def test_the_determinism_command_records_4_and_4_and_2_and_4_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    (repo / "records").mkdir(parents=True)
    (repo / train.VOCABULARY).write_text(json.dumps({"table_sizes": SIZES}), encoding="utf-8")
    monkeypatch.setattr(determinism, "check_versions", lambda: {"python": "test"})
    out = tmp_path / "determinism.json"
    args = ["--repo", str(repo), "--out", str(out), "--rows", "3000", "1000"]
    assert cli.main(["determinism", *args, "--work", str(tmp_path), "--commit", COMMIT]) == 0
    record = json.loads(out.read_text(encoding="utf-8"))
    assert (record["model"], record["index"], record["epochs"]) == (ESMM, 152, 1)
    assert [f["threads"] for f in record["fits"]] == [4, 4, 2]
    assert record["4_and_4_threads"] == {
        "identical": True,
        "max_abs_difference": 0.0,
        "same_model_file": True,
    }
    assert isinstance(record["2_and_4_threads"]["identical"], bool)
    assert record["table_sizes"] == SIZES and record["commit"] == COMMIT
    assert set(tmp_path.iterdir()) == {repo, out}
