"""Selection from hand-written trial records, and the moves of S8 in the final fits."""

import hashlib
import json
import math
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from bidding_lab import selection, train
from bidding_lab.anchor import OVER_LIMIT
from bidding_lab.selection import PROD, SelectionRefused
from bidding_lab.train import COMPLETE, CTCVR_LOSS, CTR, CVR, ESMM, LR, FitJob, Spec

SPEC = Spec(draws={CTR: (5, 2), CVR: (7, 1), ESMM: (9, 4, 3)}, lr_c=(0.1, 1.0, 10.0))
COMMIT = "e0" * 20


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def trial(
    model: str, index: int, loss: float, non_finite: bool = False, **more: Any
) -> dict[str, Any]:
    seed = None if model == LR else 0
    stem = train.stem("trial", model, index, seed)
    values: dict[str, Any] = {
        "model": model,
        "index": index,
        "seed": seed,
        "status": COMPLETE,
        "non_finite": non_finite,
        "predict_batch": SPEC.predict_batch,
        train.RECORDED_LOSS[model]: loss,
        "model_file": f"{stem}.pt",
        "model_sha256": sha(f"{stem}.pt"),
        "predictions_file": f"{stem}.npy",
        "predictions_sha256": sha(f"{stem}.npy"),
        **more,
    }
    return {k: values.get(k) for k in train.TRIAL_KEYS}


def pair(i: int, j: int, loss: float, non_finite: bool = False) -> dict[str, Any]:
    return {
        "ctr_index": i,
        "cvr_index": j,
        CTCVR_LOSS: loss,
        "non_finite": non_finite,
        "ctr_predictions_sha256": sha(f"{train.stem('trial', CTR, i, 0)}.npy"),
        "cvr_predictions_sha256": sha(f"{train.stem('trial', CVR, j, 0)}.npy"),
    }


def records() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """ESMM 9 and 4 tie, 3 is non-finite; LR indices 1 and 2 tie; pairs (5, 1) and (2, 7) tie
    and (2, 1) has an infinite log loss from finite predictions."""
    trials = [
        trial(ESMM, 9, 0.05),
        trial(ESMM, 4, 0.05),
        trial(ESMM, 3, 0.01, non_finite=True),
        trial(LR, 0, 0.2),
        trial(LR, 1, 0.1),
        trial(LR, 2, 0.1),
        trial(CTR, 5, 0.4),
        trial(CTR, 2, 0.5),
        trial(CVR, 7, 0.3),
        trial(CVR, 1, 0.2),
    ]
    pairs = [pair(5, 7, 0.07), pair(5, 1, 0.06), pair(2, 7, 0.06), pair(2, 1, math.inf)]
    return trials, pairs


def write_lines(path: Path, lines: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "t@example.invalid")
    git(repo, "config", "commit.gpgsign", "false")
    trials, pairs = records()
    write_lines(repo / train.TRIALS, trials)
    write_lines(repo / train.PAIRS, pairs)
    commit(repo)
    return repo


def commit(repo: Path) -> None:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "records")


def test_ties_go_to_the_smaller_index_and_infinite_losses_are_never_selected(repo: Path) -> None:
    chosen = selection.select(repo, SPEC)
    assert chosen[ESMM] == {"index": 4, CTCVR_LOSS: 0.05}
    assert chosen[LR] == {"index": 1, "c": 1.0, CTCVR_LOSS: 0.1}
    assert chosen[PROD] == {"ctr_index": 2, "cvr_index": 7, CTCVR_LOSS: 0.06}
    assert chosen["order"] == {ESMM: [4, 9], PROD: [[2, 7], [5, 1], [5, 7]], LR: [1, 2, 0]}
    written = json.loads((repo / selection.SELECTION).read_text(encoding="utf-8"))
    assert written == chosen
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    assert chosen["records_commit"] == head.stdout.strip()


def test_a_pair_of_a_non_finite_trial_is_never_selected(repo: Path) -> None:
    trials, pairs = records()
    trials[7] = trial(CTR, 2, 0.5, non_finite=True)
    write_lines(repo / train.TRIALS, trials)
    commit(repo)
    assert selection.select(repo, SPEC)["order"][PROD] == [[5, 1], [5, 7]]


@pytest.mark.parametrize(
    "change",
    ["missing", "duplicate", "over limit only", "extra pair", "stale pair", "missing pair"],
)
def test_incomplete_or_inconsistent_records_refuse(repo: Path, change: str) -> None:
    trials, pairs = records()
    if change == "missing":
        trials.pop(0)
    elif change == "duplicate":
        trials.append(trials[0])
    elif change == "over limit only":
        trials[0] = {**trials[0], "status": OVER_LIMIT}
    elif change == "extra pair":
        pairs.append(pair(5, 7, 0.07))
    elif change == "stale pair":
        pairs[0] = {**pairs[0], "cvr_predictions_sha256": sha("other")}
    else:
        pairs.pop()
    write_lines(repo / train.TRIALS, trials)
    write_lines(repo / train.PAIRS, pairs)
    commit(repo)
    with pytest.raises(SelectionRefused):
        selection.select(repo, SPEC)
    assert not (repo / selection.SELECTION).exists()


@pytest.mark.parametrize("state", ["changed", "staged", "untracked"])
def test_records_not_committed_or_changed_since_refuse(repo: Path, state: str) -> None:
    path = repo / train.TRIALS
    if state == "untracked":
        git(repo, "rm", "-q", "--cached", str(train.TRIALS))
        git(repo, "commit", "-q", "-m", "untrack")
    else:
        trials, _ = records()
        trials[0] = trial(ESMM, 9, 0.01)
        write_lines(path, trials)
        if state == "staged":
            git(repo, "add", str(train.TRIALS))
    with pytest.raises(SelectionRefused):
        selection.select(repo, SPEC)


# Final fits with a scripted runner: no fit runs, each "fit" writes two small files.


class Script:
    """Returns a complete line per job, non-finite for the (model, index, seed) given."""

    def __init__(self, models_dir: Path, non_finite: set[tuple[str, int, int]]) -> None:
        self.models_dir = models_dir
        self.non_finite = non_finite
        self.losses = {(t["model"], t["index"]): selection.selected_by(t) for t in records()[0]}
        self.calls: list[tuple[str, int, int | None]] = []
        self.predict_batches: dict[tuple[str, int, int | None], int] = {}

    def __call__(self, jobs: Sequence[FitJob]) -> list[dict[str, Any]]:
        (job,) = jobs
        assert job.seed is not None
        self.calls.append((job.model, job.index, job.seed))
        self.predict_batches[self.calls[-1]] = job.spec.predict_batch
        # Seed 0 repeats its trial: same bytes, as the search's fits give.
        stem = train.stem("trial", job.model, job.index, 0) if job.seed == 0 else job.stem
        for suffix in (".pt", ".npy"):
            (self.models_dir / f"{job.stem}{suffix}").write_text(
                f"{stem}{suffix}", encoding="utf-8"
            )
        record = trial(
            job.model,
            job.index,
            self.losses[(job.model, job.index)],
            non_finite=(job.model, job.index, job.seed) in self.non_finite,
            seed=job.seed,
            model_file=f"{job.stem}.pt",
            model_sha256=sha(f"{stem}.pt"),
            predictions_file=f"{job.stem}.npy",
            predictions_sha256=sha(f"{stem}.npy"),
        )
        return [record]


@pytest.fixture
def selected(repo: Path, tmp_path: Path) -> tuple[Path, Path]:
    """PROD's pairs in the order (2, 7), (5, 7), (5, 1): the next pair after CTR 2 keeps CVR 7."""
    write_lines(
        repo / train.PAIRS,
        [pair(5, 7, 0.06), pair(5, 1, 0.07), pair(2, 7, 0.05), pair(2, 1, math.inf)],
    )
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "trial-lr-1.pt").write_text("trial-lr-1.pt", encoding="utf-8")
    (models_dir / "trial-lr-1.npy").write_text("trial-lr-1.npy", encoding="utf-8")
    (repo / train.VOCABULARY).write_text(json.dumps({"y_bar": {"value": 0.0133}}), encoding="utf-8")
    commit(repo)
    selection.select(repo, SPEC)
    commit(repo)
    return repo, models_dir


def run_finals(
    selected: tuple[Path, Path], tmp_path: Path, non_finite: set[tuple[str, int, int]]
) -> tuple[Script, dict[str, Any]]:
    repo, models_dir = selected
    script = Script(models_dir, non_finite)
    assert (
        selection.finals(repo, tmp_path, models_dir, tmp_path / "copy", COMMIT, SPEC, script) == 0
    )
    return script, json.loads((repo / selection.FINALS_SUMMARY).read_text(encoding="utf-8"))


def test_finals_fit_the_selection_at_five_seeds(
    selected: tuple[Path, Path], tmp_path: Path
) -> None:
    script, summary = run_finals(selected, tmp_path, set())
    seeds = range(5)
    assert script.calls == [(m, i, s) for m, i in ((CTR, 2), (CVR, 7), (ESMM, 4)) for s in seeds]
    assert summary["models"] == {CTR: 2, CVR: 7, ESMM: 4, LR: 1}
    assert summary["moves"] == [] and summary["non_finite_fits"] == []
    assert all(c["same_model_file"] and c["log_loss_difference"] == 0 for c in summary["seed_0"])
    assert summary["y_bar"] == {"value": 0.0133}
    assert set(summary["files"]) == {
        *(
            f"final-{m}-{i}-seed{s}{x}"
            for m, i in ((CTR, 2), (CVR, 7), (ESMM, 4))
            for s in seeds
            for x in (".pt", ".npy")
        ),
        "trial-lr-1.pt",
        "trial-lr-1.npy",
    }
    assert sorted(p.name for p in (tmp_path / "copy").iterdir()) == sorted(summary["files"])


def test_a_non_finite_ctr_final_moves_prod_to_the_next_pair_and_refits_only_ctr(
    selected: tuple[Path, Path], tmp_path: Path
) -> None:
    script, summary = run_finals(selected, tmp_path, {(CTR, 2, 3)})
    assert [c for c in script.calls if c[0] == CVR] == [(CVR, 7, s) for s in range(5)]
    assert [c for c in script.calls if c[0] == CTR] == [
        *((CTR, 2, s) for s in range(4)),
        *((CTR, 5, s) for s in range(5)),
    ]
    assert summary["models"] == {CTR: 5, CVR: 7, ESMM: 4, LR: 1}
    assert summary["moves"] == [{"model": CTR, "from": 2, "to": 5}]
    assert summary["non_finite_fits"] == [[CTR, 2, 3]]


def test_finals_run_every_seed_at_the_prediction_batch_its_trial_records(
    selected: tuple[Path, Path], tmp_path: Path
) -> None:
    """D050: a trial rerun at S8's smaller prediction batch passes it to its own final fits only."""
    repo, _ = selected
    trials, _ = records()
    trials[7] = trial(CTR, 2, 0.5, predict_batch=4_096)
    write_lines(repo / train.TRIALS, trials)
    commit(repo)
    selection.select(repo, SPEC)
    commit(repo)
    script, _ = run_finals(selected, tmp_path, set())
    assert script.predict_batches == {
        (m, i, s): 4_096 if m == CTR else SPEC.predict_batch
        for m, i in ((CTR, 2), (CVR, 7), (ESMM, 4))
        for s in range(5)
    }


def test_finals_stop_when_no_configuration_is_left(
    selected: tuple[Path, Path], tmp_path: Path
) -> None:
    with pytest.raises(SelectionRefused, match="no configuration left for prod"):
        run_finals(selected, tmp_path, {(CTR, 2, 0), (CTR, 5, 1)})


def test_a_non_finite_esmm_final_moves_esmm_to_its_next_configuration(
    selected: tuple[Path, Path], tmp_path: Path
) -> None:
    script, summary = run_finals(selected, tmp_path, {(ESMM, 4, 0)})
    assert [c for c in script.calls if c[0] == ESMM] == [
        (ESMM, 4, 0),
        *((ESMM, 9, s) for s in range(5)),
    ]
    assert summary["models"][ESMM] == 9
    assert summary["moves"] == [{"model": ESMM, "from": 4, "to": 9}]


@pytest.mark.parametrize("state", ["uncommitted selection", "trials changed after selection"])
def test_finals_refuse_a_selection_not_committed_or_not_of_the_records(
    selected: tuple[Path, Path], tmp_path: Path, state: str
) -> None:
    repo, models_dir = selected
    if state == "uncommitted selection":
        (repo / selection.SELECTION).write_text("{}\n", encoding="utf-8")
    else:
        trials, _ = records()
        write_lines(repo / train.TRIALS, [*trials, {**trials[0], "status": OVER_LIMIT}])
        commit(repo)
    with pytest.raises(SelectionRefused):
        selection.finals(
            repo, tmp_path, models_dir, tmp_path / "copy", COMMIT, SPEC, Script(models_dir, set())
        )
