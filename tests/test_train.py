import dataclasses
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from bidding_lab import cli, models, selection, stats, synthetic, train
from bidding_lab.anchor import EXIT_OVER_MEMORY, OVER_LIMIT
from bidding_lab.data import sha256_file
from bidding_lab.train import (
    COMPLETE,
    CTCVR_LOSS,
    CTR,
    CVR,
    ESMM,
    LR,
    OWN,
    TIME_KEYS,
    TRIAL_KEYS,
    Config,
    FitJob,
    Spec,
    Split,
)

SIZES = [12, 4, 6, 9, 3, 5, 4, 30, 3, 4, 23]
COMMIT = "c0" * 20
# Small configurations: k 8, [128, 64]; index 14 has dropout 0.5 and λ_emb 1e-5.
SMALL = {
    "draws": {CTR: [0, 14, 3], CVR: [14, 0, 1], ESMM: [0, 14, 5]},
    "lr_c": [0.1, 1.0],
    "batch": 512,
    "max_epochs": 3,
    "threads": 2,
}


def small_spec(args: dict[str, Any]) -> Spec:
    return Spec(
        draws={m: tuple(d) for m, d in args["draws"].items()},
        lr_c=tuple(args["lr_c"]),
        batch=args["batch"],
        max_epochs=args["max_epochs"],
        threads=args["threads"],
    )


SPEC = small_spec(SMALL)


@pytest.fixture(autouse=True)
def deterministic() -> Iterator[None]:
    before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(before)


def make_repo(path: Path, training: int, validation: int, seed: int = 0) -> tuple[Path, Path]:
    """A repository folder with records/vocabulary.json for synthetic arrays; returns it and the
    arrays' folder."""
    arrays = path / "features"
    record = synthetic.encoded_features(arrays, training, validation, SIZES, seed)
    repo = path / "repo"
    (repo / "records").mkdir(parents=True)
    (repo / train.VOCABULARY).write_text(json.dumps(record), encoding="utf-8")
    return repo, arrays


# The grid and the draws (METHODS 6).


def test_the_grid_is_the_product_in_methods_order_with_the_last_parameter_fastest() -> None:
    grid = train.grid()
    assert len(grid) == 162
    assert grid[0] == Config(8, (128, 64), 0.0, 1e-3, 0.0)
    assert grid[1] == Config(8, (128, 64), 0.0, 1e-3, 1e-6)
    assert grid[3] == Config(8, (128, 64), 0.0, 3e-3, 0.0)
    assert grid[152] == Config(32, (400, 400, 400), 0.2, 1e-3, 1e-5)
    assert grid[161] == Config(32, (400, 400, 400), 0.5, 3e-3, 1e-5)


def test_the_draws_are_the_registered_ones() -> None:
    assert train.draws(CTR) == (61, 139, 82, 70, 37, 153, 66, 86, 68, 98)
    assert train.draws(CVR) == (64, 38, 4, 115, 11, 40, 60, 158, 97, 66)
    assert train.draws(ESMM) == (40, 38, 87, 45, 56, 152, 104, 111, 74, 93)
    assert train.REGISTERED.indices(LR) == (0, 1, 2, 3, 4)
    assert train.REGISTERED.lr_c == (0.01, 0.1, 1.0, 10.0, 100.0)
    assert (train.REGISTERED.batch, train.REGISTERED.max_epochs) == (4_096, 10)
    assert (train.REGISTERED.patience, train.REGISTERED.search_seed) == (2, 0)
    assert train.REGISTERED.final_seeds == (0, 1, 2, 3, 4)
    assert (train.REGISTERED.threads, train.REGISTERED.predict_batch) == (4, 16_384)
    assert train.REGISTERED.memory_limit == 3 * 2**30


# Early stopping, batches and the rows of each model (METHODS 5.5; D033, D038).


def stopped(losses: list[float], max_epochs: int = 10) -> tuple[list[float], int, list[int]]:
    kept: list[int] = []
    found, best = train.train_epochs(
        max_epochs, 2, lambda e: losses[e - 1], lambda: kept.append(len(kept))
    )
    return found, best, kept


def test_early_stopping_stops_after_two_epochs_without_improvement() -> None:
    found, best, kept = stopped([1.0, 0.9, 0.95, 0.96, 0.5])
    assert (found, best, len(kept)) == ([1.0, 0.9, 0.95, 0.96], 2, 2)


def test_a_tie_keeps_the_earlier_epoch_and_an_infinite_first_epoch_is_kept() -> None:
    assert stopped([1.0, 1.0, 1.0, 0.5])[:2] == ([1.0, 1.0, 1.0], 1)
    assert stopped([math.inf] * 5)[:2] == ([math.inf] * 3, 1)
    assert stopped([math.inf, 2.0, 1.0], max_epochs=3)[:2] == ([math.inf, 2.0, 1.0], 3)


def test_training_stops_at_the_last_epoch() -> None:
    found, best, kept = stopped([1.0 / e for e in range(1, 13)])
    assert (len(found), best, len(kept)) == (10, 10, 10)


def test_every_training_row_appears_once_per_epoch_in_the_generators_order() -> None:
    n, batch = 10_000, 4_096
    generator, expected = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    for _ in range(2):
        parts = list(train.batches(n, batch, generator))
        assert [p.numel() for p in parts] == [4_096, 4_096, 1_808]
        order = torch.cat(parts)
        assert torch.equal(order, torch.randperm(n, generator=expected))
        assert torch.equal(order.sort().values, torch.arange(n))


def split(click: list[int], lc: list[int]) -> Split:
    n = len(click)
    c, label = np.array(click, dtype=np.int8), np.array(lc, dtype=np.int8)
    return Split(np.zeros((n, 11), dtype=np.int32), c, label, c * label)


def test_cvr_deepfm_trains_on_clicked_rows_with_lc() -> None:
    rows = train.training_rows(CVR, split([1, 0, 1, 0], [1, 0, 0, 0]))
    assert rows.click.tolist() == [1, 1] and rows.lc.tolist() == [1, 0]
    assert train.training_rows(CTR, split([1, 0], [0, 0])).click.tolist() == [1, 0]


def test_each_network_stops_on_its_own_log_loss() -> None:
    validation = split([1, 0, 1, 0, 1], [1, 0, 0, 0, 0])
    p = np.array([0.6, 0.2, 0.1, 0.3, 0.4], dtype=np.float32)
    assert train.own_log_loss(CTR, validation, p) == stats.log_loss(validation.click, p)
    clicked = validation.click == 1
    expected = stats.log_loss(validation.lc[clicked], p[clicked])
    assert train.own_log_loss(CVR, validation, p) == expected
    # A prediction of 1 on an unclicked row with lc = 0 would make a loss over all rows infinite.
    p[1] = 1.0
    assert train.own_log_loss(CVR, validation, p) == expected
    out = np.stack([p, p, p * p])
    both = stats.log_loss(validation.click, p) + stats.log_loss(validation.y, p * p)
    assert train.own_log_loss(ESMM, validation, out) == both
    p[0] = np.nan
    assert train.own_log_loss(CTR, validation, p) == math.inf


# One fit, in this process.


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> tuple[train.Data, dict[str, Any], Path]:
    path = tmp_path_factory.mktemp("data")
    repo, arrays = make_repo(path, 3_000, 800)
    vocabulary = json.loads((repo / train.VOCABULARY).read_text(encoding="utf-8"))
    return train.load_data(arrays, vocabulary), vocabulary, arrays


def job(model: str, index: int, tmp_path: Path, arrays: Path, vocab: dict[str, Any]) -> FitJob:
    seed = None if model == LR else 0
    stem = train.stem("t", model, index, seed)
    return FitJob(model, index, seed, SPEC, str(arrays), vocab, str(tmp_path), stem, COMMIT)


def test_days_0_to_18_train_and_days_19_to_21_validate(
    data: tuple[train.Data, dict[str, Any], Path],
) -> None:
    """The synthetic arrays hold the 3,000 rows of days 0 to 18 first, then days 19 to 21."""
    d, _, arrays = data
    day = np.load(arrays / "day.npy")
    assert day[:3_000].max() <= 18 and day[3_000:].min() >= 19
    for name in ("x", "click", "lc", "y"):
        every = np.load(arrays / f"{name}.npy")
        assert np.array_equal(getattr(d.train, name), every[:3_000]), name
        assert np.array_equal(getattr(d.validation, name), every[3_000:]), name


def test_each_network_trains_on_its_own_labels(
    data: tuple[train.Data, dict[str, Any], Path],
) -> None:
    """CTR-DeepFM on `click`, CVR-DeepFM on `lc` of clicked rows, ESMM on `click` and `y`
    (METHODS 5.3 and 5.4), each checked on rows where the exchanged labels differ."""
    d, _, _ = data
    config = train.grid()[0]  # dropout 0, so two calls on one batch give one loss
    for model in (CTR, CVR, ESMM):
        rows = train.training_rows(model, d.train)
        n = min(512, rows.x.shape[0])
        x = torch.from_numpy(rows.x[:n]).long()
        click, lc, y = (torch.from_numpy(a[:n]) for a in (rows.click, rows.lc, rows.y))
        torch.manual_seed(0)
        network = train.build(model, d.sizes, config)
        found = train.objective(network, model, rows, torch.arange(n), 0.0)
        if isinstance(network, models.ESMM):
            assert not torch.equal(click, y)
            expected, exchanged = network.objective(x, click, y), network.objective(x, y, click)
        elif model == CVR:
            assert not torch.equal(lc, click)
            expected, exchanged = network.objective(x, lc), network.objective(x, click)
        else:
            assert not torch.equal(click, y)
            expected, exchanged = network.objective(x, click), network.objective(x, y)
        assert torch.equal(found, expected), model
        assert not torch.equal(found, exchanged), model


def test_a_fits_seed_sets_its_initialisation_and_its_batch_order(
    data: tuple[train.Data, dict[str, Any], Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D038: the seed of a fit seeds torch before the model is built and seeds the generator
    of its batch order."""
    d, vocab, arrays = data
    build, batches = train.build, train.batches
    seen: dict[str, int] = {}

    def seen_build(model: str, sizes: Any, config: Config) -> models.DeepFM | models.ESMM:
        seen["build"] = torch.initial_seed()
        return build(model, sizes, config)

    def seen_batches(n: int, batch: int, generator: torch.Generator) -> Iterator[torch.Tensor]:
        seen["batches"] = generator.initial_seed()
        return batches(n, batch, generator)

    monkeypatch.setattr(train, "build", seen_build)
    monkeypatch.setattr(train, "batches", seen_batches)
    spec = dataclasses.replace(SPEC, max_epochs=1)
    train.fit(FitJob(CTR, 0, 3, spec, str(arrays), vocab, str(tmp_path), "s3", COMMIT), d)
    assert seen == {"build": 3, "batches": 3}


def test_every_training_step_runs_in_train_mode_with_the_configurations_penalty(
    data: tuple[train.Data, dict[str, Any], Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Index 14 has dropout 0.5 and λ_emb 1e-5. Epoch 2 starts after epoch 1's predictions
    put the network in eval mode, so it must return to train mode."""
    d, vocab, arrays = data
    objective = train.objective
    calls: list[tuple[bool, float]] = []

    def recorded(
        network: models.DeepFM | models.ESMM, model: str, rows: Split, idx: torch.Tensor, lam: float
    ) -> torch.Tensor:
        calls.append((network.training, lam))
        return objective(network, model, rows, idx, lam)

    monkeypatch.setattr(train, "objective", recorded)
    spec = dataclasses.replace(SPEC, max_epochs=2)
    record = train.fit(FitJob(CTR, 14, 0, spec, str(arrays), vocab, str(tmp_path), "m", COMMIT), d)
    assert record["epochs"] == 2
    assert len(calls) == 2 * math.ceil(3_000 / SPEC.batch)
    assert set(calls) == {(True, 1e-5)}


def test_a_nan_on_an_unclicked_row_makes_a_cvr_deepfm_epochs_loss_infinite(
    data: tuple[train.Data, dict[str, Any], Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D050: epoch 2's predictions are NaN on one unclicked validation row only, a row outside
    CVR-DeepFM's stopping loss; epoch 2's loss is infinite and it is never kept."""
    d, vocab, arrays = data
    unclicked = int(np.flatnonzero(d.validation.click == 0)[0])
    predict = train.predict
    calls = [0]

    def nan_in_epoch_2(model: torch.nn.Module, x: Any, batch: int) -> Any:
        out = predict(model, x, batch)
        calls[0] += 1
        if calls[0] == 2:
            out[unclicked] = np.nan
        return out

    monkeypatch.setattr(train, "predict", nan_in_epoch_2)
    record = train.fit(job(CVR, 14, tmp_path, arrays, vocab), d)
    losses = record["epoch_log_losses"]
    assert len(losses) == 3 and losses[1] == math.inf
    assert math.isfinite(losses[0]) and math.isfinite(losses[2])
    assert record["best_epoch"] != 2 and record["non_finite"] is False


def test_rows_only_unclicked_impressions_use_keep_their_initial_weights_in_cvr_deepfm(
    data: tuple[train.Data, dict[str, Any], Path], tmp_path: Path
) -> None:
    """The last row of field 0's table on unclicked training rows only: CVR-DeepFM never looks
    it up, so Adam leaves its rows of `V` and `w` at their initial values; CTR-DeepFM, which
    trains on every row, moves them."""
    d, vocab, arrays = data
    row = SIZES[0] - 1
    x = d.train.x.copy()
    x[:, 0] = np.where(x[:, 0] == row, 0, x[:, 0])
    x[d.train.click == 0, 0] = np.where(np.arange(x.shape[0])[d.train.click == 0] % 3 == 0, row, 0)
    train_split = Split(x, d.train.click, d.train.lc, d.train.y)
    moved = {}
    for model in (CVR, CTR):
        j = job(model, 14, tmp_path, arrays, vocab)
        train.fit(j, train.Data(d.sizes, train_split, d.validation))
        torch.manual_seed(0)
        initial = train.build(model, d.sizes, train.grid()[14])
        before, after = initial.state_dict(), models.load(tmp_path / f"{j.stem}.pt").state_dict()
        moved[model] = not all(
            torch.equal(after[name][row], before[name][row])
            for name in ("v.weight", "towers.0.w.weight")
        )
    assert moved == {CVR: False, CTR: True}


def test_a_non_finite_model_is_recorded_with_an_infinite_loss(
    data: tuple[train.Data, dict[str, Any], Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    d, vocab, arrays = data
    build = train.build

    def nan_bias(model: str, sizes: Any, config: Config) -> models.DeepFM | models.ESMM:
        network = build(model, sizes, config)
        with torch.no_grad():
            dict(network.named_parameters())["towers.0.bias"].fill_(float("nan"))
        return network

    monkeypatch.setattr(train, "build", nan_bias)
    record = train.fit(job(ESMM, 0, tmp_path, arrays, vocab), d)
    assert record["non_finite"] is True
    assert record[OWN] == record[CTCVR_LOSS] == math.inf
    assert (record["epoch_log_losses"], record["best_epoch"]) == ([math.inf] * 3, 1)


def test_lr_trial_is_scikit_learns_fit_and_its_predictions(
    data: tuple[train.Data, dict[str, Any], Path], tmp_path: Path
) -> None:
    d, vocab, arrays = data
    j = job(LR, 1, tmp_path, arrays, vocab)
    record = train.fit(j, d)
    lr, _ = models.fit_lr(d.train.x, d.train.y, d.sizes, 1.0)
    p = lr(torch.from_numpy(d.validation.x).long()).numpy()
    assert np.array_equal(np.load(tmp_path / record["predictions_file"]), p)
    assert record[CTCVR_LOSS] == stats.log_loss(d.validation.y, p)
    assert (record["c"], record["seed"], record[OWN], record["epochs"]) == (1.0, None, None, None)


# The search, pairs, selection and final fits end to end, in processes of their own.

SEARCH_CODE = """
import json, sys
from pathlib import Path
from bidding_lab import train
a = json.loads(sys.argv[1])
spec = train.Spec(
    draws={m: tuple(d) for m, d in a["draws"].items()},
    lr_c=tuple(a["lr_c"]),
    batch=a["batch"],
    max_epochs=a["max_epochs"],
    threads=a["threads"],
)
repo, arrays, models = (Path(p) for p in sys.argv[2:5])
train.search(repo, arrays, models, sys.argv[5], spec=spec)
"""


def commit_all(repo: Path, message: str) -> None:
    for args in (("add", "-A"), ("commit", "-q", "-m", message)):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The search killed after its first trial line and resumed, then pairs, select and finals
    through the commands, records committed between steps as the protocol commits them."""
    path = tmp_path_factory.mktemp("run")
    repo, arrays = make_repo(path, 4_000, 1_000)
    models_dir, copy = path / "models", path / "copy"
    for git in (
        ("init", "-q", "-b", "main"),
        ("config", "user.name", "Test"),
        ("config", "user.email", "t@example.invalid"),
        ("config", "commit.gpgsign", "false"),
    ):
        subprocess.run(["git", "-C", str(repo), *git], check=True)
    commit_all(repo, "vocabulary")
    args = [json.dumps(SMALL), str(repo), str(arrays), str(models_dir), COMMIT]
    process = subprocess.Popen(
        [sys.executable, "-c", SEARCH_CODE, *args], start_new_session=True, stderr=subprocess.PIPE
    )
    trials = repo / train.TRIALS
    # A whole line ends with a newline; the search writes each line in one call.
    while not (trials.exists() and trials.read_bytes().endswith(b"\n")) and process.poll() is None:
        time.sleep(0.05)
    assert process.poll() is None, process.communicate()[1].decode()
    os.killpg(process.pid, signal.SIGKILL)
    _, stderr = process.communicate()
    assert process.returncode == -signal.SIGKILL, stderr.decode()
    before = train.read_lines(trials)
    common = ["--repo", str(repo), "--arrays", str(arrays), "--models", str(models_dir)]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(train, "REGISTERED", SPEC)
        patch.setattr(cli, "check_versions", lambda: {"python": "test"})
        assert cli.main(["search", *common, "--commit", COMMIT]) == 0
        lines = train.read_lines(trials)
        assert cli.main(["pairs", *common]) == 0
        commit_all(repo, "trials and pairs")
        assert cli.main(["select", "--repo", str(repo)]) == 0
        commit_all(repo, "selection")
        finals_args = ["finals", *common, "--commit", COMMIT, "--copy-to", str(copy)]
        assert cli.main(finals_args) == 0
    return {
        "repo": repo,
        "arrays": arrays,
        "models": models_dir,
        "copy": copy,
        "before": before,
        "lines": lines,
    }


def trial_count(spec: Spec) -> int:
    return sum(len(spec.indices(m)) for m in train.MODELS)


def test_a_killed_search_resumes_without_a_duplicate_line(run: dict[str, Any]) -> None:
    assert 1 <= len(run["before"]) < trial_count(SPEC)
    assert run["lines"][: len(run["before"])] == run["before"]
    found = train.complete(run["lines"])
    assert len(run["lines"]) == len(found) == trial_count(SPEC)
    expected = {(m, i, train.trial_seed(m, SPEC)) for m in train.MODELS for i in SPEC.indices(m)}
    assert set(found) == expected
    assert [r["model"] for r in run["lines"]] == [
        m for m in train.SEARCH_ORDER for _ in SPEC.indices(m)
    ]


def test_every_record_has_the_fixed_keys_and_no_row_level_value(run: dict[str, Any]) -> None:
    finals = train.read_lines(run["repo"] / selection.FINALS)
    for record in [*run["lines"], *finals]:
        assert tuple(record) == TRIAL_KEYS
        assert record["status"] == COMPLETE and record["commit"] == COMMIT
        for key, value in record.items():
            if isinstance(value, list):
                assert len(value) <= SPEC.max_epochs, key
            elif isinstance(value, dict):
                assert key == "versions"
        path = run["models"] / record["predictions_file"]
        assert sha256_file(path) == record["predictions_sha256"]
        assert sha256_file(run["models"] / record["model_file"]) == record["model_sha256"]
        assert record["threads"] == SPEC.threads


def test_networks_stop_early_or_at_the_last_epoch(run: dict[str, Any]) -> None:
    for record in run["lines"]:
        if record["model"] == LR:
            assert record["n_iter"] >= 1
            continue
        losses = record["epoch_log_losses"]
        assert record["epochs"] == len(losses) <= SPEC.max_epochs
        assert record[OWN] == min(losses) == losses[record["best_epoch"] - 1]
        assert len(losses) == SPEC.max_epochs or len(losses) - record["best_epoch"] == 2


def test_recorded_losses_are_d032_log_losses_of_the_saved_predictions(
    run: dict[str, Any],
) -> None:
    """R4 of the review of M3.2 to M3.4: early stopping and selection use `stats.log_loss` on the
    float32 predictions, never the models' training objective."""
    vocab = json.loads((run["repo"] / train.VOCABULARY).read_text(encoding="utf-8"))
    v = train.load_data(run["arrays"], vocab).validation
    clicked = v.click == 1
    for record in run["lines"]:
        p = np.load(run["models"] / record["predictions_file"])
        if record["model"] == CTR:
            own = stats.log_loss(v.click, p)
        elif record["model"] == CVR:
            own = stats.log_loss(v.lc[clicked], p[clicked])
        elif record["model"] == ESMM:
            own = stats.log_loss(v.click, p[0]) + stats.log_loss(v.y, p[2])
            assert record[CTCVR_LOSS] == stats.log_loss(v.y, p[2])
        else:
            assert record[CTCVR_LOSS] == stats.log_loss(v.y, p)
            continue
        assert record[OWN] == record["epoch_log_losses"][record["best_epoch"] - 1] == own


def test_pairs_are_the_log_loss_of_each_float32_product(run: dict[str, Any]) -> None:
    pairs = train.read_lines(run["repo"] / train.PAIRS)
    ctr, cvr = SPEC.draws[CTR], SPEC.draws[CVR]
    assert [(p["ctr_index"], p["cvr_index"]) for p in pairs] == [(i, j) for i in ctr for j in cvr]
    vocab = json.loads((run["repo"] / train.VOCABULARY).read_text(encoding="utf-8"))
    y = train.load_data(run["arrays"], vocab).validation.y
    trials = train.complete(run["lines"])
    for p in pairs:
        a = np.load(run["models"] / trials[(CTR, p["ctr_index"], 0)]["predictions_file"])
        b = np.load(run["models"] / trials[(CVR, p["cvr_index"], 0)]["predictions_file"])
        assert (a * b).dtype == np.float32
        assert p[CTCVR_LOSS] == stats.log_loss(y, a * b)


def test_selection_follows_the_records(run: dict[str, Any]) -> None:
    chosen = json.loads((run["repo"] / selection.SELECTION).read_text(encoding="utf-8"))
    trials = train.complete(run["lines"])
    esmm = {i: trials[(ESMM, i, 0)][CTCVR_LOSS] for i in SPEC.draws[ESMM]}
    assert chosen[ESMM]["index"] == min(esmm, key=lambda i: (esmm[i], i))
    pairs = {
        (p["ctr_index"], p["cvr_index"]): p[CTCVR_LOSS]
        for p in train.read_lines(run["repo"] / train.PAIRS)
    }
    best = min(pairs, key=lambda k: (pairs[k], k))
    assert (chosen[selection.PROD]["ctr_index"], chosen[selection.PROD]["cvr_index"]) == best
    head = subprocess.run(
        ["git", "-C", str(run["repo"]), "rev-parse", "HEAD~1"], capture_output=True, text=True
    )
    assert chosen["records_commit"] == head.stdout.strip()


def test_finals_fit_five_seeds_and_seed_0_repeats_its_trial_bit_for_bit(
    run: dict[str, Any],
) -> None:
    summary = json.loads((run["repo"] / selection.FINALS_SUMMARY).read_text(encoding="utf-8"))
    finals = train.complete(train.read_lines(run["repo"] / selection.FINALS))
    trials = train.complete(run["lines"])
    assert len(finals) == 3 * len(SPEC.final_seeds) and summary["moves"] == []
    for model in (CTR, CVR, ESMM):
        index = summary["models"][model]
        fits = [finals[(model, index, s)] for s in SPEC.final_seeds]
        assert len({f["model_sha256"] for f in fits}) == len(SPEC.final_seeds)
        trial = trials[(model, index, 0)]
        assert fits[0]["model_sha256"] == trial["model_sha256"]
        assert fits[0]["predictions_sha256"] == trial["predictions_sha256"]
    for check in summary["seed_0"]:
        assert (check["log_loss_difference"], check["same_model_file"]) == (0.0, True)
    assert (
        summary["y_bar"]
        == json.loads((run["repo"] / train.VOCABULARY).read_text(encoding="utf-8"))["y_bar"]
    )
    assert (
        summary["models"][LR]
        == json.loads((run["repo"] / selection.SELECTION).read_text(encoding="utf-8"))[LR]["index"]
    )
    assert len(summary["files"]) == 2 * (3 * len(SPEC.final_seeds) + 1)
    for name, sha256 in summary["files"].items():
        assert sha256_file(run["copy"] / name) == sha256


def test_finals_resume_without_refitting(run: dict[str, Any]) -> None:
    def no_fit(jobs: Any) -> list[dict[str, Any]]:
        raise AssertionError(f"refitted {jobs[0].stem}")

    code = selection.finals(
        run["repo"], run["arrays"], run["models"], run["copy"], COMMIT, SPEC, no_fit
    )
    assert code == 0


def test_a_tiny_memory_limit_writes_an_over_limit_line_and_the_next_search_reruns_it(
    tmp_path: Path,
) -> None:
    repo, arrays = make_repo(tmp_path, 1_000, 300)
    tiny = dataclasses.replace(SPEC, draws={CTR: (0,)}, memory_limit=2**20)
    code = train.search(repo, arrays, tmp_path / "models", COMMIT, (CTR,), tiny)
    assert code == EXIT_OVER_MEMORY
    (line,) = train.read_lines(repo / train.TRIALS)
    assert tuple(line) == TRIAL_KEYS
    assert (line["status"], line[OWN], line["memory_limit_bytes"]) == (OVER_LIMIT, None, 2**20)
    assert line["vm_hwm_bytes"] > 2**20
    ample = dataclasses.replace(tiny, memory_limit=SPEC.memory_limit)
    assert train.search(repo, arrays, tmp_path / "models", COMMIT, (CTR,), ample) == 0
    assert [r["status"] for r in train.read_lines(repo / train.TRIALS)] == [OVER_LIMIT, COMPLETE]


@pytest.mark.parametrize(
    "args",
    [
        ["--predict-batch", "1000"],
        ["--model", CTR, "--predict-batch", "1000"],
        ["--model", CTR, CVR, "--index", "0", "--predict-batch", "1000"],
        ["--index", "0"],
    ],
)
def test_search_takes_a_prediction_batch_only_for_one_trial(args: list[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        cli.main(["search", "--commit", COMMIT, *args])
    assert stopped.value.code == 2


def test_a_prediction_batch_serves_its_trial_only_and_is_recorded_in_its_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, arrays = make_repo(tmp_path, 1_000, 300)
    spec = dataclasses.replace(SPEC, draws={**SPEC.draws, CTR: (14, 0)}, max_epochs=1)
    monkeypatch.setattr(train, "REGISTERED", spec)
    monkeypatch.setattr(cli, "check_versions", lambda: {"python": "test"})
    common = ["search", "--repo", str(repo), "--arrays", str(arrays), "--models"]
    common += [str(tmp_path / "models"), "--commit", COMMIT, "--model", CTR]
    assert cli.main([*common, "--index", "0", "--predict-batch", "100"]) == 0
    assert cli.main(common) == 0
    lines = train.read_lines(repo / train.TRIALS)
    assert [(r["index"], r["predict_batch"]) for r in lines] == [(0, 100), (14, 16_384)]


def test_arrays_other_than_the_recorded_ones_stop_the_fit(
    data: tuple[train.Data, dict[str, Any], Path], tmp_path: Path
) -> None:
    _, vocab, arrays = data
    changed = json.loads(json.dumps(vocab))
    changed["files"]["y.npy"]["sha256"] = "0" * 64
    with pytest.raises(Exception, match="SHA-256"):
        train.load_data(arrays, changed)
    changed = json.loads(json.dumps(vocab))
    changed["table_sizes"][0] += 1
    with pytest.raises(ValueError, match="table sizes"):
        train.load_data(arrays, changed)


def test_equal_jobs_give_equal_records_except_times(run: dict[str, Any], tmp_path: Path) -> None:
    trials = train.complete(run["lines"])
    record = trials[(ESMM, 14, 0)]
    vocab = json.loads((run["repo"] / train.VOCABULARY).read_text(encoding="utf-8"))
    again = FitJob(
        ESMM,
        14,
        0,
        SPEC,
        str(run["arrays"]),
        vocab,
        str(tmp_path),
        record["model_file"][:-3],
        COMMIT,
    )
    (repeat,) = train.run_guarded_fits([again])
    assert {k: v for k, v in repeat.items() if k not in TIME_KEYS} == {
        k: v for k, v in record.items() if k not in TIME_KEYS
    }
