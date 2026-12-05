"""The trainer, the trial records and the search (METHODS 5.5 and 6; PREREGISTRATION 5 and S8;
D032, D033, D036 to D039, D046 to D050).

Every fit runs in a process of its own under the memory guard of S8 (`run_fits`), with its thread
count set before torch loads. A network fit trains in batches of 4,096 rows in the order of a
seeded `torch.Generator`, predicts every validation row after each epoch, stops on its own
objective's log loss (D033) and keeps the weights of its best epoch in a file. The `search`
command appends one line per finished trial to `records/trials.jsonl` and skips the trials already
there, so an interrupted search resumes at the trial it lost. `pairs` writes the CTCVR log loss of
every product of a CTR-DeepFM and a CVR-DeepFM trial (D046). Records hold aggregates only;
models and predictions stay in the models directory outside the repository (DATA.md).
"""

import dataclasses
import itertools
import json
import multiprocessing
import os
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from bidding_lab import models, stats
from bidding_lab.anchor import (
    EXIT_OVER_MEMORY,
    GIB,
    OVER_LIMIT,
    SEED,
    THREAD_VARIABLES,
    MemoryGuard,
    checked_file,
    proc_status,
    utc_now,
    write_json,
)
from bidding_lab.data import sha256_file
from bidding_lab.features import FIELDS, TRAINING_DAYS, VALIDATION_DAYS, table_sizes
from bidding_lab.versions import installed_versions

CTR, CVR, ESMM, LR = "ctr-deepfm", "cvr-deepfm", "esmm", "lr"
NETWORKS = (CTR, CVR, ESMM)
MODELS = (*NETWORKS, LR)
# Plan order: LR checks the pipeline end to end, CVR-DeepFM is the cheapest network.
SEARCH_ORDER = (LR, CVR, CTR, ESMM)
COMPLETE = "complete"

# METHODS 6: the grid, enumerated as the Cartesian product, the last parameter fastest.
K = (8, 16, 32)
HIDDEN = ((128, 64), (256, 128), (400, 400, 400))
DROPOUT = (0.0, 0.2, 0.5)
LEARNING_RATE = (1e-3, 3e-3)
LAMBDA_EMB = (0.0, 1e-6, 1e-5)
DRAW_PURPOSE = 2
DRAWS = 10
NETWORK_NUMBER = {CTR: 0, CVR: 1, ESMM: 2}
LR_C = (0.01, 0.1, 1.0, 10.0, 100.0)
# METHODS 5.5 and D036.
BETAS = (0.9, 0.999)
EPS = 1e-8

# The validation log loss each model is selected by (METHODS 6; D046): the DeepFMs' own
# objective, which PROD's pairs combine, and the CTCVR log loss of ESMM and LR.
OWN, CTCVR_LOSS = "own_log_loss", "ctcvr_log_loss"
SELECTED_BY = {CTR: OWN, CVR: OWN, ESMM: CTCVR_LOSS, LR: CTCVR_LOSS}

# One line of records/trials.jsonl or records/finals.jsonl, keys in this order. Nothing
# row-level: scalars, the configuration's hidden widths, one value per epoch, the versions.
TRIAL_KEYS = (
    "model",
    "index",
    "seed",
    "status",
    "k",
    "hidden",
    "dropout",
    "learning_rate",
    "lambda_emb",
    "c",
    OWN,
    CTCVR_LOSS,
    "epoch_log_losses",
    "best_epoch",
    "epochs",
    "non_finite",
    "n_iter",
    "warnings",
    "model_file",
    "model_sha256",
    "predictions_file",
    "predictions_sha256",
    "batch",
    "predict_batch",
    "threads",
    "memory_limit_bytes",
    "vm_hwm_bytes",
    "wall_seconds",
    "epoch_seconds",
    "cpu",
    "versions",
    "commit",
    "utc_start",
    "utc_end",
)
# Keys that differ between two runs of the same fit.
TIME_KEYS = ("vm_hwm_bytes", "wall_seconds", "epoch_seconds", "utc_start", "utc_end")

TRIALS = Path("records/trials.jsonl")
PAIRS = Path("records/pairs.jsonl")
VOCABULARY = Path("records/vocabulary.json")

Int8Array = npt.NDArray[np.int8]
Int32Array = npt.NDArray[np.int32]
Float32Array = npt.NDArray[np.float32]


@dataclass(frozen=True)
class Config:
    k: int
    hidden: tuple[int, ...]
    dropout: float
    learning_rate: float
    lambda_emb: float


def grid() -> list[Config]:
    """The 162 configurations of METHODS 6, by index."""
    return [Config(*c) for c in itertools.product(K, HIDDEN, DROPOUT, LEARNING_RATE, LAMBDA_EMB)]


def draws(network: str) -> tuple[int, ...]:
    """The 10 configurations run for `network`, in draw order (METHODS 6)."""
    rng = np.random.default_rng([SEED, DRAW_PURPOSE, NETWORK_NUMBER[network]])
    return tuple(int(i) for i in rng.choice(len(grid()), DRAWS, replace=False))


@dataclass(frozen=True)
class Spec:
    """What the search and the final fits run. `REGISTERED` is METHODS 5.5 and 6 with D036 to
    D039; tests run smaller ones. `predict_batch` is the lever S8 names for a step over its memory
    limit."""

    draws: dict[str, tuple[int, ...]] = field(
        default_factory=lambda: {n: draws(n) for n in NETWORKS}
    )
    lr_c: tuple[float, ...] = LR_C
    batch: int = 4_096
    max_epochs: int = 10
    patience: int = 2
    search_seed: int = 0
    final_seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    threads: int = 4
    memory_limit: int = 3 * GIB
    predict_batch: int = 16_384

    def indices(self, model: str) -> tuple[int, ...]:
        """Configuration indices of `model`'s trials: grid indices, or LR's `C` indices."""
        return tuple(range(len(self.lr_c))) if model == LR else self.draws[model]


REGISTERED = Spec()


# The encoded arrays of the `features` command.


@dataclass(frozen=True)
class Split:
    """Rows of a set of days: indices `[n, 11]` and the three labels (METHODS 2)."""

    x: Int32Array
    click: Int8Array
    lc: Int8Array
    y: Int8Array

    def rows(self, mask: npt.NDArray[np.bool_]) -> Split:
        return Split(self.x[mask], self.click[mask], self.lc[mask], self.y[mask])


@dataclass(frozen=True)
class Data:
    sizes: list[int]
    train: Split
    validation: Split


def load_data(arrays_dir: Path, vocabulary: dict[str, Any]) -> Data:
    """The arrays `features` wrote, each checked against its bytes and SHA-256 in the vocabulary
    record; table sizes from the vocabularies (`features.table_sizes`); every index checked
    against its field's table; training days 0 to 18 and validation days 19 to 21 (METHODS 3)."""
    arrays: dict[str, npt.NDArray[Any]] = {}
    for name, expected in vocabulary["files"].items():
        path = arrays_dir / name
        checked_file(path, expected)
        arrays[Path(name).stem] = np.load(path, allow_pickle=False)
    sizes = table_sizes({f: arrays[f"vocabulary-{f}"] for f in FIELDS})
    if sizes != vocabulary["table_sizes"]:
        raise ValueError(f"table sizes {sizes}; the record has {vocabulary['table_sizes']}")
    models.check_indices(arrays["x"], sizes)
    every = Split(arrays["x"], arrays["click"], arrays["lc"], arrays["y"])
    day = arrays["day"]
    training = day <= TRAINING_DAYS[1]
    validation = (day >= VALIDATION_DAYS[0]) & (day <= VALIDATION_DAYS[1])
    return Data(sizes, every.rows(training), every.rows(validation))


# One fit.


def training_rows(model: str, train: Split) -> Split:
    """CVR-DeepFM trains on clicked impressions with label `lc`; the other models on every
    training impression (METHODS 2 and 5.3)."""
    return train.rows(train.click == 1) if model == CVR else train


def batches(n: int, batch: int, generator: torch.Generator) -> Iterator[torch.Tensor]:
    """One epoch: a permutation of the `n` training rows from the fit's generator, drawn in
    sequence across epochs, cut into batches of `batch` rows with the last partial batch kept
    (D038)."""
    order = torch.randperm(n, generator=generator)
    for start in range(0, n, batch):
        yield order[start : start + batch]


def build(model: str, sizes: Sequence[int], config: Config) -> models.DeepFM | models.ESMM:
    network = models.ESMM if model == ESMM else models.DeepFM
    return network(sizes, config.k, config.hidden, config.dropout)


def objective(
    network: models.DeepFM | models.ESMM, model: str, rows: Split, idx: torch.Tensor, lam: float
) -> torch.Tensor:
    """The training loss of one batch: each model's own objective with the embedding penalty."""
    i = idx.numpy()
    x = torch.from_numpy(rows.x[i]).long()
    if isinstance(network, models.ESMM):
        click, y = torch.from_numpy(rows.click[i]), torch.from_numpy(rows.y[i])
        return network.objective(x, click, y, lam)
    label = rows.lc if model == CVR else rows.click
    return network.objective(x, torch.from_numpy(label[i]), lam)


def predict(model: torch.nn.Module, x: Int32Array, batch: int) -> Float32Array:
    """Float32 predictions of every row in eval mode, `batch` rows at a time: `[n]`, or for ESMM
    `[3, n]` (`pctr`, `pcvr`, `pctcvr`)."""
    model.eval()
    parts: list[Float32Array] = []
    with torch.inference_mode():
        for start in range(0, x.shape[0], batch):
            out = model(torch.from_numpy(x[start : start + batch]).long())
            parts.append(torch.stack(out).numpy() if isinstance(out, tuple) else out.numpy())
    return np.concatenate(parts, axis=-1)


def log_loss(label: Int8Array, p: Float32Array) -> float:
    """D032's log loss; a non-finite prediction makes it infinite (S8)."""
    if not np.isfinite(p).all():
        return float("inf")
    return stats.log_loss(label, p)


def own_log_loss(model: str, validation: Split, out: Float32Array) -> float:
    """D033: the model's own objective on validation rows, without the penalty: `click` on every
    row for CTR-DeepFM; `lc` on clicked rows for CVR-DeepFM; for ESMM, `pctr` on `click` plus
    `pctcvr` on `y`, both on every row."""
    if model == ESMM:
        return log_loss(validation.click, out[0]) + log_loss(validation.y, out[2])
    if model == CVR:
        clicked = validation.click == 1
        return log_loss(validation.lc[clicked], out[clicked])
    return log_loss(validation.click, out)


def train_epochs(
    max_epochs: int, patience: int, run_epoch: Callable[[int], float], keep: Callable[[], None]
) -> tuple[list[float], int]:
    """Early stopping (METHODS 5.5): `run_epoch(e)` trains epoch `e` and returns its validation
    loss; the best epoch has the strictly lowest loss, ties to the earlier, and `keep` saves its
    weights. Training stops after `patience` epochs without improvement or at `max_epochs`.
    Returns every epoch's loss and the best epoch, from 1."""
    losses: list[float] = []
    best = 0
    for epoch in range(1, max_epochs + 1):
        losses.append(run_epoch(epoch))
        if best == 0 or losses[-1] < losses[best - 1]:
            best = epoch
            keep()
        elif epoch - best == patience:
            break
    return losses, best


@dataclass(frozen=True)
class FitJob:
    """One fit: a trial (seed 0), a final fit, or a timing run. Picklable for its own process."""

    model: str
    index: int
    seed: int | None
    spec: Spec
    arrays_dir: str
    vocabulary: dict[str, Any]
    models_dir: str
    stem: str
    commit: str


def cpu_model() -> str:
    with open("/proc/cpuinfo", encoding="utf-8") as f:
        for line in f:
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return "unknown"


def line(job: FitJob, **values: Any) -> dict[str, Any]:
    """A record line with every key of `TRIAL_KEYS`: the job's own, then `values`, and None for
    what does not apply."""
    config: dict[str, Any] = {}
    if job.model == LR:
        config["c"] = job.spec.lr_c[job.index]
    else:
        c = grid()[job.index]
        config |= {
            "k": c.k,
            "hidden": list(c.hidden),
            "dropout": c.dropout,
            "learning_rate": c.learning_rate,
            "lambda_emb": c.lambda_emb,
        }
    known = {
        "model": job.model,
        "index": job.index,
        "seed": job.seed,
        **config,
        "batch": None if job.model == LR else job.spec.batch,
        "predict_batch": job.spec.predict_batch,
        "threads": job.spec.threads,
        "memory_limit_bytes": job.spec.memory_limit,
        "cpu": cpu_model(),
        "versions": installed_versions(),
        "commit": job.commit,
        **values,
    }
    unknown = set(known) - set(TRIAL_KEYS)
    if unknown:
        raise KeyError(f"not record keys: {sorted(unknown)}")
    return {k: known.get(k) for k in TRIAL_KEYS}


def files(job: FitJob) -> tuple[Path, Path]:
    directory = Path(job.models_dir)
    return directory / f"{job.stem}.pt", directory / f"{job.stem}.npy"


def written(model_path: Path, predictions_path: Path, out: Float32Array) -> dict[str, Any]:
    np.save(predictions_path, out, allow_pickle=False)
    return {
        "model_file": model_path.name,
        "model_sha256": sha256_file(model_path),
        "predictions_file": predictions_path.name,
        "predictions_sha256": sha256_file(predictions_path),
    }


def fit_network(job: FitJob, data: Data) -> dict[str, Any]:
    """Seed, build, train with early stopping and keep the best epoch's weights by
    `models.save`; reload them by `models.load` and predict every validation row, which must
    equal the best epoch's predictions bit for bit."""
    if job.seed is None:
        raise ValueError(f"{job.stem}: a network fit needs a seed")
    utc_start, start = utc_now(), time.monotonic()
    config = grid()[job.index]
    rows = training_rows(job.model, data.train)
    torch.manual_seed(job.seed)
    network = build(job.model, data.sizes, config)
    optimizer = torch.optim.Adam(
        network.parameters(),
        lr=config.learning_rate,
        betas=BETAS,
        eps=EPS,
        weight_decay=0.0,
        fused=True,
    )
    generator = torch.Generator().manual_seed(job.seed)
    model_path, predictions_path = files(job)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    epoch_seconds: list[float] = []
    out: dict[str, Float32Array] = {}

    def run_epoch(epoch: int) -> float:
        began = time.monotonic()
        network.train()
        for idx in batches(rows.x.shape[0], job.spec.batch, generator):
            loss = objective(network, job.model, rows, idx, config.lambda_emb)
            optimizer.zero_grad()
            torch.autograd.backward(loss)
            optimizer.step()
        out["last"] = predict(network, data.validation.x, job.spec.predict_batch)
        epoch_seconds.append(round(time.monotonic() - began, 1))
        return own_log_loss(job.model, data.validation, out["last"])

    def keep() -> None:
        models.save(network, model_path)
        out["best"] = out["last"]

    losses, best = train_epochs(job.spec.max_epochs, job.spec.patience, run_epoch, keep)
    final = predict(models.load(model_path), data.validation.x, job.spec.predict_batch)
    if not np.array_equal(final, out["best"], equal_nan=True):
        raise RuntimeError(
            f"{model_path}: the saved weights do not give epoch {best}'s predictions"
        )
    return line(
        job,
        status=COMPLETE,
        own_log_loss=losses[best - 1],
        ctcvr_log_loss=log_loss(data.validation.y, final[2]) if job.model == ESMM else None,
        epoch_log_losses=losses,
        best_epoch=best,
        epochs=len(losses),
        non_finite=not bool(np.isfinite(final).all()),
        **written(model_path, predictions_path, final),
        vm_hwm_bytes=proc_status("VmHWM"),
        wall_seconds=round(time.monotonic() - start, 1),
        epoch_seconds=epoch_seconds,
        utc_start=utc_start,
        utc_end=utc_now(),
    )


def fit_lr_trial(job: FitJob, data: Data) -> dict[str, Any]:
    """LR at `C = lr_c[index]` on every training row (METHODS 5.2; D037)."""
    utc_start, start = utc_now(), time.monotonic()
    lr, fit = models.fit_lr(data.train.x, data.train.y, data.sizes, job.spec.lr_c[job.index])
    model_path, predictions_path = files(job)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    models.save(lr, model_path)
    out = predict(models.load(model_path), data.validation.x, job.spec.predict_batch)
    return line(
        job,
        status=COMPLETE,
        ctcvr_log_loss=log_loss(data.validation.y, out),
        epoch_log_losses=[],
        epoch_seconds=[],
        non_finite=not bool(np.isfinite(out).all()),
        n_iter=fit["n_iter"],
        warnings=fit["warnings"],
        **written(model_path, predictions_path, out),
        vm_hwm_bytes=proc_status("VmHWM"),
        wall_seconds=round(time.monotonic() - start, 1),
        utc_start=utc_start,
        utc_end=utc_now(),
    )


def fit(job: FitJob, data: Data) -> dict[str, Any]:
    return fit_lr_trial(job, data) if job.model == LR else fit_network(job, data)


# A process per fit (PREREGISTRATION S8; D039).


def run_fits(jobs: Sequence[FitJob], outs: Sequence[str]) -> None:
    """In a process of its own: the threads of D039, deterministic algorithms, the memory guard;
    then the arrays and each job in order, its record to the matching `out`. Above the limit the
    guard writes an over-limit line for the job that runs and ends the process."""
    spec = jobs[0].spec
    torch.set_num_threads(spec.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    running = [0]

    def over_limit(rss: int, hwm: int) -> None:
        job = jobs[running[0]]
        write_json(Path(outs[running[0]]), line(job, status=OVER_LIMIT, vm_hwm_bytes=hwm))

    guard = MemoryGuard(spec.memory_limit, over_limit)
    guard.start()
    try:
        data = load_data(Path(jobs[0].arrays_dir), jobs[0].vocabulary)
        for i, (job, out) in enumerate(zip(jobs, outs, strict=True)):
            running[0] = i
            write_json(Path(out), fit(job, data))
    finally:
        guard.stop()
    if proc_status("VmHWM") > spec.memory_limit:
        # The peak passed the limit after the guard's last reading.
        over_limit(proc_status("VmRSS"), proc_status("VmHWM"))


class FitFailed(RuntimeError):
    """A fit's process ended without a record: an error, or a signal such as the kernel's."""


def run_guarded_fits(jobs: Sequence[FitJob]) -> list[dict[str, Any]]:
    """Run `jobs` in order in one new process (the search and the finals give one job each) with
    the thread variables set before torch loads; return their records. A process ended by the
    memory guard returns the records written until then, the last an over-limit line."""
    threads = {job.spec.threads for job in jobs}
    if len(threads) != 1:
        raise ValueError(f"one process runs one thread count; got {sorted(threads)}")
    with tempfile.TemporaryDirectory() as tmp:
        outs = [str(Path(tmp) / f"{i}.json") for i in range(len(jobs))]
        saved = {name: os.environ.get(name) for name in THREAD_VARIABLES}
        os.environ.update(dict.fromkeys(THREAD_VARIABLES, str(threads.pop())))
        try:
            process = multiprocessing.get_context("spawn").Process(
                target=run_fits, args=(list(jobs), outs)
            )
            process.start()
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        process.join()
        records = [
            json.loads(Path(o).read_text(encoding="utf-8")) for o in outs if Path(o).exists()
        ]
    if process.exitcode == EXIT_OVER_MEMORY and records and records[-1]["status"] == OVER_LIMIT:
        return records
    if process.exitcode != 0 or len(records) != len(jobs):
        raise FitFailed(
            f"the fit process of {jobs[0].stem} ended with exit code {process.exitcode}"
        )
    return records


Runner = Callable[[Sequence[FitJob]], list[dict[str, Any]]]


# Records.


def append_line(path: Path, record: dict[str, Any]) -> None:
    """Append one JSON line in a single write, flushed to disk before the next trial starts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def complete(lines: Sequence[dict[str, Any]]) -> dict[tuple[str, int, int | None], dict[str, Any]]:
    """The complete lines by (model, index, seed); a second complete line of one fit stops."""
    found: dict[tuple[str, int, int | None], dict[str, Any]] = {}
    for record in lines:
        if record["status"] != COMPLETE:
            continue
        key = (record["model"], record["index"], record["seed"])
        if key in found:
            raise ValueError(f"two complete lines of {key}")
        found[key] = record
    return found


def stem(prefix: str, model: str, index: int, seed: int | None) -> str:
    return f"{prefix}-{model}-{index}" + ("" if seed is None else f"-seed{seed}")


def trial_seed(model: str, spec: Spec) -> int | None:
    """LR has no seed (PREREGISTRATION 5); every network trial uses the search seed."""
    return None if model == LR else spec.search_seed


def search(
    repo: Path,
    arrays_dir: Path,
    models_dir: Path,
    commit: str,
    order: Sequence[str] = SEARCH_ORDER,
    spec: Spec = REGISTERED,
    runner: Runner = run_guarded_fits,
) -> int:
    """Every trial of the models in `order` not yet complete in `records/trials.jsonl`, one
    process each, a line appended after each. Returns 0, or 3 when a trial went over its memory
    limit: its line says so, and the next search runs it again (S8)."""
    vocabulary = json.loads((repo / VOCABULARY).read_text(encoding="utf-8"))
    over = False
    for model in order:
        for index in spec.indices(model):
            seed = trial_seed(model, spec)
            if (model, index, seed) in complete(read_lines(repo / TRIALS)):
                continue
            job = FitJob(
                model,
                index,
                seed,
                spec,
                str(arrays_dir),
                vocabulary,
                str(models_dir),
                stem("trial", model, index, seed),
                commit,
            )
            (record,) = runner([job])
            append_line(repo / TRIALS, record)
            over |= record["status"] == OVER_LIMIT
    return EXIT_OVER_MEMORY if over else 0


def trials_of(repo: Path, model: str, spec: Spec) -> dict[int, dict[str, Any]]:
    """The complete trial line of every configuration of `model`; stops if one is missing."""
    found = complete(read_lines(repo / TRIALS))
    seed = trial_seed(model, spec)
    missing = [i for i in spec.indices(model) if (model, i, seed) not in found]
    if missing:
        raise ValueError(f"{TRIALS}: no complete trial of {model} at indices {missing}")
    return {i: found[(model, i, seed)] for i in spec.indices(model)}


def checked_predictions(models_dir: Path, record: dict[str, Any]) -> Float32Array:
    path = models_dir / record["predictions_file"]
    sha256 = sha256_file(path)
    if sha256 != record["predictions_sha256"]:
        raise ValueError(f"{path}: SHA-256 {sha256}; its record has {record['predictions_sha256']}")
    out: Float32Array = np.load(path, allow_pickle=False)
    return out


def pairs(repo: Path, arrays_dir: Path, models_dir: Path, spec: Spec = REGISTERED) -> None:
    """D046: for every CTR-DeepFM and CVR-DeepFM trial, the CTCVR log loss on every validation
    row of `pctr x pcvr`, a float32 product; one line per pair to `records/pairs.jsonl`, CTR in
    draw order, then CVR in draw order."""
    vocabulary = json.loads((repo / VOCABULARY).read_text(encoding="utf-8"))
    y = load_data(arrays_dir, vocabulary).validation.y
    ctr, cvr = trials_of(repo, CTR, spec), trials_of(repo, CVR, spec)
    cvr_out = {j: checked_predictions(models_dir, r) for j, r in cvr.items()}
    lines = []
    for i, ctr_record in ctr.items():
        pctr = checked_predictions(models_dir, ctr_record)
        for j, cvr_record in cvr.items():
            product = pctr * cvr_out[j]
            lines.append(
                {
                    "ctr_index": i,
                    "cvr_index": j,
                    CTCVR_LOSS: log_loss(y, product),
                    "non_finite": not bool(np.isfinite(product).all()),
                    "ctr_predictions_sha256": ctr_record["predictions_sha256"],
                    "cvr_predictions_sha256": cvr_record["predictions_sha256"],
                }
            )
    path = repo / PAIRS
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(p) + "\n" for p in lines), encoding="utf-8", newline="\n")


def pilot(
    repo: Path, arrays_dir: Path, model: str, index: int, commit: str, spec: Spec = REGISTERED
) -> dict[str, Any]:
    """D039's pilot: one epoch of one configuration at seed 0, timed, in its own process under
    the memory guard; files to a temporary directory, no trial record."""
    vocabulary = json.loads((repo / VOCABULARY).read_text(encoding="utf-8"))
    one_epoch = dataclasses.replace(spec, max_epochs=1)
    with tempfile.TemporaryDirectory() as tmp:
        job = FitJob(model, index, 0, one_epoch, str(arrays_dir), vocabulary, tmp, "pilot", commit)
        (record,) = run_guarded_fits([job])
    return record
