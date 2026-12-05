"""Synthetic files with the columns of the released file, synthetic encoded arrays, and the
synthetic run of M4, for tests, CI and the determinism run. No real row is used."""

import gzip
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from scipy.special import expit

from bidding_lab import features, models, pacing, serving
from bidding_lab.anchor import write_json
from bidding_lab.checks import SCHEMA, STUDY_COLUMNS, run_checks
from bidding_lab.counts import last_click, write_counts
from bidding_lab.data import COLUMNS, FILE_NAME, sha256_file
from bidding_lab.features import FIELDS, VALIDATION_DAYS
from bidding_lab.selection import FINALS_SUMMARY
from bidding_lab.versions import installed_versions

Row = Mapping[str, object]

# A row without click or conversion. The README gives -1 for a missing conversion timestamp
# and id; -1 for the click columns is assumed.
DEFAULTS: dict[str, object] = {
    **dict.fromkeys(COLUMNS, 0),
    "conversion_timestamp": -1,
    "conversion_id": -1,
    "click_pos": -1,
    "click_nb": -1,
    "time_since_last_click": -1,
    "cost": 0.0,
    "cpo": 0.0,
}


def write_tsv_gz(path: Path, rows: Iterable[Row]) -> None:
    """Write `rows` as a gzipped TSV with a header; columns a row leaves out take DEFAULTS."""
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        f.write("\t".join(COLUMNS) + "\n")
        for row in rows:
            unknown = set(row) - set(COLUMNS)
            if unknown:
                raise KeyError(f"unknown columns {sorted(unknown)}")
            values = {**DEFAULTS, **row}
            f.write("\t".join(str(values[c]) for c in COLUMNS) + "\n")


def random_rows(n: int, n_days: int, seed: int) -> list[dict[str, int | float]]:
    """`n` random rows over `n_days` days, sorted by timestamp."""
    rng = np.random.default_rng(seed)
    timestamps = np.sort(rng.integers(0, n_days * 86_400, n))
    rows: list[dict[str, int | float]] = []
    for i, t in enumerate(timestamps):
        click = int(rng.random() < 0.3)
        conversion = int(rng.random() < 0.2)
        row: dict[str, int | float] = {
            "timestamp": int(t),
            "uid": int(rng.integers(0, 1_000)),
            "campaign": int(rng.integers(0, 20)),
            "click": click,
            "conversion": conversion,
            "cost": round(float(rng.random()) * 1e-3, 8),
            "cpo": round(float(rng.random()) * 10, 6),
            **{f"cat{j}": int(rng.integers(0, 50)) for j in range(1, 10)},
        }
        if conversion:
            click_nb = int(rng.integers(1, 5))
            row |= {
                "conversion_timestamp": int(t) + int(rng.integers(1, 86_400)),
                "conversion_id": i,
                "attribution": int(rng.random() < 0.5),
                "click_nb": click_nb,
                "click_pos": int(rng.integers(0, click_nb)),
            }
        if click:
            row["time_since_last_click"] = int(rng.integers(0, 86_400))
        rows.append(row)
    return rows


# Synthetic encoded arrays in the layout the `features` command writes (features.Encoded).

FIELD_COUNT = 11
# Rates of the training days (records/counts.json): clicks per row, and lc per click.
CLICK_RATE = 0.357
LC_PER_CLICK = 0.0372
TRAINING_DAY_COUNT = 19
VALIDATION_DAY_COUNT = 3


def _intercept(z: npt.NDArray[np.float64], rate: float) -> float:
    """The intercept `b` with `mean(sigmoid(b + z)) = rate`, by bisection."""
    low, high = -30.0, 30.0
    for _ in range(60):
        mid = (low + high) / 2
        if float(expit(mid + z).mean()) < rate:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def encoded_features(
    directory: Path, training_rows: int, validation_rows: int, sizes: Sequence[int], seed: int = 0
) -> dict[str, Any]:
    """Write synthetic vocabularies and arrays of days 0 to 21 to `directory`, one `.npy` per
    array as the `features` command names them, and return a record with the keys of
    `records/vocabulary.json` that the trainer reads: `table_sizes`, `files` and `y_bar`.

    Each field's index is uniform over its table; `click` and `lc` follow fixed logistic models of
    the indices at the training days' rates, and `lc` is 1 only on clicked rows, as in the file."""
    if len(sizes) != FIELD_COUNT:
        raise ValueError(f"{len(sizes)} table sizes; expected {FIELD_COUNT}")
    rng = np.random.default_rng(seed)
    n = training_rows + validation_rows
    x = np.empty((n, FIELD_COUNT), dtype=np.int32)
    for j, size in enumerate(sizes):
        x[:, j] = rng.integers(0, size, n, dtype=np.int32)
    z_click, z_lc = np.zeros(n), np.zeros(n)
    for z in (z_click, z_lc):
        for j, size in enumerate(sizes):
            z += rng.normal(0.0, 0.5, size)[x[:, j]]
    sample = slice(0, min(n, 200_000))
    p_click = expit(_intercept(z_click[sample], CLICK_RATE) + z_click)
    p_lc = expit(_intercept(z_lc[sample], LC_PER_CLICK) + z_lc)
    click = (rng.random(n) < p_click).astype(np.int8)
    lc = (click * (rng.random(n) < p_lc)).astype(np.int8)
    day = np.concatenate(
        [
            np.sort(rng.integers(0, TRAINING_DAY_COUNT, training_rows)),
            np.sort(rng.integers(0, VALIDATION_DAY_COUNT, validation_rows)) + TRAINING_DAY_COUNT,
        ]
    ).astype(np.int16)
    arrays: dict[str, npt.NDArray[Any]] = {
        **{
            f"vocabulary-{field}": np.arange(1, size, dtype=np.int64) * 7
            for field, size in zip(FIELDS, sizes, strict=True)
        },
        "x": x,
        "day": day,
        "click": click,
        "lc": lc,
        "y": click * lc,
    }
    directory.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, Any]] = {}
    for stem, array in arrays.items():
        path = directory / f"{stem}.npy"
        np.save(path, array, allow_pickle=False)
        files[path.name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    positives = int(np.count_nonzero(lc[:training_rows]))
    return {
        "table_sizes": [int(s) for s in sizes],
        "files": files,
        "y_bar": {
            "value": positives / training_rows,
            "positives": positives,
            "rows": training_rows,
        },
    }


# The synthetic run of CI (D058; SPEC 5): rows of days 0 to 21, the validation rows table and the
# plan tables of D052, four small models exported and scored as the frozen ones are.

SERVING_SIZES = (5, 3, 4, 2, 6, 3, 2, 4, 3, 5, 24)
SERVING_DAYS = 22
SERVING_CAMPAIGNS = range(1, 12)
# Campaign-days at the edges of METHODS 9's scope: 199 rows (out), 200 rows (in); campaign 3 has
# no spend on day 20; campaign 10 first appears on day 19 and campaign 11 spends nothing before
# day 19, so both take the default plan of days 0 to 18.
FIXED_ROWS = {1: 199, 2: 200, 3: 260, 10: 300, 11: 250}
SWAPPED = 0.01


def serving_rows(seed: int) -> dict[str, npt.NDArray[Any]]:
    """Rows of days 0 to 21 in file order: each campaign spends by its own hourly profile, at
    whole minutes so that timestamps tie, with 15% of costs 0, and values conversions on its own
    scale, so that budgets bind on some campaign-days and not on others; the rows are sorted by
    timestamp, then 1% of neighbours swapped, so the replays' stable sort reorders rows."""
    rng = np.random.default_rng(seed)
    profile = {c: rng.dirichlet(np.full(24, 0.7)) for c in SERVING_CAMPAIGNS}
    value = {c: rng.uniform(1.0, 4.0) * 10.0 for c in SERVING_CAMPAIGNS}
    parts: list[tuple[npt.NDArray[Any], ...]] = []
    for day in range(SERVING_DAYS):
        for campaign in SERVING_CAMPAIGNS:
            if campaign == 10 and day < VALIDATION_DAYS[0]:
                continue
            n = FIXED_ROWS.get(campaign) or int(rng.integers(220, 700))
            hour = rng.choice(24, n, p=profile[campaign])
            t = day * pacing.DAY + hour * 3600 + rng.integers(0, 60, n) * 60
            cost = 0.08 * rng.exponential(1.0, n) * (rng.random(n) > 0.15)
            if (campaign, day) == (3, 20) or (campaign == 11 and day < VALIDATION_DAYS[0]):
                cost = np.zeros(n)
            y = (rng.random(n) < 0.05).astype(np.int8)
            cpo = rng.uniform(0.1, 1.0, n) * value[campaign]
            parts.append((t, np.full(n, campaign), cost, cpo, y))
    columns = [np.concatenate([p[k] for p in parts]) for k in range(5)]
    order = np.argsort(columns[0], kind="stable")
    for i in np.flatnonzero(rng.random(order.size - 1) < SWAPPED):
        order[i], order[i + 1] = order[i + 1], order[i]
    names = ("timestamp", "campaign", "cost", "cpo", "y")
    return {name: column[order] for name, column in zip(names, columns, strict=True)}


def serving_models(seed: int) -> dict[str, models.DeepFM | models.ESMM | models.LR]:
    """Small models with weights spread so that scores vary, under the frozen models' file
    names, which the replays require of their graphs (D072)."""
    torch.manual_seed(seed)
    found: dict[str, models.DeepFM | models.ESMM | models.LR] = {
        "final-ctr-deepfm-37-seed0.pt": models.DeepFM(SERVING_SIZES, 4, [16, 8], 0.0),
        "final-cvr-deepfm-64-seed0.pt": models.DeepFM(SERVING_SIZES, 8, [8], 0.2),
        "final-esmm-38-seed0.pt": models.ESMM(SERVING_SIZES, 4, [16, 8], 0.0),
        "trial-lr-1.pt": models.LR(SERVING_SIZES),
    }
    with torch.no_grad():
        for model in found.values():
            if isinstance(model, models.LR):
                model.coef.normal_(0, 0.5)
                model.intercept.fill_(-2.0)
            else:
                for p in model.parameters():
                    p.normal_(0, 0.3)
    return found


def serving_run(directory: Path, seed: int = 0) -> None:
    """Write into `directory` the inputs of the end-to-end run: the rows table `rows` of days 19
    to 21, the four plan tables of D052, the models in `m3/` with their SHA-256 in
    `repo/records/finals.json`, their float32 and int8 graphs in `graphs/` with
    `repo/records/exports.json`, and Python's scores of record of every graph in
    `scores-python/`, by the commands' own functions."""
    rows = serving_rows(seed)
    day = rows["timestamp"] // pacing.DAY
    validation = day >= VALIDATION_DAYS[0]
    rng = np.random.default_rng([seed, 1])
    n = int(validation.sum())
    x = np.stack([rng.integers(0, size, n) for size in SERVING_SIZES], 1)
    names = ("timestamp", "campaign", "cost", "cpo", "y")
    t, c, cost, cpo, y = (rows[k][validation] for k in names)
    pacing.write_rows(directory / "rows", x, t, c, cost, cpo, y, {"synthetic_seed": seed})
    for plan_days in pacing.PLAN_DAYS:
        keep = (day >= plan_days[0]) & (day <= plan_days[1])
        for slices in pacing.SLICES:
            plan = pacing.plan_shares(
                rows["timestamp"][keep], rows["campaign"][keep], rows["cost"][keep], slices
            )
            meta = {"plan_days": list(plan_days), "slices": slices}
            pacing.write_plan(directory / pacing.plan_name(plan_days, slices), plan, meta)
    models_dir = directory / "m3"
    models_dir.mkdir(parents=True)
    files = {}
    for name, model in serving_models(seed).items():
        models.save(model, models_dir / name)
        files[name] = sha256_file(models_dir / name)
    repo = directory / "repo"
    write_json(repo / FINALS_SUMMARY, {"files": files})
    versions = installed_versions()
    graphs = directory / "graphs"
    serving.export(repo, models_dir, graphs, versions, "0" * 40)
    serving.score(repo, graphs, directory / "rows", directory / "scores-python", versions)


# Study files of the M5 pipeline (D074, D086): an archive through R0's counts, R2's checks and
# the features command, with the records each step writes.

SYNTHETIC_LAMBDA = 6.25e-6


def linked_rows(n: int, n_days: int, seed: int) -> list[dict[str, int | float]]:
    """`random_rows` whose converted rows, by threes in time order, share the first one's
    conversion id and attribution, so `U_A` weights divide by sums over several rows and days."""
    rows = random_rows(n, n_days, seed)
    converted = [r for r in rows if r.get("conversion") == 1]
    for k, r in enumerate(converted):
        first = converted[k - k % 3]
        r["conversion_id"] = first["conversion_id"]
        r["attribution"] = first["attribution"]
    return rows


def study_data(
    directory: Path, rows: Sequence[Row], versions: dict[str, str], commit: str
) -> tuple[Path, Path]:
    """Write `rows` as the archive in `directory/data/`, then R0's counts, R2's two Parquet files
    and the features command's vocabularies and arrays by the commands' own functions, with
    `records/counts.json`, `records/checks.json`, `records/vocabulary.json` and
    `results/anchor.json` (λ of the registered fit only) in `directory/repo/`. Returns the data
    directory and the repository."""
    data, repo = directory / "data", directory / "repo"
    data.mkdir(parents=True)
    archive = data / FILE_NAME
    write_tsv_gz(archive, rows)
    sha256 = sha256_file(archive)
    write_counts(archive, repo / "records" / "counts.json", sha256, versions)
    r0 = json.loads((repo / "records" / "counts.json").read_text(encoding="utf-8"))
    record = run_checks(archive, data, r0, sha256, versions, commit)
    write_json(repo / "records" / "checks.json", record)
    features.features(
        data,
        repo / "records" / "checks.json",
        repo / "records" / "counts.json",
        repo / "records" / "vocabulary.json",
        data / "features",
        commit,
    )
    write_json(
        repo / "results" / "anchor.json",
        {"lambda": {"registered": {"lambda": SYNTHETIC_LAMBDA}}},
    )
    return data, repo


# The end-to-end run of the M5 pipeline (plan M5.3): every input of `dry-run` and of the main
# read, written by the commands' own functions from one synthetic archive of days 0 to 29.

PIPELINE_SELECTION = {"lr": 2, "ctr": 5, "cvr": 7, "esmm": 3}
PIPELINE_PACERS = {"pid": 23, "dual": 9}


def pipeline_models(sizes: Sequence[int]) -> dict[str, models.DeepFM | models.ESMM | models.LR]:
    """LR's selected trial and five seeds of CTR-DeepFM, CVR-DeepFM and ESMM, small, with weights
    spread so that scores vary, under the frozen models' file names of `PIPELINE_SELECTION`."""
    s = PIPELINE_SELECTION
    found: dict[str, models.DeepFM | models.ESMM | models.LR] = {}
    torch.manual_seed(0)
    found[f"trial-lr-{s['lr']}.pt"] = models.LR(sizes)
    for seed in range(5):
        found[f"final-ctr-deepfm-{s['ctr']}-seed{seed}.pt"] = models.DeepFM(sizes, 4, [8], 0.0)
        found[f"final-cvr-deepfm-{s['cvr']}-seed{seed}.pt"] = models.DeepFM(sizes, 4, [8], 0.0)
        found[f"final-esmm-{s['esmm']}-seed{seed}.pt"] = models.ESMM(sizes, 4, [8], 0.0)
    with torch.no_grad():
        for model in found.values():
            if isinstance(model, models.LR):
                model.coef.normal_(0, 0.5)
                model.intercept.fill_(-2.0)
            else:
                for p in model.parameters():
                    p.normal_(0, 0.3)
    return found


def pipeline_study(
    directory: Path, rows: int = 150_000, seed: int = 0, commit: str = "0" * 40
) -> tuple[Path, Path]:
    """`study_data` of `linked_rows`, then in the data directory the validation rows table and
    the four plan tables of M4, the 16 models and their 32 graphs; in the repository
    `records/plan.json`, `records/finals.json`, `records/exports.json`,
    `records/selection.json`, `config/pacing.json` and `records/pacing.json` (the configurations
    of `PIPELINE_PACERS` for every model and `r`), and the anchor's label."""
    versions = installed_versions()
    data, repo = study_data(directory, linked_rows(rows, 30, seed), versions, commit)
    records = repo / "records"
    m4 = data / pacing.M4_DIR
    pacing.validation_rows(
        data,
        records / "checks.json",
        records / "vocabulary.json",
        data / "features",
        m4 / pacing.ROWS_TABLE,
    )
    pacing.plans(
        data, records / "checks.json", m4 / pacing.ROWS_TABLE, m4, records / "plan.json", commit
    )
    vocabulary = json.loads((records / "vocabulary.json").read_text(encoding="utf-8"))
    models_dir = data / "m3"
    models_dir.mkdir()
    files = {}
    for name, model in pipeline_models(vocabulary["table_sizes"]).items():
        models.save(model, models_dir / name)
        files[name] = sha256_file(models_dir / name)
    write_json(records / "finals.json", {"files": files})
    serving.export(repo, models_dir, m4 / "graphs", versions, commit)
    s = PIPELINE_SELECTION
    write_json(
        records / "selection.json",
        {
            "records_commit": commit,
            "lr": {"index": s["lr"], "c": 0.1},
            "prod": {"ctr_index": s["ctr"], "cvr_index": s["cvr"]},
            "esmm": {"index": s["esmm"]},
        },
    )
    config = pacing.write_config(repo, repo / pacing.CONFIG)
    by_index = {p: {c["index"]: c for c in config[p]} for p in PIPELINE_PACERS}
    selected = {
        model: {
            str(r): {p: by_index[p][i] for p, i in PIPELINE_PACERS.items()} for r in pacing.R_VALUES
        }
        for model in pacing.MODELS
    }
    write_json(
        records / "pacing.json",
        {
            "records_commit": commit,
            "config_sha256": sha256_file(repo / pacing.CONFIG),
            "selected": selected,
        },
    )
    anchor = repo / "results" / "anchor.json"
    write_json(anchor, {**json.loads(anchor.read_text(encoding="utf-8")), "label": "reproduced"})
    return data, repo


# The rehearsal's source (D079, D088): rows of the test file's shape, values inside the frozen
# vocabularies, written in R2's schema with its own counts.

REHEARSAL_ROWS = 3_537_873
REHEARSAL_GROUP = 1 << 17
# Rates of the test days (records/counts.json): clicks and conversion rows per row; lc per
# attributed conversion row comes from click positions drawn below.
REHEARSAL_CLICK_RATE = 0.366
REHEARSAL_CONVERSION_RATE = 0.05


def rehearsal_source(
    vocabularies_dir: Path, out: Path, rows: int = REHEARSAL_ROWS, seed: int = 0
) -> list[dict[str, int]]:
    """Write `rows` synthetic rows of days 22 to 28 to the Parquet file `out` in R2's schema and
    file order, and return their counts per day as R0 counts them (`rows`, `clicks`,
    `conversion_rows`, `lc`, `click_lc`). Campaigns and `cat1` to `cat9` are drawn uniformly
    from the frozen vocabularies and `time_since_last_click` from the times of the buckets the
    vocabulary of `time_bucket` holds, so every value is inside a vocabulary."""
    rng = np.random.default_rng([seed, 22])
    timestamp = np.sort(rng.integers(22 * pacing.DAY, 29 * pacing.DAY, rows))
    columns: dict[str, npt.NDArray[Any]] = {"timestamp": timestamp}
    for field in ("campaign", *(f"cat{i}" for i in range(1, 10))):
        vocabulary = np.load(vocabularies_dir / f"vocabulary-{field}.npy")
        columns[field] = vocabulary[rng.integers(0, vocabulary.size, rows)]
    click = (rng.random(rows) < REHEARSAL_CLICK_RATE).astype(np.int64)
    conversion = (rng.random(rows) < REHEARSAL_CONVERSION_RATE).astype(np.int64)
    attribution = conversion * (rng.random(rows) < 0.5)
    click_nb = np.where(conversion == 1, rng.integers(1, 5, rows), -1)
    click_pos = np.where(conversion == 1, rng.integers(0, 4, rows) % np.maximum(click_nb, 1), -1)
    buckets = np.load(vocabularies_dir / "vocabulary-time_bucket.npy")
    bucket = buckets[rng.integers(0, buckets.size, rows)]
    # A time inside bucket b: 0 is t < 0, b >= 1 is 2^(b-1) - 1 <= t < 2^b - 1.
    low = np.where(bucket == 0, -1.0, 2.0 ** (np.maximum(bucket, 1) - 1) - 1)
    columns |= {
        "uid": rng.integers(0, 10**6, rows),
        "conversion": conversion,
        "conversion_timestamp": np.where(conversion == 1, timestamp + 3_600, -1),
        "conversion_id": np.where(conversion == 1, rng.integers(0, rows // 3, rows), -1),
        "attribution": attribution,
        "click": click,
        "click_pos": click_pos,
        "click_nb": click_nb,
        "cost": 0.0003 * rng.exponential(1.0, rows) * (rng.random(rows) > 0.15),
        "cpo": rng.uniform(0.5, 50.0, rows),
        "time_since_last_click": low,
    }
    table = pa.table({c: columns[c] for c in STUDY_COLUMNS}, schema=SCHEMA)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        table, out, row_group_size=REHEARSAL_GROUP, compression="zstd", write_statistics=True
    )
    day = timestamp // pacing.DAY
    lc = last_click(attribution, click_pos, click_nb)
    weights = {"clicks": click, "conversion_rows": conversion, "lc": lc, "click_lc": click * lc}
    return [
        {
            "day": d,
            "rows": int((day == d).sum()),
            **{k: int(w[day == d].sum()) for k, w in weights.items()},
        }
        for d in range(22, 29)
    ]
