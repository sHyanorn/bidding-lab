"""Selection from the committed trial records and the final fits (METHODS 6; PREREGISTRATION 5,
6 and S8; D046, D049, D050).

`select` reads only `records/trials.jsonl` and `records/pairs.jsonl`, committed and unchanged,
and opens no data file. `finals` fits the selected configurations at seeds 0 to 4, moves a model
whose final fit has a non-finite validation prediction to its next configuration (S8), and
copies the frozen files outside WSL with their SHA-256 checked (D049).
"""

import dataclasses
import json
import math
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bidding_lab import train
from bidding_lab.anchor import EXIT_OVER_MEMORY, OVER_LIMIT, utc_now, write_json
from bidding_lab.data import sha256_file
from bidding_lab.train import CTCVR_LOSS, CTR, CVR, ESMM, LR, RECORDED_LOSS, Spec

SELECTION = Path("records/selection.json")
FINALS = Path("records/finals.jsonl")
FINALS_SUMMARY = Path("records/finals.json")
PROD = "prod"


class SelectionRefused(RuntimeError):
    """The records are not committed, not unchanged or not complete; nothing was selected."""


def git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    )
    return result.stdout


def check_committed(repo: Path, paths: Sequence[Path]) -> str:
    """Each path tracked by git and equal to HEAD's copy in the working tree; returns the last
    commit that changed any of them."""
    for path in paths:
        tracked = subprocess.run(
            ["git", "-C", str(repo), "ls-files", "--error-unmatch", str(path)],
            capture_output=True,
        )
        if tracked.returncode != 0:
            raise SelectionRefused(f"{path} is not committed")
    changed = git(repo, "status", "--porcelain", "--", *map(str, paths))
    if changed:
        raise SelectionRefused(f"changed since the last commit:\n{changed}")
    return git(repo, "log", "-1", "--format=%H", "--", *map(str, paths)).strip()


def ranked(losses: dict[Any, float]) -> list[Any]:
    """Keys by loss, ties to the smaller key; an infinite or non-finite loss is never selected
    (D032, S8)."""
    return sorted((k for k, v in losses.items() if math.isfinite(v)), key=lambda k: (losses[k], k))


def selected_by(record: dict[str, Any]) -> float:
    """The loss a trial is selected by (D046); a non-finite trial counts as infinite (S8)."""
    return math.inf if record["non_finite"] else float(record[RECORDED_LOSS[record["model"]]])


def complete_pairs(repo: Path, spec: Spec) -> dict[tuple[int, int], dict[str, Any]]:
    """Exactly one line per pair of a CTR and a CVR trial, each made from the predictions its
    trial record names."""
    ctr, cvr = train.trials_of(repo, CTR, spec), train.trials_of(repo, CVR, spec)
    found: dict[tuple[int, int], dict[str, Any]] = {}
    for p in train.read_lines(repo / train.PAIRS):
        key = (p["ctr_index"], p["cvr_index"])
        if key in found or key[0] not in ctr or key[1] not in cvr:
            raise SelectionRefused(f"{train.PAIRS}: pair {key} is repeated or not a trial pair")
        made_from = (ctr[key[0]]["predictions_sha256"], cvr[key[1]]["predictions_sha256"])
        if (p["ctr_predictions_sha256"], p["cvr_predictions_sha256"]) != made_from:
            raise SelectionRefused(f"{train.PAIRS}: pair {key} is not from the recorded trials")
        found[key] = p
    if len(found) != len(ctr) * len(cvr):
        raise SelectionRefused(f"{train.PAIRS}: {len(found)} pairs; expected {len(ctr) * len(cvr)}")
    return found


def select(repo: Path, spec: Spec = train.REGISTERED) -> dict[str, Any]:
    """METHODS 6: ESMM and LR by validation CTCVR log loss, PROD by the pair whose product has
    the smallest (ties to the smaller index, then the smaller CVR index; D046). Writes
    `records/selection.json` with the commit of the records it read; every model's ranking is
    kept for S8's next configuration."""
    records_commit = check_committed(repo, [train.TRIALS, train.PAIRS])
    try:
        trials = {m: train.trials_of(repo, m, spec) for m in (ESMM, LR, CTR, CVR)}
        pair_lines = complete_pairs(repo, spec)
    except ValueError as error:
        raise SelectionRefused(str(error)) from None
    order = {
        ESMM: ranked({i: selected_by(r) for i, r in trials[ESMM].items()}),
        LR: ranked({i: selected_by(r) for i, r in trials[LR].items()}),
        PROD: ranked(
            {
                k: math.inf
                if p["non_finite"]
                or trials[CTR][k[0]]["non_finite"]
                or trials[CVR][k[1]]["non_finite"]
                else float(p[CTCVR_LOSS])
                for k, p in pair_lines.items()
            }
        ),
    }
    empty = [m for m, o in order.items() if not o]
    if empty:
        raise SelectionRefused(f"no trial with a finite validation log loss: {empty}")
    best_pair = order[PROD][0]
    record = {
        "records_commit": records_commit,
        "trials_sha256": sha256_file(repo / train.TRIALS),
        "pairs_sha256": sha256_file(repo / train.PAIRS),
        ESMM: {"index": order[ESMM][0], CTCVR_LOSS: selected_by(trials[ESMM][order[ESMM][0]])},
        PROD: {
            "ctr_index": best_pair[0],
            "cvr_index": best_pair[1],
            CTCVR_LOSS: pair_lines[best_pair][CTCVR_LOSS],
        },
        LR: {
            "index": order[LR][0],
            "c": spec.lr_c[order[LR][0]],
            CTCVR_LOSS: selected_by(trials[LR][order[LR][0]]),
        },
        "order": {ESMM: order[ESMM], PROD: [list(k) for k in order[PROD]], LR: order[LR]},
        "utc": utc_now(),
    }
    write_json(repo / SELECTION, record)
    return record


# Final fits.


def choice(selection: dict[str, Any], failed: set[tuple[str, int]]) -> dict[str, int]:
    """The configuration of each network after S8's moves: ESMM's best index and PROD's best
    pair that use no configuration in `failed` (D050)."""
    esmm = [i for i in selection["order"][ESMM] if (ESMM, i) not in failed]
    prod = [
        (i, j)
        for i, j in selection["order"][PROD]
        if (CTR, i) not in failed and (CVR, j) not in failed
    ]
    if not esmm or not prod:
        raise SelectionRefused(f"S8: no configuration left for {ESMM if not esmm else PROD}")
    return {CTR: prod[0][0], CVR: prod[0][1], ESMM: esmm[0]}


def seed_0_check(final: dict[str, Any], trial: dict[str, Any]) -> dict[str, Any]:
    """PREREGISTRATION 11, reported without a stop: the seed-0 final fit's validation log loss
    against its trial's, and whether the two model files are equal."""
    key = RECORDED_LOSS[final["model"]]
    return {
        "model": final["model"],
        "index": final["index"],
        "log_loss_difference": final[key] - trial[key],
        "same_model_file": final["model_sha256"] == trial["model_sha256"],
        "same_predictions": final["predictions_sha256"] == trial["predictions_sha256"],
    }


def copy_files(
    names: Sequence[str], source: Path, destination: Path, sha256: dict[str, str]
) -> None:
    """D049: each file copied to `destination` and its copy's SHA-256 checked."""
    destination.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copyfile(source / name, destination / name)
        found = sha256_file(destination / name)
        if found != sha256[name]:
            raise RuntimeError(f"{destination / name}: SHA-256 {found}; expected {sha256[name]}")


def finals(
    repo: Path,
    arrays_dir: Path,
    models_dir: Path,
    copy_to: Path,
    commit: str,
    spec: Spec = train.REGISTERED,
    runner: train.Runner = train.run_guarded_fits,
) -> int:
    """CTR-DeepFM and CVR-DeepFM at PROD's pair and ESMM at its configuration, each at the final
    seeds, one process per fit at the prediction batch its trial line records (D050), a line
    appended to `records/finals.jsonl` after each; fits already there are skipped. A non-finite
    validation prediction at any seed moves that model to its next configuration (S8; PROD to
    the next pair, refitting only the network that changes). LR's final model is its selected
    search fit (D037). When every fit is complete, writes `records/finals.json` and copies the
    final files to `copy_to` (D049). Returns 0, or 3 when a fit went over its memory limit."""
    check_committed(repo, [train.TRIALS, train.PAIRS, SELECTION])
    selection = json.loads((repo / SELECTION).read_text(encoding="utf-8"))
    for path, key in ((train.TRIALS, "trials_sha256"), (train.PAIRS, "pairs_sha256")):
        if sha256_file(repo / path) != selection[key]:
            raise SelectionRefused(f"{path} changed after {SELECTION} was written")
    vocabulary = json.loads((repo / train.VOCABULARY).read_text(encoding="utf-8"))
    trials = train.complete(train.read_lines(repo / train.TRIALS))
    while True:
        done = train.complete(train.read_lines(repo / FINALS))
        failed = {(m, i) for (m, i, _), r in done.items() if r["non_finite"]}
        current = choice(selection, failed)
        todo = [(m, i, s) for m, i in current.items() for s in spec.final_seeds]
        todo = [key for key in todo if key not in done]
        if not todo:
            break
        model, index, seed = todo[0]
        predict_batch = trials[(model, index, spec.search_seed)]["predict_batch"]
        job = train.FitJob(
            model,
            index,
            seed,
            dataclasses.replace(spec, predict_batch=predict_batch),
            str(arrays_dir),
            vocabulary,
            str(models_dir),
            train.stem("final", model, index, seed),
            commit,
        )
        (record,) = runner([job])
        train.append_line(repo / FINALS, record)
        if record["status"] == OVER_LIMIT:
            return EXIT_OVER_MEMORY
    lr_index = selection[LR]["index"]
    lr_trial = trials[(LR, lr_index, None)]
    fits = [done[(m, i, s)] for m, i in current.items() for s in spec.final_seeds]
    first = selection[PROD]["ctr_index"], selection[PROD]["cvr_index"], selection[ESMM]["index"]
    moves = [
        {"model": m, "from": f, "to": current[m]}
        for m, f in zip((CTR, CVR, ESMM), first, strict=True)
        if current[m] != f
    ]
    sha256 = {
        r[f"{kind}_file"]: r[f"{kind}_sha256"]
        for r in [*fits, lr_trial]
        for kind in ("model", "predictions")
    }
    copy_files(sorted(sha256), models_dir, copy_to, sha256)
    summary = {
        "selection_sha256": sha256_file(repo / SELECTION),
        "records_commit": selection["records_commit"],
        "models": {**current, LR: lr_index},
        "moves": moves,
        "non_finite_fits": sorted([m, i, s] for (m, i, s), r in done.items() if r["non_finite"]),
        "seed_0": [
            seed_0_check(done[(m, i, spec.search_seed)], trials[(m, i, spec.search_seed)])
            for m, i in current.items()
        ],
        "y_bar": vocabulary["y_bar"],
        "files": sha256,
        "copied_and_checked": len(sha256),
        "commit": commit,
        "utc": utc_now(),
    }
    write_json(repo / FINALS_SUMMARY, summary)
    return 0
