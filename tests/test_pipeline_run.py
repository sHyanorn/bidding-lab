"""The end-to-end run of the M5 pipeline on synthetic data (plan M5.3; D074, D075, D087).

Needs the Go command `replay`: `go test ./cmd/replay` builds it as CI does (GOAMD64=v1) and
runs this module with its path in BIDDING_LAB_REPLAY; without it every test here is skipped.
One synthetic archive of days 0 to 29 goes through R0's counts, R2's checks, the features, rows
and plan commands, 16 small models and their 32 graphs. In a temporary repository of those
records, as the read would run: `dry-run` (committed; run twice for determinism), `rehearse`
(committed), `manifest` (committed), then `read-main` on the synthetic test file.
"""

import json
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime
import pytest
from test_report import committed, missing, results_text

from bidding_lab import hypotheses as hy
from bidding_lab import manifest, pacing, pipeline, reads, synthetic, tables
from bidding_lab.data import sha256_file

REPLAY = os.environ.get("BIDDING_LAB_REPLAY")
LIBRARY = Path(onnxruntime.__file__).parent / "capi" / "libonnxruntime.so.1.31.1"
REPLICATES = 20
# About 290 rows per campaign-day of the 20 synthetic campaigns, so that every one is in scope.
REHEARSAL_ROWS = 40_000

pytestmark = pytest.mark.skipif(
    REPLAY is None, reason="needs the Go command; go test ./cmd/replay builds it and runs this"
)


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


@pytest.fixture(scope="module", autouse=True)
def code_of_this_checkout() -> Iterator[None]:
    """The records live in a temporary repository and the code in this checkout, whose binary
    `go test` builds without VCS settings: D092's code check is switched off here and tested in
    test_pipeline.py and test_read_main.py."""
    patch = pytest.MonkeyPatch()
    patch.setattr(pipeline, "check_code", lambda repo, commit, go: None)
    yield
    patch.undo()


@pytest.fixture(scope="module")
def study(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("pipeline")
    data, repo = synthetic.pipeline_study(root)
    git(repo, "init", "--quiet")
    # read-main commits in this repository too, with the identity of its own configuration.
    git(repo, "config", "user.name", "Synthetic")
    git(repo, "config", "user.email", "synthetic")
    git(repo, "add", "--all")
    git(repo, "commit", "--quiet", "-m", "synthetic records")
    assert REPLAY is not None
    return {"data": data, "repo": repo, "replay": Path(REPLAY)}


def dry_run(study: dict[str, Any], name: str) -> int:
    data: Path = study["data"]
    return pipeline.dry_run(
        study["repo"], data, study["replay"], LIBRARY, data / "m5" / name, REPLICATES
    )


@pytest.fixture(scope="module")
def first(study: dict[str, Any]) -> dict[str, Any]:
    assert dry_run(study, "first") == 0
    record: dict[str, Any] = pipeline.load(study["repo"] / pipeline.DRY_RUN)
    git(study["repo"], "add", str(pipeline.DRY_RUN))
    git(study["repo"], "commit", "--quiet", "-m", "dry run")
    return record


def test_the_dry_run_holds_every_key_and_every_stage(
    study: dict[str, Any], first: dict[str, Any]
) -> None:
    hy.check_results(first)
    assert (first["role"], first["dry_run"], first["read"]) == ("validation", True, None)
    assert [line["stage"] for line in first["stages"]] == list(pipeline.STAGES)
    assert {line["status"] for line in first["stages"]} == {pipeline.COMPLETE}
    counts = [len(line["processes"]) for line in first["stages"]]
    assert counts == [1, 32, 16, 1, 132, 1, 1, 1, 1]
    assert first["scores_comparison"]["equal"] is True
    assert first["scores_comparison"]["not_computed"] == []
    text = json.dumps(first)
    assert str(study["data"]) not in text and str(study["repo"]) not in text
    assert first["commit"] == git(study["repo"], "rev-parse", "HEAD~1")


def test_the_dry_runs_rows_equal_m4s_validation_rows(
    study: dict[str, Any], first: dict[str, Any]
) -> None:
    data: Path = study["data"]
    found = tables.read_table(data / "m5" / "first" / "rows-validation", "rows", tables.ROWS)
    m4 = tables.read_table(data / pacing.M4_DIR / pacing.ROWS_TABLE, "rows", tables.ROWS)
    for name, _, _ in tables.ROWS:
        assert np.array_equal(found.columns[name], m4.columns[name]), name
    assert first["rows"]["rows_sha256"] == found.sha256 != m4.sha256


def test_a_dry_run_refuses_a_dirty_tree(study: dict[str, Any], first: dict[str, Any]) -> None:
    (study["repo"] / "untracked").write_text("x", encoding="utf-8")
    try:
        with pytest.raises(pipeline.InputRefused, match="not clean"):
            dry_run(study, "dirty")
    finally:
        (study["repo"] / "untracked").unlink()
    assert not (study["data"] / "m5" / "dirty").exists()


def test_two_dry_runs_write_equal_tables_and_statistics(
    study: dict[str, Any], first: dict[str, Any]
) -> None:
    assert dry_run(study, "second") == 0
    second = pipeline.load(study["repo"] / pipeline.DRY_RUN)
    git(study["repo"], "checkout", "--quiet", "--", str(pipeline.DRY_RUN))
    for a, b in zip(first["stages"], second["stages"], strict=True):
        assert a["outputs"] == b["outputs"], a["stage"]
    assert len(first["stages"][4]["outputs"]) == 132
    for key in ("h1", "h2", "h3", "h4", "h5", "int8", "rows", "scores_comparison"):
        assert first[key] == second[key], key


@pytest.fixture(scope="module")
def rehearsal(study: dict[str, Any], first: dict[str, Any]) -> dict[str, Any]:
    data: Path = study["data"]
    code = pipeline.rehearse(
        study["repo"],
        data,
        study["replay"],
        LIBRARY,
        data / "m5" / "rehearsal",
        REHEARSAL_ROWS,
        REPLICATES,
    )
    assert code == 0
    record: dict[str, Any] = pipeline.load(study["repo"] / pipeline.REHEARSAL)
    git(study["repo"], "add", str(pipeline.REHEARSAL))
    git(study["repo"], "commit", "--quiet", "-m", "rehearsal")
    return record


def test_the_rehearsal_records_stage_lines_and_no_statistic(rehearsal: dict[str, Any]) -> None:
    assert [line["stage"] for line in rehearsal["stages"]] == list(pipeline.STAGES)
    assert {line["status"] for line in rehearsal["stages"]} == {pipeline.COMPLETE}
    assert rehearsal["source"]["rows"] == REHEARSAL_ROWS and rehearsal["exit_code"] == 0
    assert not {"h1", "h2", "h3", "h4", "h5", "int8"} & set(rehearsal)


@pytest.fixture(scope="module")
def main(
    study: dict[str, Any], rehearsal: dict[str, Any], tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Any]:
    """`manifest`, which refuses runs of the test's small scale until the switch below names it,
    committed, then `read-main` with the registration commit of this repository."""
    repo, data = study["repo"], study["data"]
    copy_to = tmp_path_factory.mktemp("copy")
    with pytest.raises(manifest.ManifestRefused, match="replicates|rows"):
        manifest.write_manifest(repo, data, copy_to)
    patch = pytest.MonkeyPatch()
    # The switch to the end-to-end test's small scale (D092).
    patch.setattr(manifest, "REHEARSAL_ROWS", REHEARSAL_ROWS)
    patch.setattr(manifest, "REPLICATES", REPLICATES)
    manifest.write_manifest(repo, data, copy_to)
    git(repo, "add", str(manifest.MANIFEST))
    git(repo, "commit", "--quiet", "-m", "manifest")
    patch.setattr(reads, "REGISTRATION_COMMIT", git(repo, "rev-list", "--max-parents=0", "HEAD"))
    try:
        code = reads.main_read(repo, data, study["replay"], LIBRARY)
    finally:
        patch.undo()
    assert code == 0
    found: dict[str, Any] = pipeline.load(repo / reads.MAIN_RESULTS)
    return found


def test_the_main_read_runs_the_pipeline_on_the_test_file(
    study: dict[str, Any], first: dict[str, Any], main: dict[str, Any]
) -> None:
    hy.check_results(main)
    repo, data = study["repo"], study["data"]
    assert (main["role"], main["dry_run"], main["read"]["read"]) == ("test", False, "R6")
    log = git(repo, "log", "--format=%s", "-3").splitlines()
    assert log[0].startswith("Record the results of the main read") and "entry" in log[1]
    assert main["entry_commit"] == git(repo, "rev-parse", "HEAD~1")
    assert main["commit"] == main["read"]["commit"] == git(repo, "rev-parse", "HEAD~2")
    ratio = main["h2"]["validation_ratio"]
    assert ratio["value"] == first["h2"]["ratio"]["value"]
    assert ratio["dry_run_sha256"] == sha256_file(repo / pipeline.DRY_RUN)
    assert [d["day"] for d in main["rows"]["days"]] == list(range(22, 29))
    labels = tables.read_header(data / "r6" / "labels-test")[0]["meta"]
    assert labels["normaliser_days"] == [0, 28] and len(labels["parquet_sha256"]) == 2
    plans = pipeline.load(repo / pacing.PLAN_RECORD)["plans"]
    test_plans = {p["slices"]: p["header_sha256"] for p in plans if p["plan_days"] == [0, 21]}
    replays = list((data / "r6" / pipeline.REPLAYS_DIR).iterdir())
    assert len(replays) == 132
    for path in replays:
        meta = tables.read_header(path)[0]["meta"]
        assert meta["plan_sha256"] == test_plans[meta["slices"]]
    assert str(data) not in json.dumps(main) and str(repo) not in json.dumps(main)
    assert not git(repo, "status", "--porcelain", "--untracked-files=all")


def test_the_report_renders_every_contrast_and_level_of_the_main_read(
    main: dict[str, Any],
) -> None:
    """Plan M6.1's completeness test: the tables of docs/RESULTS.md (D097), rendered from the
    synthetic main read and this checkout's other records, hold every contrast and level that
    D075 lists."""
    sources = committed()
    sources["main"] = main
    assert missing(main, results_text(sources)) == []
