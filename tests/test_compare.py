import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from bidding_lab import cli, compare, pacing, serving, synthetic, tables
from bidding_lab.versions import VersionMismatch

REPO = Path(__file__).resolve().parent.parent
COMMIT = "0" * 40
VERSIONS = {"python": "test"}
LR_GRAPH = "trial-lr-1.onnx"
# The reference runs the comparison tests copy: LR at r 0.5 on 24 slices.
RUNS = ((pacing.NONE, [0]), (pacing.PID, [0, 7]), (pacing.DUAL, [3]))

Columns = dict[str, npt.NDArray[Any]]
Edit = Callable[[str, Columns, dict[str, Any]], None]


def validation_rows(directory: Path) -> tuple[tables.Table, dict[str, npt.NDArray[Any]]]:
    """The synthetic run's rows: the rows table of days 19 to 21, and all rows of days 0 to 21."""
    rows = synthetic.serving_rows(0)
    keep = rows["timestamp"] // pacing.DAY >= 19
    n = int(keep.sum())
    x = np.zeros((n, 11), dtype=np.int64)
    t, c, cost, cpo, y = (rows[k][keep] for k in ("timestamp", "campaign", "cost", "cpo", "y"))
    pacing.write_rows(directory, x, t, c, cost, cpo, y, {})
    return tables.read_table(directory, "rows", tables.ROWS), rows


def plan_of_days_0_to_18(every: dict[str, npt.NDArray[Any]]) -> pacing.PlanArrays:
    keep = every["timestamp"] // pacing.DAY <= 18
    t, c, cost = (every[k][keep] for k in ("timestamp", "campaign", "cost"))
    return pacing.plan_shares(t, c, cost, 24)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Python reference replays of LR on the synthetic run's rows with random scores."""
    root = tmp_path_factory.mktemp("compare")
    rows, every = validation_rows(root / "rows")
    n = int(rows.columns["timestamp"].shape[0])
    p = np.random.default_rng(3).random(n).astype(np.float32) * np.float32(0.1)
    meta = {"graph": LR_GRAPH, "rows": rows.sha256}
    tables.write_table(root / "scores", "scores", [("p", p)], meta)
    plan = plan_of_days_0_to_18(every)
    pacing.write_plan(root / "plan", plan, {"plan_days": [0, 18], "slices": 24})
    patch = pytest.MonkeyPatch()
    patch.setattr(pacing, "check_versions", lambda: VERSIONS)
    for pacer, indices in RUNS:
        pacing.replay_reference(
            root / "rows",
            [root / "scores"],
            "lr",
            None,
            root / "plan",
            REPO / pacing.CONFIG,
            pacer,
            indices,
            0.5,
            root / "replays",
        )
    patch.undo()
    return root


def lowest_bit_flipped(a: npt.NDArray[Any]) -> None:
    """The first value of `a` one unit in the last place away (floats), one apart (integers) or
    with its lowest bit flipped (bytes)."""
    a.reshape(-1)[:1].view(np.uint8)[0] ^= 1


def replays(tmp_path: Path, built: Path, edit: Edit | None = None) -> Path:
    """The reference tables, and a copy of each as the Go command's, changed by `edit`."""
    out = tmp_path / "replays"
    shutil.copytree(built / "replays", out)
    for path in sorted(out.glob("*-python")):
        header, _ = tables.read_header(path)
        table = tables.read_table(path, "replay", pacing.replay_schema(header["meta"]["pacer"]))
        columns = {name: a.copy() for name, a in table.columns.items()}
        meta = {**table.meta, "replayer": "go", "totals": dict(table.meta["totals"])}
        if edit is not None:
            edit(path.name, columns, meta)
        target = out / path.name.replace("-python", "-go")
        tables.write_table(target, "replay", list(columns.items()), meta)
    return out


def run_check(tmp_path: Path, directory: Path) -> dict[str, Any]:
    return compare.replay_check(directory, tmp_path / "check.json", VERSIONS, COMMIT)


def test_identical_runs(built: Path, tmp_path: Path) -> None:
    record = run_check(tmp_path, replays(tmp_path, built))
    assert record["compared"] == record["identical"] == 4
    assert record["all_identical"] and record["multiplier_ulp"] == 0
    runs = record["runs"]
    assert [(r["pacer"], r["index"]) for r in runs] == [
        ("none", 0),
        ("pid", 0),
        ("pid", 7),
        ("dual", 3),
    ]
    assert [r["multiplier_ulp"] for r in runs] == [None, 0, 0, None]
    assert all(r["campaign_days"] > 20 and r["differs"] == [] for r in runs)
    assert json.loads((tmp_path / "check.json").read_text(encoding="utf-8")) == record


@pytest.mark.parametrize(
    ("pacer", "column"),
    [
        ("none", "day"),
        ("none", "campaign"),
        ("none", "rows"),
        ("none", "wins"),
        ("none", "budget"),
        ("none", "utility"),
        ("none", "value"),
        ("none", "spend"),
        ("none", "tau"),
        ("none", "binding"),
        ("none", "won_sha256"),
        ("pid", "phi"),
        ("dual", "mu"),
    ],
)
def test_one_bit_of_one_campaign_day_makes_a_run_differ(
    built: Path, tmp_path: Path, pacer: str, column: str
) -> None:
    def edit(name: str, columns: Columns, meta: dict[str, Any]) -> None:
        if f"-{pacer}-" in name:
            lowest_bit_flipped(columns[column])

    record = run_check(tmp_path, replays(tmp_path, built, edit))
    differing = [r for r in record["runs"] if not r["identical"]]
    assert [r["pacer"] for r in differing] == [pacer] * (2 if pacer == "pid" else 1)
    assert all(r["differs"] == [f"{column}: 1 campaign-days"] for r in differing)
    assert not record["all_identical"]


@pytest.mark.parametrize("total", ["campaign_days", "binding", "wins", "utility", "value", "spend"])
def test_a_total_that_differs_makes_a_run_differ(built: Path, tmp_path: Path, total: str) -> None:
    def edit(name: str, columns: Columns, meta: dict[str, Any]) -> None:
        if "-dual-" in name:
            value = meta["totals"][total]
            meta["totals"][total] = (
                value + 1 if isinstance(value, int) else float(np.nextafter(value, np.inf))
            )

    record = run_check(tmp_path, replays(tmp_path, built, edit))
    assert [r["differs"] for r in record["runs"]] == [[], [], [], [f"totals {total}"]]


def test_multipliers_are_not_part_of_identity(built: Path, tmp_path: Path) -> None:
    def edit(name: str, columns: Columns, meta: dict[str, Any]) -> None:
        if "-pid-7-" in name:
            multiplier = columns["multiplier"]
            multiplier[2, 5] = np.nextafter(np.nextafter(multiplier[2, 5], 0.0), 0.0)

    record = run_check(tmp_path, replays(tmp_path, built, edit))
    assert record["all_identical"]
    assert [r["multiplier_ulp"] for r in record["runs"]] == [None, 0, 2, None]
    assert record["multiplier_ulp"] == 2


def test_a_campaign_day_missing_from_one_run(built: Path, tmp_path: Path) -> None:
    def edit(name: str, columns: Columns, meta: dict[str, Any]) -> None:
        if "-none-" in name:
            for key, a in columns.items():
                columns[key] = a[:-1]

    record = run_check(tmp_path, replays(tmp_path, built, edit))
    (none,) = [r for r in record["runs"] if r["pacer"] == "none"]
    assert not none["identical"]
    assert none["differs"][0].startswith("day: shape [")


def test_replay_check_refuses_a_run_without_its_go_table(built: Path, tmp_path: Path) -> None:
    directory = replays(tmp_path, built)
    shutil.rmtree(directory / "replay-lr-r0.5-dual-3-s24-go")
    with pytest.raises(ValueError, match=r"no \['go'\] replay table"):
        run_check(tmp_path, directory)


def test_replay_check_refuses_runs_that_read_other_tables(built: Path, tmp_path: Path) -> None:
    def edit(name: str, columns: Columns, meta: dict[str, Any]) -> None:
        if "-dual-" in name:
            meta["plan_sha256"] = "0" * 64

    with pytest.raises(ValueError, match="the two replays read other tables"):
        run_check(tmp_path, replays(tmp_path, built, edit))


def test_replay_check_refuses_two_tables_of_one_replayer(built: Path, tmp_path: Path) -> None:
    directory = replays(tmp_path, built)
    shutil.copytree(directory / "replay-lr-r0.5-none-0-s24-go", directory / "another")
    with pytest.raises(ValueError, match="one table of each"):
        run_check(tmp_path, directory)


def test_the_command_exits_with_s7s_code_when_a_run_differs(
    built: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "check_versions", lambda: VERSIONS)

    def edit(name: str, columns: Columns, meta: dict[str, Any]) -> None:
        if "-none-" in name:
            lowest_bit_flipped(columns["utility"])

    same, differing = replays(tmp_path / "a", built), replays(tmp_path, built, edit)
    for directory, code in ((same, 0), (differing, compare.EXIT_DIFFERS)):
        out = directory.parent / "check.json"
        argv = ["replay-check", "--replays", str(directory), "--out", str(out), "--commit", COMMIT]
        assert cli.main(argv) == code
        assert out.exists()


@pytest.mark.parametrize("command", ["scores-check", "replay-check", "pacing-trials"])
def test_the_commands_check_versions_before_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    def refuse() -> dict[str, str]:
        raise VersionMismatch("numpy: expected 0")

    monkeypatch.setattr(cli, "check_versions", refuse)
    missing = str(tmp_path / "missing")
    argv = {
        "scores-check": ["--repo", missing, "--python", missing, "--go", missing],
        "replay-check": ["--replays", missing, "--out", str(tmp_path / "check.json")],
        "pacing-trials": ["--repo", missing, "--runs", missing],
    }[command]
    commit = [] if command == "pacing-trials" else ["--commit", COMMIT]
    with pytest.raises(VersionMismatch):
        cli.main([command, *argv, *commit])
    assert not (tmp_path / "check.json").exists()


# Go's scores of record against Python's.

GRAPHS = {
    LR_GRAPH: ["p"],
    "final-esmm-38-seed0.onnx": ["pctr", "pcvr", "pctcvr"],
    "final-esmm-38-seed0.int8.onnx": ["pctr", "pcvr", "pctcvr"],
}


def scores_of_record(
    tmp_path: Path, change: Callable[[str, dict[str, Any], Columns], None] | None = None
) -> Path:
    """`records/exports.json` of an LR graph and an ESMM graph with its int8 version, and
    Python's and Go's scores tables of each, equal unless `change` alters Go's."""
    repo = tmp_path / "repo"
    sha = {file: f"{k:064x}" for k, file in enumerate(GRAPHS)}
    lr, esmm, esmm8 = GRAPHS
    record = {
        "graphs": [
            {
                "outputs": GRAPHS[lr],
                "float32": {"file": lr, "sha256": sha[lr]},
                "int8": {"error": "-"},
            },
            {
                "outputs": GRAPHS[esmm],
                "float32": {"file": esmm, "sha256": sha[esmm]},
                "int8": {"file": esmm8, "sha256": sha[esmm8]},
            },
        ]
    }
    (repo / "records").mkdir(parents=True)
    (repo / serving.EXPORTS).write_text(json.dumps(record), encoding="utf-8")
    rng = np.random.default_rng(4)
    for file, outputs in GRAPHS.items():
        columns = {o: rng.random(1000).astype(np.float32) for o in outputs}
        meta = serving.scores_meta(file, sha[file], "r" * 64, VERSIONS)
        stem = Path(file).stem
        tables.write_table(tmp_path / "python" / stem, "scores", list(columns.items()), meta)
        go = {**meta, "scorer": "go", "versions": {"go": "go1.27.4"}}
        if change is not None:
            change(file, go, columns)
        tables.write_table(tmp_path / "go" / stem, "scores", list(columns.items()), go)
    return repo


def scores_check(tmp_path: Path, repo: Path) -> dict[str, Any]:
    return compare.scores_check(repo, tmp_path / "python", tmp_path / "go", VERSIONS, COMMIT)


def test_equal_scores(tmp_path: Path) -> None:
    repo = scores_of_record(tmp_path)
    result = scores_check(tmp_path, repo)
    assert result["equal"] and result["rows"] == 1000
    assert result["go_versions"] == {"go": "go1.27.4"}
    assert [g["file"] for g in result["graphs"]] == list(GRAPHS)
    for graph in result["graphs"]:
        assert set(graph["outputs"]) == set(GRAPHS[graph["file"]])
        assert all(
            o == {"equal": True, "rows_differ": 0, "largest_difference": 0.0}
            for o in graph["outputs"].values()
        )
    record = json.loads((repo / serving.EXPORTS).read_text(encoding="utf-8"))
    assert record["go_python"] == result and len(record["graphs"]) == 2


def test_a_score_one_unit_apart_is_reported(tmp_path: Path) -> None:
    def change(file: str, meta: dict[str, Any], columns: Columns) -> None:
        if file.endswith(".int8.onnx"):
            p = columns["pcvr"]
            p[7] = np.nextafter(p[7], np.float32(2))

    result = scores_check(tmp_path, scores_of_record(tmp_path, change))
    assert not result["equal"]
    found = {(g["file"], o): v for g in result["graphs"] for o, v in g["outputs"].items()}
    differing = {k: v for k, v in found.items() if not v["equal"]}
    ((key, value),) = differing.items()
    assert key == ("final-esmm-38-seed0.int8.onnx", "pcvr")
    assert value["rows_differ"] == 1 and 0 < value["largest_difference"] < 1e-7


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("scorer", "python", "not the scores of record"),
        ("batch", 256, "not the scores of record"),
        ("graph_sha256", "f" * 64, "not the scores of record"),
        ("rows", "s" * 64, "2 rows tables"),
        ("versions", {"go": "go1.27.3"}, "2 Go versions"),
    ],
)
def test_scores_check_refuses_tables_not_of_record(
    tmp_path: Path, key: str, value: Any, message: str
) -> None:
    def change(file: str, meta: dict[str, Any], columns: Columns) -> None:
        if file == "final-esmm-38-seed0.onnx":
            meta[key] = value

    with pytest.raises((tables.TableRefused, ValueError), match=message):
        scores_check(tmp_path, scores_of_record(tmp_path, change))


# The tuning records.


def go_records(runs_dir: Path) -> dict[str, Any]:
    """A record of the Go command for every tuning run, and a replay check listing each as
    identical with that record's replay table."""
    runs_dir.mkdir(parents=True)
    runs = []
    for i, (model, r, pacer, index) in enumerate(pacing.expected_trials()):
        record = {
            "model": model,
            "seed": None if model == "lr" else 0,
            "r": r,
            "pacer": pacer,
            "index": index,
            "slices": 24,
            "campaign_days": 1500,
            "binding": 700,
            "wins": 30_000 + i,
            "utility": 1.5 * i - 100.0,
            "value": 10.0 * i,
            "spend": 4.25 * i,
            "rows_sha256": "a" * 64,
            "scores_sha256": ["b" * 64],
            "plan_sha256": "c" * 64,
            "config_sha256": "d" * 64,
            "replay_sha256": f"{i:064x}",
            "versions": {"go": "go1.27.4"},
            "commit": "e" * 40,
        }
        (runs_dir / f"run-{i:03d}.json").write_text(json.dumps(record), encoding="utf-8")
        run = {k: record[k] for k in compare.RUN_KEY}
        runs.append({**run, "identical": True, "go": record["replay_sha256"]})
    return {"runs": runs}


def trials(tmp_path: Path, check: dict[str, Any]) -> list[dict[str, Any]]:
    path = tmp_path / "check.json"
    path.write_text(json.dumps(check), encoding="utf-8")
    return compare.pacing_trials(tmp_path / "repo", tmp_path / "runs", path)


def test_pacing_trials_writes_the_lines_select_pacers_reads(tmp_path: Path) -> None:
    check = go_records(tmp_path / "runs")
    other = json.loads((tmp_path / "runs" / "run-005.json").read_text(encoding="utf-8"))
    for name, changed in (("seed1", {"seed": 1}), ("slices96", {"slices": 96})):
        line = {**other, **changed, "replay_sha256": "f" * 64}
        (tmp_path / "runs" / f"{name}.json").write_text(json.dumps(line), encoding="utf-8")
    lines = trials(tmp_path, check)
    written = (tmp_path / "repo" / pacing.PACING_TRIALS).read_text(encoding="utf-8").splitlines()
    assert [json.loads(s) for s in written] == lines
    assert [list(line) for line in lines] == [list(pacing.TRIAL_KEYS)] * 294
    expected = pacing.expected_trials()
    assert [(x["model"], x["r"], x["pacer"], x["index"]) for x in lines] == expected
    utility, inputs = pacing.checked_trials(tmp_path / "repo", "d" * 64)
    assert len(utility) == 294 and inputs["plan_sha256"] == "c" * 64
    with pytest.raises(FileExistsError):
        trials(tmp_path, check)


@pytest.mark.parametrize(
    "defect", ["not identical", "another table", "unchecked", "missing", "twice", "key"]
)
def test_pacing_trials_refuses(tmp_path: Path, defect: str) -> None:
    check = go_records(tmp_path / "runs")
    path = tmp_path / "runs" / "run-100.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if defect == "not identical":
        check["runs"][100]["identical"] = False
    elif defect == "another table":
        check["runs"][100]["go"] = "0" * 64
    elif defect == "unchecked":
        del check["runs"][100]
    elif defect == "missing":
        path.unlink()
    elif defect == "twice":
        (tmp_path / "runs" / "run-again.json").write_text(json.dumps(record), encoding="utf-8")
    else:
        path.write_text(json.dumps({**record, "extra": 1}), encoding="utf-8")
    with pytest.raises(ValueError):
        trials(tmp_path, check)
    assert not (tmp_path / "repo" / pacing.PACING_TRIALS).exists()


# The synthetic run's rows.


def test_the_synthetic_rows_reach_the_edges_of_the_scope(tmp_path: Path) -> None:
    rows, every = validation_rows(tmp_path / "rows")
    assert rows.meta["days"] == [19, 20, 21] and not rows.meta["timestamp_non_decreasing"]
    plan = plan_of_days_0_to_18(every)
    scope = pacing.scope_counts(pacing.rows_from(rows), set(plan.campaign.tolist()))
    for day in scope["days"]:
        assert day["fewer_rows"] == 1 and day["default_plan"] == 2
        assert day["no_spend"] == (1 if day["day"] == 20 else 0)
    groups = pacing.group_campaign_days(pacing.rows_from(rows))
    assert {len(groups[(d, 1)]) for d in (19, 20, 21)} == {199}
    assert {len(groups[(d, 2)]) for d in (19, 20, 21)} == {200}
    t = rows.columns["timestamp"]
    c = rows.columns["campaign"]
    assert np.unique(np.stack([t, c], 1), axis=0).shape[0] < t.size
