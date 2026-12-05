"""The stage runner and the stage lines of the pipeline (PREREGISTRATION S8; D074, D085)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import bidding_lab
from bidding_lab import guard, pipeline, tables
from bidding_lab import hypotheses as hy

MIB = 1 << 20


def allocating(mib: int, *, then: str = "") -> tuple[str, ...]:
    """A child that holds `mib` MiB of written pages, then runs `then`."""
    return (sys.executable, "-c", f"b = b'\\x01' * ({mib} << 20)\n{then}")


def test_a_process_within_the_limit_completes_with_its_own_peak(tmp_path: Path) -> None:
    result = pipeline.run_stage(tmp_path, "s", [pipeline.Process(allocating(200))], 1024 * MIB)
    line = result.line
    assert (line["status"], line["exit_code"], result.over) == (pipeline.COMPLETE, 0, [])
    (run,) = line["processes"]
    assert (run["attempt"], run["exit_code"]) == (1, 0)
    assert 200 * MIB < run["vm_hwm_bytes"] == line["vm_hwm_bytes"] < 400 * MIB


def test_the_peak_excludes_the_resident_peak_of_the_pipelines_process() -> None:
    held = b"\x01" * (600 * MIB)
    tiny = (sys.executable, "-c", "pass")
    assert pipeline.run_process(tiny, 1, 1024 * MIB).vm_hwm_bytes < 100 * MIB
    # Broken variant: the child started from this process carries its peak.
    child = subprocess.Popen(tiny)
    _, status, usage = os.wait4(child.pid, 0)
    child.returncode = os.waitstatus_to_exitcode(status)
    assert usage.ru_maxrss * 1024 > len(held)


def test_a_process_over_the_limit_is_rerun_once_and_its_model_left_not_computed(
    tmp_path: Path,
) -> None:
    table = tmp_path / "scores-x"
    writes = f"import pathlib; pathlib.Path({str(table)!r}).mkdir()\n"
    over = pipeline.Process(
        (sys.executable, "-c", writes + "b = b'\\x01' * (400 << 20)\nimport time; time.sleep(5)"),
        outputs=(table,),
        model="esmm",
        scorer="python",
    )
    after = pipeline.Process((sys.executable, "-c", "pass"))
    result = pipeline.run_stage(tmp_path, "score-python", [over, after], 200 * MIB)
    line = result.line
    assert (line["status"], line["exit_code"], result.over) == (pipeline.OVER_LIMIT, 3, [over])
    runs = [(r["attempt"], r["exit_code"]) for r in line["processes"]]
    assert runs == [(1, 3), (2, 3), (1, 0)]
    assert all(r["vm_hwm_bytes"] > 200 * MIB for r in line["processes"][:2])
    # Each attempt was killed at the guard's reading, long before its sleep ended.
    assert all(r["wall_seconds"] < 4 for r in line["processes"][:2])
    assert not table.exists() and line["outputs"] == {}


def test_a_process_without_a_model_stops_its_stage_when_over_the_limit_again(
    tmp_path: Path,
) -> None:
    over = pipeline.Process(allocating(400, then="import time; time.sleep(5)"))
    never = pipeline.Process((sys.executable, "-c", "raise SystemExit(9)"))
    result = pipeline.run_stage(tmp_path, "stats-h1", [over, never], 200 * MIB)
    assert result.status == pipeline.OVER_LIMIT and result.line["exit_code"] == 3
    assert [r["attempt"] for r in result.line["processes"]] == [1, 2]


def test_a_failed_process_stops_its_stage_without_a_rerun(tmp_path: Path) -> None:
    failing = pipeline.Process((sys.executable, "-c", "raise SystemExit(5)"))
    never = pipeline.Process((sys.executable, "-c", "pass"))
    result = pipeline.run_stage(tmp_path, "ingest", [failing, never], 1024 * MIB)
    assert (result.status, result.line["exit_code"], result.over) == (pipeline.FAILED, 5, [])
    assert [(r["attempt"], r["exit_code"]) for r in result.line["processes"]] == [(1, 5)]


def test_a_program_that_cannot_start_is_a_failed_process(tmp_path: Path) -> None:
    missing = pipeline.Process((str(tmp_path / "no-such-program"),))
    result = pipeline.run_stage(tmp_path, "replay", [missing], 1024 * MIB)
    assert result.status == pipeline.FAILED and result.line["exit_code"] != 0


def test_a_peak_between_two_readings_counts_as_over_the_limit() -> None:
    # The guard reads only at the start; the peak shows in the kernel's rusage.
    found = guard.guard(list(allocating(300, then="del b")), 200 * MIB, interval=30.0)
    assert found["exit_code"] == guard.EXIT_OVER_MEMORY
    assert found["vm_hwm_bytes"] > 300 * MIB
    # The child ended long before the guard's next reading, so the guard never saw the peak.
    assert found["wall_seconds"] < 30.0


def test_the_stage_line_holds_the_keys_of_d074_and_no_directory(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    table = out / "rows-x"
    file = out / "stats-h2.json"
    code = (
        "import pathlib, sys, numpy as np\n"
        "from bidding_lab import tables\n"
        "tables.write_table(pathlib.Path(sys.argv[1]), 'k', [('a', np.arange(3))], {})\n"
        "pathlib.Path(sys.argv[2]).write_text('{}')\n"
    )
    process = pipeline.Process(
        (sys.executable, "-c", code, str(table), str(file)), outputs=(table, file)
    )
    result = pipeline.run_stage(out, "ingest", [process], 1024 * MIB, {"<out>": out})
    (line,) = pipeline.read_stage_lines(out)
    assert line == result.line
    assert list(line) == [
        "stage",
        "status",
        "processes",
        "utc_start",
        "utc_end",
        "wall_seconds",
        "vm_hwm_bytes",
        "limit_bytes",
        "exit_code",
        "outputs",
    ]
    assert list(line["processes"][0]) == [
        "argv",
        "attempt",
        "exit_code",
        "vm_hwm_bytes",
        "wall_seconds",
    ]
    assert line["processes"][0]["argv"][0] == "python"
    assert line["processes"][0]["argv"][-2:] == ["<out>/rows-x", "<out>/stats-h2.json"]
    assert str(tmp_path) not in json.dumps(line)
    assert line["outputs"] == {
        "rows-x": tables.read_header(table)[1],
        "stats-h2.json": "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
    }
    assert line["limit_bytes"] == 1024 * MIB


def test_children_run_on_one_thread(tmp_path: Path) -> None:
    out = tmp_path / "env.json"
    code = f"import json, os; open({str(out)!r}, 'w').write(json.dumps(dict(os.environ)))"
    pipeline.run_stage(tmp_path, "s", [pipeline.Process((sys.executable, "-c", code))])
    env = json.loads(out.read_text(encoding="utf-8"))
    assert {k: env[k] for k in pipeline.THREAD_VARIABLES} == dict.fromkeys(
        pipeline.THREAD_VARIABLES, "1"
    )


def test_the_registered_limit_is_3_gib() -> None:
    assert pipeline.LIMIT_BYTES == 3 * 1024**3 and pipeline.EXIT_OVER_MEMORY == 3
    assert guard.INTERVAL == 0.2


def test_the_guard_imports_the_standard_library_only() -> None:
    code = (
        "import sys; import bidding_lab.guard; "
        "print(sorted(m for m in sys.modules if m.split('.')[0] in "
        "('numpy', 'torch', 'pyarrow', 'onnxruntime', 'scipy')))"
    )
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "[]"


# The stages of D074 and what S8 leaves not computed.

GRAPHS = hy.Graphs(lr=2, ctr=5, cvr=7, esmm=3)
SELECTED = {
    m: {str(r): {"pid": {"index": 23}, "dual": {"index": 9}} for r in (0.25, 0.5)}
    for m in hy.MODELS
}


def stages(tmp_path: Path, role: pipeline.Role = pipeline.VALIDATION) -> pipeline.Pipeline:
    setup = pipeline.Setup(
        role,
        tmp_path / "repo",
        tmp_path / "data",
        tmp_path / "data" / "source.parquet",
        tmp_path / "out",
        tmp_path / "replay",
        tmp_path / "lib.so",
        "c0" * 20,
        replicates=7,
        limit=200 * MIB,
    )
    (tmp_path / "out").mkdir(parents=True)
    return pipeline.Pipeline(setup, GRAPHS, SELECTED)


def over(model: str | None, scorer: str | None) -> pipeline.Process:
    return pipeline.Process(
        allocating(400, then="import time; time.sleep(5)"), model=model, scorer=scorer
    )


def argv_value(argv: tuple[str, ...], flag: str) -> list[str]:
    return [argv[i + 1] for i, a in enumerate(argv) if a == flag]


def test_the_graphs_are_the_32_of_the_selection() -> None:
    files = pipeline.graph_list(GRAPHS)
    assert len(files) == 32 and len({f for f, _, _ in files}) == 32
    assert files[:2] == [("trial-lr-2.onnx", "lr", False), ("trial-lr-2.int8.onnx", "lr", True)]
    assert ("final-cvr-deepfm-7-seed4.int8.onnx", "prod", True) in files
    assert {pipeline.model_of(f) for f, _, _ in files} == set(hy.MODELS)
    assert all(pipeline.model_of(f) == m for f, m, _ in files)


def test_a_scoring_process_over_the_limit_leaves_its_model_not_computed(tmp_path: Path) -> None:
    p = stages(tmp_path)
    ok = pipeline.Process((sys.executable, "-c", "pass"), model="lr", scorer="python")
    assert p.stage("score-python", [over("esmm", "python"), ok]) is None
    assert p.not_computed == {"python": {"esmm"}, "go": set(), "int8": set()}
    compared, skipped = p.compared()
    assert len(compared) == 11 and len(skipped) == 5
    assert all(f.startswith("final-esmm-3-seed") for f in skipped)
    (stats,) = p.statistics("stats-h1")
    assert argv_value(stats.argv, "--python-not-computed") == ["esmm"]
    assert "--go-not-computed" not in stats.argv
    (line,) = pipeline.read_stage_lines(tmp_path / "out")
    assert line["status"] == pipeline.OVER_LIMIT and line["exit_code"] == 3


def test_go_scores_over_the_limit_leave_the_models_replays_unrun(tmp_path: Path) -> None:
    p = stages(tmp_path)
    assert p.stage("score-go", [over("prod", "go")]) is None
    runs = p.replay()
    assert len(runs) == 132 - 60
    assert {argv_value(r.argv, "--model")[0] for r in runs} == {"lr", "esmm"}
    assert p.compared()[1] == [
        f for f, m, i in pipeline.graph_list(GRAPHS) if m == "prod" and not i
    ]


def test_int8_over_the_limit_reaches_the_int8_change_only(tmp_path: Path) -> None:
    p = stages(tmp_path)
    assert p.stage("score-python", [over("lr", "int8")]) is None
    assert p.compared()[1] == [] and len(p.replay()) == 132
    (stats,) = p.statistics("stats-h1")
    assert argv_value(stats.argv, "--int8-not-computed") == ["lr"]


def test_a_statistics_process_over_the_limit_twice_stops_the_pipeline(tmp_path: Path) -> None:
    p = stages(tmp_path)
    assert p.stage("stats-h2", [over(None, None)]) == pipeline.EXIT_OVER_MEMORY


def test_a_failed_process_stops_the_pipeline_with_exit_code_1(tmp_path: Path) -> None:
    p = stages(tmp_path)
    failing = pipeline.Process((sys.executable, "-c", "raise SystemExit(7)"), model="lr")
    assert p.stage("score-python", [failing]) == pipeline.EXIT_FAILED


def test_replays_use_the_selected_configurations_and_the_roles_plan(tmp_path: Path) -> None:
    for role, plan in (
        (pipeline.VALIDATION, "plan-days-00-18"),
        (pipeline.TEST, "plan-days-00-21"),
    ):
        runs = stages(tmp_path / role.name, role).replay()
        assert len(runs) == 132
        for run in runs:
            model = argv_value(run.argv, "--model")[0]
            pacer = argv_value(run.argv, "--pacer")[0]
            index = {"none": "0", "pid": "23", "dual": "9"}[pacer]
            assert argv_value(run.argv, "--index") == [index]
            assert len(argv_value(run.argv, "--scores")) == (2 if model == "prod" else 1)
            assert (argv_value(run.argv, "--seed") == []) == (model == "lr")
            assert Path(argv_value(run.argv, "--plan")[0]).name.startswith(plan)
        lr = [r for r in runs if argv_value(r.argv, "--model") == ["lr"]]
        assert [Path(s).name for s in argv_value(lr[0].argv, "--scores")] == ["trial-lr-2"]
        prod = [r for r in runs if argv_value(r.argv, "--model") == ["prod"]][0]
        assert [Path(s).name for s in argv_value(prod.argv, "--scores")] == [
            "final-ctr-deepfm-5-seed0",
            "final-cvr-deepfm-7-seed0",
        ]


def test_the_stage_names_are_those_of_d074() -> None:
    assert pipeline.STAGES == (
        "ingest",
        "score-python",
        "score-go",
        "compare-scores",
        "replay",
        "stats-h1",
        "stats-h2",
        "stats-h3",
        "stats-pacing",
    )
    assert pipeline.STAGES[5:] == pipeline.STATISTICS


def test_the_code_check_wants_the_commits_binary_and_this_checkout(tmp_path: Path) -> None:
    """D092: `replay versions` must name the run's commit and an unchanged tree, and this
    process and its children must import `bidding_lab` from the repository's `src`."""
    repo = Path(bidding_lab.__file__).resolve().parents[2]
    commit = "c" * 40
    built = {"vcs_revision": commit, "vcs_modified": "false"}
    pipeline.check_code(repo, commit, built)
    for go in ({**built, "vcs_revision": "d" * 40}, {**built, "vcs_modified": "true"}, {}):
        with pytest.raises(pipeline.InputRefused, match="built at"):
            pipeline.check_code(repo, commit, go)
    with pytest.raises(pipeline.InputRefused, match="the code that runs"):
        pipeline.check_code(tmp_path, commit, built)


def test_the_inputs_name_every_record_the_pipeline_reads(tmp_path: Path) -> None:
    for path in pipeline.INPUT_RECORDS:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(path.as_posix(), encoding="utf-8")
    found = pipeline.input_hashes(tmp_path, pipeline.VALIDATION)
    assert sorted(found) == sorted(p.as_posix() for p in pipeline.INPUT_RECORDS)
    assert "records/dry-run.json" not in pipeline.input_hashes(tmp_path, pipeline.TEST)
    (tmp_path / pipeline.DRY_RUN).write_text("{}", encoding="utf-8")
    assert "records/dry-run.json" in pipeline.input_hashes(tmp_path, pipeline.TEST)
    assert "records/dry-run.json" not in pipeline.input_hashes(tmp_path, pipeline.VALIDATION)
