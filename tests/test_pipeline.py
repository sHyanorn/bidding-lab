"""The stage runner and the stage lines of the pipeline (PREREGISTRATION S8; D074, D085)."""

import json
import os
import subprocess
import sys
from pathlib import Path

from bidding_lab import guard, pipeline, tables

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
