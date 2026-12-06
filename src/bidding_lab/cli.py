"""Commands: download, counts, PREREGISTRATION 10 values (before the registration), the
whole-file checks of R2, the anchor on days 0 to 21 (R3), the anchor read (R4), and in R5 the
encoded features, the determinism run, the search, the pairs, the selection, the final fits,
the pacing steps (configuration file, rows and plan tables, reference replay, pacer selection),
the ONNX and int8 exports, the scores of record and S7's agreement of torch and ONNX Runtime, the
comparisons of Go's scores and replays with Python's and the tuning records they gate, the dry
run of the main read with the steps its pipeline starts as child processes, the rehearsal, the
manifest of the frozen set, the main read (R6), and the report that renders README.md and
docs/RESULTS.md from the committed results (M6)."""

import argparse
import dataclasses
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa

from bidding_lab import (
    anchor,
    compare,
    determinism,
    features,
    ingest,
    pacing,
    pipeline,
    selection,
    serving,
    steps,
    synthetic,
    train,
)
from bidding_lab.checks import refuse_existing, run_checks, summary
from bidding_lab.conversions import write_conversion_counts
from bidding_lab.counts import read_counts, write_counts
from bidding_lab.data import (
    BYTES,
    DEFAULT_DATA_DIR,
    FILE_NAME,
    SHA256,
    ChecksumMismatch,
    download,
    sha256_file,
)
from bidding_lab.design import report
from bidding_lab.manifest import FEATURES_DIR, GRAPHS_DIR, MANIFEST, MODELS_DIR, write_manifest
from bidding_lab.reads import INTERRUPTED, MAIN_RESULTS, OVER_LIMIT, RESULTS, anchor_read, main_read
from bidding_lab.report import report_command
from bidding_lab.versions import check_versions

DEFAULT_COUNTS = Path("records/counts.json")
DEFAULT_CONVERSION_COUNTS = Path("records/conversion-counts.json")
DEFAULT_CHECKS = Path("records/checks.json")
DEFAULT_ANCHOR_DEV = Path("records/anchor-dev.json")
DEFAULT_VOCABULARY = Path("records/vocabulary.json")
THREADS = 2


def checked_archive(archive: Path) -> tuple[dict[str, str], str]:
    """Versions and SHA-256, after both match the registration; checked before any read."""
    versions = check_versions()
    size, sha256 = archive.stat().st_size, sha256_file(archive)
    if (size, sha256) != (BYTES, SHA256):
        raise ChecksumMismatch(
            f"S1: {archive} has {size} bytes and SHA-256 {sha256}; expected {BYTES} and {SHA256}"
        )
    return versions, sha256


def counts(archive: Path, out: Path) -> None:
    versions, sha256 = checked_archive(archive)
    write_counts(archive, out, sha256, versions)


def conversions(archive: Path, out: Path) -> None:
    versions, sha256 = checked_archive(archive)
    record = write_conversion_counts(archive, out, sha256, versions)
    print(json.dumps(record, indent=2))


def check_commit(commit: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"commit {commit!r}: expected 40 lowercase hex digits")


def checks(data_dir: Path, counts_path: Path, out: Path, commit: str) -> int:
    """Step R2. Exit 2 when S5c ends the study, 0 otherwise."""
    check_commit(commit)
    refuse_existing(data_dir)
    versions, sha256 = checked_archive(data_dir / FILE_NAME)
    pa.set_cpu_count(THREADS)
    pa.set_io_thread_count(THREADS)
    r0 = read_counts(counts_path)
    record = run_checks(data_dir / FILE_NAME, data_dir, r0, sha256, versions, commit)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("\n".join(summary(record)))
    return 2 if record["study_ends"] else 0


def anchor_dev(
    data_dir: Path, checks_path: Path, out: Path, commit: str, bits: int | None, threads: int
) -> int:
    """Step R3 on days 0 to 21: lambda, then with `bits` the anchor on test day 21. Exit 3 when
    the run went over its memory limit, 0 otherwise."""
    check_commit(commit)
    pa.set_cpu_count(threads)
    record = json.loads(checks_path.read_text(encoding="utf-8"))
    code = anchor.dev(data_dir, record, out, commit, bits, threads)
    print(f"wrote {out}")
    return code


def models_command(args: argparse.Namespace) -> int:
    """search, pairs and finals: versions checked before any array is read. S8's smaller
    prediction batch serves one trial only (D050); the final fits take their trial's."""
    check_versions()
    arrays = args.arrays or args.data / FEATURES_DIR
    models = args.models or args.data / MODELS_DIR
    if args.command == "pairs":
        train.pairs(args.repo, arrays, models, train.REGISTERED)
        print(f"wrote {args.repo / train.PAIRS}")
        return 0
    if args.command == "search":
        spec = train.REGISTERED
        if args.predict_batch is not None:
            spec = dataclasses.replace(spec, predict_batch=args.predict_batch)
        return train.search(
            args.repo, arrays, models, args.commit, args.model, spec, only=args.index
        )
    return selection.finals(args.repo, arrays, models, args.copy_to, args.commit, train.REGISTERED)


def pacing_command(args: argparse.Namespace) -> int:
    """The steps of M4.1 (METHODS 7, 9 and 10; D051 to D054)."""
    if args.command == "pacing-config":
        pacing.write_config(args.repo, args.repo / pacing.CONFIG)
        print(f"wrote {args.repo / pacing.CONFIG}")
        return 0
    if args.command == "select-pacers":
        record = pacing.select_pacers(args.repo)
        print(json.dumps(record["selected"]))
        return 0
    if args.command == "replay-ref":
        metas = pacing.replay_reference(
            args.rows,
            args.scores,
            args.model,
            args.seed,
            args.plan,
            args.config,
            args.pacer,
            args.index,
            args.r,
            args.out_dir,
        )
        for meta in metas:
            print(json.dumps({"index": meta["index"], **meta["totals"]}))
        return 0
    m4 = args.data / pacing.M4_DIR
    rows = args.rows or m4 / pacing.ROWS_TABLE
    if args.command == "rows":
        arrays = args.arrays or args.data / FEATURES_DIR
        meta = pacing.validation_rows(args.data, args.checks, args.vocabulary, arrays, rows)
        print(json.dumps(meta["day_rows"]))
        return 0
    check_commit(args.commit)
    record = pacing.plans(args.data, args.checks, rows, args.out_dir or m4, args.out, args.commit)
    print(json.dumps(record["validation_scope"]))
    return 0


def serving_command(args: argparse.Namespace) -> int:
    """export, score and agree: versions checked before any model, graph or rows file is read
    (PREREGISTRATION 13)."""
    versions = check_versions()
    if args.command == "agree":
        models = args.models or args.data / MODELS_DIR
        code = serving.agree(args.repo, models, args.scores, versions, args.commit)
        print(f"S7 {'passed' if code == 0 else 'failed'}; wrote {args.repo / serving.EXPORTS}")
        return code
    graphs = args.graphs or args.data / GRAPHS_DIR
    if args.command == "score":
        scored = serving.score(args.repo, graphs, args.rows, args.scores, versions, args.graph)
        print(f"scored {len(scored)} graphs into {args.scores}")
        return 0
    models = args.models or args.data / MODELS_DIR
    serving.export(args.repo, models, graphs, versions, args.commit)
    print(f"wrote {graphs} and {args.repo / serving.EXPORTS}")
    return 0


def compare_command(args: argparse.Namespace) -> int:
    """scores-check, replay-check and pacing-trials (D053 to D055): versions checked before any
    table or record is read."""
    versions = check_versions()
    if args.command == "scores-check":
        check_commit(args.commit)
        result = compare.scores_check(args.repo, args.python, args.go, versions, args.commit)
        print(f"Go's scores equal Python's: {result['equal']}; wrote {args.repo / serving.EXPORTS}")
        return 0
    if args.command == "replay-check":
        check_commit(args.commit)
        record = compare.replay_check(args.replays, args.out, versions, args.commit)
        print(f"{record['identical']} of {record['compared']} runs identical; wrote {args.out}")
        return 0 if record["all_identical"] else compare.EXIT_DIFFERS
    check = args.check or args.repo / compare.REPLAY_CHECK
    lines = compare.pacing_trials(args.repo, args.runs, check)
    print(f"wrote {len(lines)} lines to {args.repo / pacing.PACING_TRIALS}")
    return 0


def pipeline_command(args: argparse.Namespace) -> int:
    """`dry-run` (PREREGISTRATION 4, R5) and the steps the pipeline runs as child processes
    (D074): `stage-ingest`, `stage-compare` and `stage-stats`."""
    if args.command == "dry-run":
        out_dir = args.out_dir or args.data / pipeline.DRY_RUN_DIR
        code = pipeline.dry_run(
            args.repo, args.data, args.replay, args.library, out_dir, args.replicates
        )
        print(f"dry run ended with exit code {code}; stage lines in {out_dir}")
        return code
    if args.command == "rehearse":
        out_dir = args.out_dir or args.data / pipeline.REHEARSAL_DIR
        code = pipeline.rehearse(
            args.repo, args.data, args.replay, args.library, out_dir, args.rows, args.replicates
        )
        print(f"rehearsal ended with exit code {code}; wrote {args.repo / pipeline.REHEARSAL}")
        return code
    if args.command == "check-dry-run":
        found = steps.check_dry_run(
            args.repo,
            args.dry_run_dir or args.data / pipeline.DRY_RUN_DIR,
            args.m4_dir or args.data / pacing.M4_DIR,
        )
        print(json.dumps(found, indent=2))
        return 0 if found["equal"] else 1
    if args.command == "stage-ingest":
        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        role = steps.ROLES[args.role]
        written = ingest.run(
            args.repo,
            role,
            args.dev,
            args.source,
            args.source_sha256,
            args.vocabularies,
            args.counts,
            args.out_dir,
            args.m4_rows,
        )
        print(json.dumps({"rows": written[0], "labels": written[1]}))
        return 0
    if args.command == "stage-compare":
        steps.compare_scores(args.repo, args.rows, args.python, args.go, args.graph, args.out)
        return 0
    not_computed = {
        pipeline.PYTHON: args.python_not_computed,
        pipeline.GO: args.go_not_computed,
        pipeline.INT8: args.int8_not_computed,
    }
    steps.statistics(
        args.stage, args.repo, steps.ROLES[args.role], args.out_dir, args.replicates, not_computed
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bidding-lab")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("download", help="download the data file; check size and SHA-256")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    p = commands.add_parser("counts", help="write the per-day counts of step R0")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--out", type=Path, default=DEFAULT_COUNTS)
    p = commands.add_parser("conversions", help="write how lc rows map to conversion ids")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--out", type=Path, default=DEFAULT_CONVERSION_COUNTS)
    p = commands.add_parser("checks", help="whole-file checks S5; write the two Parquet files")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--counts", type=Path, default=DEFAULT_COUNTS)
    p.add_argument("--out", type=Path, default=DEFAULT_CHECKS)
    p.add_argument("--commit", required=True, help="commit of the code that runs")
    p = commands.add_parser("design", help="print PREREGISTRATION 10 values and S1 to S4")
    p.add_argument("--counts", type=Path, default=DEFAULT_COUNTS)
    p = commands.add_parser("anchor", help="the anchor on days 0 to 21 only (R3)")
    p.add_argument(
        "--dev",
        action="store_true",
        required=True,
        help="test day 21 trained on days 0 to 20; the anchor read is read-anchor",
    )
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--checks", type=Path, default=DEFAULT_CHECKS)
    p.add_argument("--out", type=Path, default=DEFAULT_ANCHOR_DEV)
    p.add_argument("--commit", required=True, help="commit of the code that runs")
    step = p.add_mutually_exclusive_group(required=True)
    step.add_argument("--bits", type=int, choices=sorted(anchor.MEMORY_LIMITS))
    step.add_argument("--lambda-only", action="store_true")
    p.add_argument("--threads", type=int, default=anchor.DEFAULT_THREADS)
    p = commands.add_parser(
        "read-anchor", help="the anchor read R4: checks, the entry committed, then the test file"
    )
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--repo", type=Path, default=Path("."))
    rerun = p.add_mutually_exclusive_group()
    rerun.add_argument(
        "--interrupted",
        dest="rerun",
        action="store_const",
        const=INTERRUPTED,
        help="rerun of a read that did not finish",
    )
    rerun.add_argument(
        "--over-limit",
        dest="rerun",
        action="store_const",
        const=OVER_LIMIT,
        help="rerun of a read whose 2^18 run went over its memory limit (S8)",
    )
    p.add_argument("--threads", type=int, default=anchor.DEFAULT_THREADS)
    p = commands.add_parser(
        "features", help="vocabularies on days 0 to 18; encoded arrays of days 0 to 21"
    )
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--checks", type=Path, default=DEFAULT_CHECKS)
    p.add_argument("--counts", type=Path, default=DEFAULT_COUNTS)
    p.add_argument("--out", type=Path, default=DEFAULT_VOCABULARY)
    p.add_argument("--arrays", type=Path, help=f"default: <data>/{FEATURES_DIR}")
    p.add_argument("--commit", required=True, help="commit of the code that runs")
    p.add_argument("--threads", type=int, default=anchor.DEFAULT_THREADS)
    p = commands.add_parser(
        "determinism", help="two 4-thread fits and a 2-thread fit on synthetic rows (METHODS 1)"
    )
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("records/determinism.json"))
    p.add_argument("--rows", type=int, nargs=2, metavar=("TRAINING", "VALIDATION"))
    p.add_argument("--work", type=Path, help="directory for the synthetic arrays")
    p.add_argument("--commit", required=True, help="commit of the code that runs")
    for name, text in (
        ("search", "the trials of METHODS 6, resuming after the last recorded one"),
        ("pairs", "CTCVR log loss of every CTR and CVR trial pair (D046)"),
        ("finals", "the selected configurations at seeds 0 to 4; the copy of D049"),
    ):
        p = commands.add_parser(name, help=text)
        p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
        p.add_argument("--repo", type=Path, default=Path("."))
        p.add_argument("--arrays", type=Path, help=f"default: <data>/{FEATURES_DIR}")
        p.add_argument("--models", type=Path, help=f"default: <data>/{MODELS_DIR}")
        if name == "pairs":
            continue
        p.add_argument("--commit", required=True, help="commit of the code that runs")
        if name == "search":
            p.add_argument("--model", choices=train.MODELS, nargs="+", default=train.SEARCH_ORDER)
            p.add_argument("--index", type=int, help="only this trial of the one --model")
            p.add_argument(
                "--predict-batch",
                type=int,
                help="with one --model and --index: a smaller batch for that trial after it went "
                "over its memory limit (S8; D050)",
            )
        if name == "finals":
            p.add_argument("--copy-to", type=Path, required=True, help="outside WSL (D049)")
    p = commands.add_parser("select", help="selection from the committed trial records")
    p.add_argument("--repo", type=Path, default=Path("."))
    p = commands.add_parser("pacing-config", help="write config/pacing.json (D052)")
    p.add_argument("--repo", type=Path, default=Path("."))
    p = commands.add_parser("rows", help="the rows table of validation days 19 to 21 (D057)")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--checks", type=Path, default=DEFAULT_CHECKS)
    p.add_argument("--vocabulary", type=Path, default=DEFAULT_VOCABULARY)
    p.add_argument("--arrays", type=Path, help=f"default: <data>/{FEATURES_DIR}")
    p.add_argument("--rows", type=Path, help=f"default: <data>/{pacing.M4_DIR}/{pacing.ROWS_TABLE}")
    p = commands.add_parser("plan", help="the plan tables of D052 and the validation scope")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--checks", type=Path, default=DEFAULT_CHECKS)
    p.add_argument("--rows", type=Path, help=f"default: <data>/{pacing.M4_DIR}/{pacing.ROWS_TABLE}")
    p.add_argument("--out-dir", type=Path, help=f"default: <data>/{pacing.M4_DIR}")
    p.add_argument("--out", type=Path, default=pacing.PLAN_RECORD)
    p.add_argument("--commit", required=True, help="commit of the code that runs")
    p = commands.add_parser("replay-ref", help="the Python reference replay (D051)")
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument(
        "--scores", type=Path, nargs="+", required=True, help="PROD: CTR-DeepFM's, then CVR's"
    )
    p.add_argument("--model", choices=pacing.MODELS, required=True)
    p.add_argument("--seed", type=int, help="omitted for LR")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--config", type=Path, default=pacing.CONFIG)
    p.add_argument("--pacer", choices=pacing.PACERS, required=True)
    p.add_argument("--index", type=int, nargs="+", default=[0])
    p.add_argument("--r", type=float, choices=pacing.R_VALUES, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p = commands.add_parser("select-pacers", help="pid and dual from the committed tuning records")
    p.add_argument("--repo", type=Path, default=Path("."))
    for name, text in (
        ("export", "ONNX and int8 graphs of the frozen models (D055)"),
        ("score", "scores of record of a rows table, one scores table per graph (D055)"),
        ("agree", "S7: torch's stored validation predictions against the scores of record"),
    ):
        p = commands.add_parser(name, help=text)
        p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
        p.add_argument("--repo", type=Path, default=Path("."))
        if name != "agree":
            p.add_argument("--graphs", type=Path, help=f"default: <data>/{GRAPHS_DIR}")
        if name != "score":
            p.add_argument("--models", type=Path, help=f"default: <data>/{MODELS_DIR}")
            p.add_argument("--commit", required=True, help="commit of the code that runs")
        if name == "score":
            p.add_argument("--rows", type=Path, required=True, help="a rows table (D057)")
            p.add_argument("--graph", nargs="+", default=(), help="only these graph files")
        if name != "export":
            p.add_argument("--scores", type=Path, required=True, help="directory of scores tables")
    p = commands.add_parser("scores-check", help="Go's scores of record against Python's (D055)")
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--python", type=Path, required=True, help="directory of Python's scores tables")
    p.add_argument("--go", type=Path, required=True, help="directory of Go's scores tables")
    p.add_argument("--commit", required=True, help="commit of the code that runs")
    p = commands.add_parser("replay-check", help="Go's replays against the Python reference (D053)")
    p.add_argument("--replays", type=Path, required=True, help="directory of both replays' tables")
    p.add_argument("--out", type=Path, default=compare.REPLAY_CHECK)
    p.add_argument("--commit", required=True, help="commit of the code that runs")
    p = commands.add_parser("pacing-trials", help="the tuning records from Go's runs (D054)")
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--runs", type=Path, required=True, help="directory of the Go command's records")
    p.add_argument("--check", type=Path, help=f"default: <repo>/{compare.REPLAY_CHECK}")
    p = commands.add_parser(
        "dry-run", help="every output on validation days 19 to 21; records/dry-run.json (R5)"
    )
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--replay", type=Path, required=True, help="the Go command, built at HEAD")
    p.add_argument("--library", type=Path, required=True, help="libonnxruntime.so.1.31.1 (D070)")
    p.add_argument("--out-dir", type=Path, help=f"default: <data>/{pipeline.DRY_RUN_DIR}")
    p.add_argument("--replicates", type=int, default=pipeline.REPLICATES)
    p = commands.add_parser(
        "rehearse", help="the pipeline with the test role on synthetic rows; records/rehearsal.json"
    )
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--replay", type=Path, required=True, help="the Go command, built at HEAD")
    p.add_argument("--library", type=Path, required=True, help="libonnxruntime.so.1.31.1 (D070)")
    p.add_argument("--out-dir", type=Path, help=f"default: <data>/{pipeline.REHEARSAL_DIR}")
    p.add_argument("--rows", type=int, default=synthetic.REHEARSAL_ROWS)
    p.add_argument("--replicates", type=int, default=pipeline.REPLICATES)
    p = commands.add_parser(
        "check-dry-run", help="the dry run's tables and totals against M4's (known answers)"
    )
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--dry-run-dir", type=Path, help=f"default: <data>/{pipeline.DRY_RUN_DIR}")
    p.add_argument("--m4-dir", type=Path, help=f"default: <data>/{pacing.M4_DIR}")
    p = commands.add_parser("stage-ingest", help="pipeline step: rows and labels tables (D073)")
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--role", choices=sorted(steps.ROLES), required=True)
    p.add_argument("--dev", type=Path, required=True, help="the file of days 0 to 21")
    p.add_argument("--source", type=Path, required=True, help="the file of the role's rows")
    p.add_argument("--source-sha256", required=True)
    p.add_argument("--vocabularies", type=Path, required=True)
    p.add_argument("--counts", type=Path, required=True, help="count record of the test role")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--m4-rows", type=Path, help="validation role: M4's rows table (D073)")
    p = commands.add_parser("stage-compare", help="pipeline step: Go's scores against Python's")
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--python", type=Path, required=True)
    p.add_argument("--go", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--graph", nargs="+", required=True)
    p = commands.add_parser("stage-stats", help="pipeline step: one family's statistics (D075)")
    p.add_argument("stage", choices=pipeline.STATISTICS)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--role", choices=sorted(steps.ROLES), required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--replicates", type=int, required=True)
    for kind in (pipeline.PYTHON, pipeline.GO, pipeline.INT8):
        p.add_argument(f"--{kind}-not-computed", nargs="+", default=[], choices=pipeline.KINDS)
    p = commands.add_parser("manifest", help="the manifest of the frozen set and its copy (D079)")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--copy-to", type=Path, required=True, help="outside WSL (D049, D079)")
    p = commands.add_parser(
        "read-main", help="the main read R6: checks, the entry committed, then the test file"
    )
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--replay", type=Path, required=True, help="the Go command built at HEAD")
    p.add_argument("--library", type=Path, required=True, help="libonnxruntime.so.1.31.1 (D070)")
    p.add_argument(
        "--interrupted",
        dest="rerun",
        action="store_const",
        const=INTERRUPTED,
        help="rerun of a read that did not finish",
    )
    p = commands.add_parser(
        "report", help="README.md and docs/RESULTS.md from the committed results (D093)"
    )
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument(
        "--check", action="store_true", help="write nothing; exit 1 when a generated file differs"
    )
    args = parser.parse_args(argv)
    if args.command == "search":
        one = args.index is not None and len(args.model) == 1
        if args.index is not None and not one:
            parser.error("--index needs exactly one --model")
        if args.predict_batch is not None and not one:
            parser.error("--predict-batch needs one --model and one --index")

    if args.command == "download":
        archive = args.data / FILE_NAME
        download(archive)
        print(f"{archive}: {BYTES} bytes, SHA-256 {SHA256}")
        return 0
    if args.command == "counts":
        counts(args.data / FILE_NAME, args.out)
        print(f"wrote {args.out}")
        return 0
    if args.command == "conversions":
        conversions(args.data / FILE_NAME, args.out)
        return 0
    if args.command == "checks":
        return checks(args.data, args.counts, args.out, args.commit)
    if args.command == "anchor":
        return anchor_dev(args.data, args.checks, args.out, args.commit, args.bits, args.threads)
    if args.command == "read-anchor":
        threads = args.threads

        def runner(dev_path: Path, test_path: Path) -> Iterator[dict[str, Any]]:
            return anchor.read_runs(dev_path, test_path, threads=threads)

        code = anchor_read(args.repo, args.data, args.rerun, runner)
        print(f"wrote {args.repo / RESULTS}")
        return code
    if args.command == "features":
        check_commit(args.commit)
        pa.set_cpu_count(args.threads)
        pa.set_io_thread_count(args.threads)
        arrays = args.arrays or args.data / FEATURES_DIR
        features.features(args.data, args.checks, args.counts, args.out, arrays, args.commit)
        print(f"wrote {args.out} and {arrays}")
        return 0
    if args.command in ("determinism", "search", "finals", "export", "agree"):
        check_commit(args.commit)
    if args.command in ("export", "score", "agree"):
        return serving_command(args)
    if args.command == "determinism":
        training, validation = args.rows or (determinism.TRAINING_ROWS, determinism.VALIDATION_ROWS)
        record = determinism.determinism(
            args.repo, args.out, args.commit, training, validation, args.work
        )
        print(json.dumps({k: record[k] for k in ("4_and_4_threads", "2_and_4_threads")}))
        return 0
    if args.command == "select":
        record = selection.select(args.repo, train.REGISTERED)
        print(json.dumps({k: record[k] for k in (train.ESMM, selection.PROD, train.LR)}))
        return 0
    if args.command in ("search", "pairs", "finals"):
        return models_command(args)
    if args.command in ("pacing-config", "rows", "plan", "replay-ref", "select-pacers"):
        return pacing_command(args)
    if args.command in ("scores-check", "replay-check", "pacing-trials"):
        return compare_command(args)
    if args.command in (
        "dry-run",
        "rehearse",
        "check-dry-run",
        "stage-ingest",
        "stage-compare",
        "stage-stats",
    ):
        return pipeline_command(args)
    if args.command == "manifest":
        record = write_manifest(args.repo, args.data, args.copy_to)
        print(
            f"wrote {args.repo / MANIFEST}: {len(record['files'])} files, "
            f"{record['copied_and_checked']} copied and checked"
        )
        return 0
    if args.command == "read-main":
        code = main_read(args.repo, args.data, args.replay, args.library, args.rerun)
        print(
            f"exit {code}; {args.repo / MAIN_RESULTS} is written when the pipeline reaches its end"
        )
        return code
    if args.command == "report":
        return report_command(args.repo, args.check)
    lines, study_ends = report(read_counts(args.counts))
    print("\n".join(lines))
    return 1 if study_ends else 0


if __name__ == "__main__":
    sys.exit(main())
