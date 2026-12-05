"""The known-answer cases of testdata/pacing (D058) and a broken variant of each property they test
(SPEC 5); plan shares; the configuration file; the rows, plan and replay-ref commands on synthetic
files; the selection of the pacers from committed records."""

import hashlib
import json
import math
import shutil
import struct
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bidding_lab import cli, features, pacing, tables
from bidding_lab.anchor import Days
from bidding_lab.checks import DEV_FILE, CountsMismatch, run_checks
from bidding_lab.counts import count_days
from bidding_lab.data import FILE_NAME, ChecksumMismatch, sha256_file
from bidding_lab.pacing import DAY, DUAL, NONE, PID, CampaignDay, Pacer, Plan, Rows, Run, State
from bidding_lab.selection import PROD, SelectionRefused
from bidding_lab.synthetic import random_rows, write_tsv_gz
from bidding_lab.train import ESMM, LR

REPO = Path(__file__).resolve().parent.parent
FIXTURES = REPO / "testdata" / "pacing"
CASES = sorted(p.stem for p in FIXTURES.glob("*.json"))
COMMIT = "c0" * 20


# The fixtures.


def load(name: str) -> dict[str, Any]:
    case: dict[str, Any] = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    return case


def inputs(case: dict[str, Any]) -> tuple[Rows, list[float], Plan]:
    r, p = case["rows"], case["plan"]
    rows = Rows(r["timestamp"], r["campaign"], r["cost"], r["cpo"], r["y"])
    scores = np.array(r["p"], dtype=np.float32).astype(np.float64).tolist()
    if scores != r["p"]:
        raise ValueError("a score of the case is not a float32")
    plan = Plan(
        {c: k for k, c in enumerate(p["campaign"])}, p["w"], p["W"], p["default_w"], p["default_W"]
    )
    return rows, scores, plan


def run_of(case: dict[str, Any], spec: dict[str, Any]) -> Run:
    name = spec["pacer"]
    if name == PID:
        pacer = Pacer(PID, k_p=spec["k_p"], k_i=spec["k_i"], k_d=spec["k_d"])
    elif name == DUAL:
        pacer = Pacer(DUAL, epsilon=spec["epsilon"])
    else:
        pacer = Pacer(NONE)
    return Run(
        pacer,
        spec["r"],
        case["slices"],
        case["y_bar"],
        case["phi_low"],
        case["mu_high"],
        case["min_rows"],
    )


def same(found: Any, expected: Any) -> bool:
    """Equal values, floats equal as float64 bits."""
    if isinstance(expected, float) or isinstance(found, float):
        return isinstance(found, float) and struct.pack("<d", found) == struct.pack("<d", expected)
    if isinstance(expected, list):
        return (
            isinstance(found, list)
            and len(found) == len(expected)
            and all(same(f, e) for f, e in zip(found, expected, strict=True))
        )
    return bool(found == expected) and type(found) is type(expected)


def observed(cd: CampaignDay) -> dict[str, Any]:
    return {
        "day": cd.day,
        "campaign": cd.campaign,
        "rows": cd.rows,
        "budget": cd.budget,
        "wins": cd.wins,
        "won_rows": cd.won_rows,
        "utility": cd.utility,
        "value": cd.value,
        "spend": cd.spend,
        "tau": cd.tau,
        "binding": cd.binding,
        "phi": cd.phi,
        "mu": cd.mu,
    }


def differences(name: str) -> list[str]:
    """Every expected number of the case that the replay does not give, as float64 bits."""
    case = load(name)
    rows, scores, plan = inputs(case)
    found: list[str] = []
    for k, spec in enumerate(case["runs"]):
        if spec["tolerance"]:
            raise ValueError(f"{name}: run {k} has a tolerance; every value here is exact")
        results = pacing.replay(rows, scores, plan, run_of(case, spec))
        expect = spec["expect"]
        got = [observed(cd) for cd in results]
        if len(got) != len(expect["campaign_days"]):
            found.append(
                f"run {k}: {len(got)} campaign-days; expected {len(expect['campaign_days'])}"
            )
            continue
        for cd, want in zip(got, expect["campaign_days"], strict=True):
            found += [
                f"run {k} {want['day']}/{want['campaign']} {key}: {cd[key]!r} != {want[key]!r}"
                for key in want
                if not same(cd[key], want[key])
            ]
        totals = pacing.totals(results)
        found += [
            f"run {k} totals {key}: {totals[key]!r} != {value!r}"
            for key, value in expect["totals"].items()
            if not same(totals[key], value)
        ]
    return found


def failing() -> set[str]:
    """The cases that differ from their expected values, or raise."""
    failed = set()
    for name in CASES:
        try:
            if differences(name):
                failed.add(name)
        except ArithmeticError, IndexError, KeyError, ValueError:
            failed.add(name)
    return failed


@pytest.mark.parametrize("name", CASES)
def test_known_answer_case(name: str) -> None:
    assert differences(name) == []


def test_every_case_uses_the_registered_constants() -> None:
    config = json.loads((REPO / pacing.CONFIG).read_text(encoding="utf-8"))
    assert pacing.MIN_ROWS == 200
    assert load("scope-200")["min_rows"] == pacing.MIN_ROWS
    assert len(CASES) == 12
    for name in CASES:
        case = load(name)
        assert (case["phi_low"], case["mu_high"]) == (config["phi_low"], config["mu_high"])
        assert case["slices"] in pacing.SLICES
        assert all(spec["r"] in pacing.R_VALUES for spec in case["runs"])


# Broken variants: each replaces one function of pacing.py by a version with one defect.

original_end_of_slice = pacing.end_of_slice
original_shares = Plan.shares


def updates_at_slice_start(
    by_slice: Sequence[Sequence[int]],
    state: State,
    play: Callable[[int], None],
    update: Callable[[int], None],
) -> tuple[list[float], list[float]]:
    phi, mu = [], []
    for h, rows in enumerate(by_slice):
        update(h)
        phi.append(state.phi)
        mu.append(state.mu)
        for i in rows:
            play(i)
    return phi, mu


def updates_after_rows_only(
    by_slice: Sequence[Sequence[int]],
    state: State,
    play: Callable[[int], None],
    update: Callable[[int], None],
) -> tuple[list[float], list[float]]:
    phi, mu = [], []
    for h, rows in enumerate(by_slice):
        phi.append(state.phi)
        mu.append(state.mu)
        for i in rows:
            play(i)
        if rows:
            update(h)
    return phi, mu


def pid_without(clip: str) -> Callable[[State, float, float, Pacer, float], None]:
    def update(state: State, cumulative: float, budget: float, pacer: Pacer, low: float) -> None:
        e = cumulative - state.spend / budget
        state.integral = state.integral + e
        u = (pacer.k_p * e + pacer.k_i * state.integral) + pacer.k_d * (e - state.e_prev)
        state.phi = max(u, low) if clip == "upper" else min(u, 0.0)
        state.e_prev = e

    return update


def pid_integral_late(
    state: State, cumulative: float, budget: float, pacer: Pacer, low: float
) -> None:
    e = cumulative - state.spend / budget
    u = (pacer.k_p * e + pacer.k_i * state.integral) + pacer.k_d * (e - state.e_prev)
    state.integral = state.integral + e
    state.phi = min(max(u, low), 0.0)
    state.e_prev = e


def pid_derivative_from_first_error(
    state: State, cumulative: float, budget: float, pacer: Pacer, low: float
) -> None:
    e = cumulative - state.spend / budget
    first = state.integral == 0.0 and state.e_prev == 0.0
    state.integral = state.integral + e
    u = (pacer.k_p * e + pacer.k_i * state.integral) + pacer.k_d * (
        0.0 if first else e - state.e_prev
    )
    state.phi = min(max(u, low), 0.0)
    state.e_prev = e


def dual_without(clip: str) -> Callable[[State, float, float, Pacer, float], None]:
    def update(state: State, share: float, budget: float, pacer: Pacer, high: float) -> None:
        mu = state.mu - pacer.epsilon * (share - state.z / budget)
        state.mu = min(mu, high) if clip == "zero" else max(mu, 0.0)

    return update


def e_from_hour_share(state: State, run: Run, share: float, cumulative: float, b: float) -> None:
    original_end_of_slice(state, run, share, share, b)


def dual_with_cumulative(state: State, run: Run, share: float, cumulative: float, b: float) -> None:
    original_end_of_slice(state, run, cumulative, cumulative, b)


def calibration_in_scope(rows: Rows, scores: Sequence[float]) -> dict[int, float]:
    kept = {
        i
        for _, _, idx, _ in pacing.campaign_days(rows, load("calibration")["min_rows"])
        for i in idx
    }
    sums: dict[int, float] = {}
    counts: dict[int, int] = {}
    for i in sorted(kept):
        d = rows.timestamp[i] // DAY
        sums[d] = sums.get(d, 0.0) + scores[i]
        counts[d] = counts.get(d, 0) + 1
    return {d: sums[d] / counts[d] for d in sums}


def calibration_over_all_days(rows: Rows, scores: Sequence[float]) -> dict[int, float]:
    total = 0.0
    for p in scores:
        total = total + p
    return {t // DAY: total / len(scores) for t in rows.timestamp}


def first_plan_for_all(plan: Plan, campaign: int) -> tuple[list[float], list[float]]:
    if campaign not in plan.position and plan.w:
        return plan.w[0], plan.W[0]
    return original_shares(plan, campaign)


def pid_without_multiplier(pacer: Pacer, base: float, state: State) -> float:
    return base / (1.0 + state.mu) if pacer.name == DUAL else base


BROKEN: dict[str, tuple[str, Any, set[str]]] = {
    "updates at the start of the slice": ("replay_slices", updates_at_slice_start, {"pid-kp"}),
    "slices without rows not updated": (
        "replay_slices",
        updates_after_rows_only,
        {"pid-kp", "dual"},
    ),
    "e from the slice's share, not the cumulative": ("end_of_slice", e_from_hour_share, {"pid-kp"}),
    "dual with W": ("end_of_slice", dual_with_cumulative, {"dual"}),
    "no cap": ("wins", lambda b, r, c: b > c, {"none-budget"}),
    "the cap after the win test": ("wins", lambda b, r, c: b > c and c <= r, {"none-budget"}),
    "tau at 1.0 B": ("exhaustion_level", lambda budget: budget, {"none-budget", "tau-binding"}),
    "tau when spend passes 0.99 B": ("exhausted", lambda s, level: s > level, {"tau-binding"}),
    "binding above B only": ("is_binding", lambda u, b: u > b, {"tau-binding"}),
    "calibration over in-scope rows only": ("day_means", calibration_in_scope, {"calibration"}),
    "one calibration mean over all days": ("day_means", calibration_over_all_days, {"calibration"}),
    "scope above 200 rows": ("in_scope", lambda n, s, m: n > m and s > 0, {"scope-200"}),
    "scope with zero spend": ("in_scope", lambda n, s, m: n >= m and s >= 0, {"scope-200"}),
    "ties in reverse file order": (
        "replay_order",
        lambda idx, ts: sorted(idx, key=lambda i: (ts[i], -i)),
        {"ties"},
    ),
    "file order without a sort": ("replay_order", lambda idx, ts: list(idx), {"ties"}),
    "hourly slices at 96": ("slice_of", lambda t, s: (t % DAY) // 3600, {"slices-96"}),
    "phi without the clip at 0": ("pid_update", pid_without("upper"), {"pid-kp"}),
    "phi without the clip at phi_low": ("pid_update", pid_without("lower"), {"pid-clip"}),
    "integral without the slice's error": ("pid_update", pid_integral_late, {"pid-terms"}),
    "derivative without e_-1 = 0": (
        "pid_update",
        pid_derivative_from_first_error,
        {"pid-terms"},
    ),
    "pid bids without exp(phi)": ("bid", pid_without_multiplier, {"pid-kp"}),
    "mu without the clip at 0": ("dual_update", dual_without("zero"), {"dual"}),
    "mu without the clip at mu_high": ("dual_update", dual_without("high"), {"dual-clip"}),
}


def test_the_cases_pass_before_any_change() -> None:
    assert failing() == set()


@pytest.mark.parametrize("variant", sorted(BROKEN))
def test_a_broken_variant_fails_its_cases(variant: str, monkeypatch: pytest.MonkeyPatch) -> None:
    name, replacement, cases = BROKEN[variant]
    monkeypatch.setattr(pacing, name, replacement)
    assert cases <= failing()


def test_a_campaign_without_plan_spend_needs_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Plan, "shares", first_plan_for_all)
    assert "no-plan" in failing()


# Plan shares (D052).


def test_plan_shares_from_hand_spend_over_two_plan_days() -> None:
    # Campaign 5: cost 1 in hour 1 of day 0, 2 in hour 1 and 1 in hour 5 of day 1, so s[1] = 3/4
    # and s[5] = 1/4. Campaign 6 has rows without cost: no plan spend. Campaign 3 has spend.
    rows = [(1 * 3600 + 10, 5, 1.0), (DAY + 3600, 5, 2.0), (DAY + 5 * 3600, 5, 1.0)]
    rows += [(200, 6, 0.0), (DAY + 7, 6, 0.0), (23 * 3600, 3, 0.25)]
    t, c, cost = (np.array(col) for col in zip(*rows, strict=True))
    plan = pacing.plan_shares(t.astype(np.int64), c.astype(np.int64), cost, 24)
    assert plan.campaign.tolist() == [3, 5]
    floor = 0.5 / 24
    expected = [floor] * 24
    expected[1], expected[5] = 0.5 * 0.75 + floor, 0.5 * 0.25 + floor
    assert plan.w[1].tolist() == expected
    assert plan.w[0].tolist() == [floor] * 23 + [0.5 * 1.0 + floor]
    cumulative = 0.0
    for h in range(24):
        cumulative = expected[h] if h == 0 else cumulative + expected[h]
        assert plan.W[1][h] == cumulative
    assert plan.default_w.tolist() == [1.0 / 24] * 24
    assert plan.default_W[0] == 1.0 / 24 and plan.default_W[1] == 1.0 / 24 + 1.0 / 24


def test_96_slices_split_at_15_minutes_and_sum_to_1() -> None:
    t = np.array([899, 900, 86_399], dtype=np.int64)
    plan = pacing.plan_shares(t, np.array([1, 1, 1], dtype=np.int64), np.array([1.0, 2.0, 1.0]), 96)
    floor = 0.5 / 96
    assert plan.w.shape == (1, 96)
    assert plan.w[0, 0] == 0.5 * 0.25 + floor and plan.w[0, 1] == 0.5 * 0.5 + floor
    assert plan.w[0, 95] == 0.5 * 0.25 + floor and plan.w[0, 2] == floor
    # W adds 96 rounded values in turn, each rounding at most half an ulp of 1.
    assert abs(math.fsum(plan.w[0]) - 1.0) < 1e-15 and abs(plan.W[0, -1] - 1.0) <= 96 * 2**-53
    assert abs(math.fsum(plan.default_w) - 1.0) < 1e-15


def test_plan_shares_refuse_other_slices() -> None:
    one = np.array([1], dtype=np.int64)
    with pytest.raises(ValueError, match="48 slices"):
        pacing.plan_shares(one, one, np.array([1.0]), 48)


def test_plan_shares_with_a_broken_floor_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    def floor_of_24(s: Sequence[float], slices: int) -> tuple[list[float], list[float]]:
        w = [0.5 * s_h + 0.5 / 24 for s_h in s]
        return w, [math.fsum(w[: h + 1]) for h in range(len(w))]

    monkeypatch.setattr(pacing, "shares", floor_of_24)
    with pytest.raises(AssertionError):
        test_96_slices_split_at_15_minutes_and_sum_to_1()


def test_row_order_sums_keep_file_order_within_a_key() -> None:
    keys = np.array([2, 1, 2, 2], dtype=np.int64)
    values = np.array([1e16, 5.0, 1.0, 1.0])
    # Added in row order, each 1 rounds away at 1e16; numpy's pairwise sum of 3 values agrees,
    # so the test is the grouping and the order.
    assert pacing.row_order_sums(keys, values) == {1: 5.0, 2: 1e16}
    assert pacing.row_order_sums(np.empty(0, dtype=np.int64), np.empty(0)) == {}


# The configuration file (D052).


def test_the_configuration_file_is_what_the_code_writes() -> None:
    vocabulary = json.loads((REPO / "records" / "vocabulary.json").read_text(encoding="utf-8"))
    config = pacing.pacing_config(vocabulary["y_bar"]["positives"], vocabulary["y_bar"]["rows"])
    committed = (REPO / pacing.CONFIG).read_text(encoding="utf-8")
    assert pacing.config_text(config) == committed
    finals = json.loads((REPO / "records" / "finals.json").read_text(encoding="utf-8"))
    assert config["y_bar"] == finals["y_bar"]["value"] == 136_653 / 10_270_476
    assert config["phi_low"] == -math.log(100.0) and config["mu_high"] == 99.0


def test_configurations_are_in_cartesian_order_with_the_last_fastest() -> None:
    config = pacing.pacing_config(1, 2)
    pid = [(e["k_p"], e["k_i"], e["k_d"]) for e in config["pid"]]
    assert pid[:3] == [(0.5, 0.0, 0.0), (0.5, 0.0, 0.5), (0.5, 0.25, 0.0)]
    assert pid[-1] == (4.0, 1.0, 0.5) and len(set(pid)) == 24
    assert [e["index"] for e in config["pid"]] == list(range(24))
    epsilon = [e["epsilon"] for e in config["dual"]]
    assert epsilon[0] == 0.1 and epsilon[-1] == 100.0 and epsilon == sorted(epsilon)
    assert all(
        math.isclose(e, 10 ** (-1 + 3 * j / 23), rel_tol=1e-15) for j, e in enumerate(epsilon)
    )


def test_load_config_refuses_a_missing_configuration(tmp_path: Path) -> None:
    config = pacing.pacing_config(1, 2)
    del config["dual"][7]
    path = tmp_path / "pacing.json"
    path.write_text(pacing.config_text(config), encoding="utf-8")
    with pytest.raises(ValueError, match="dual indices"):
        pacing.load_config(path)


def test_pacing_config_command_writes_the_committed_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pacing, "check_versions", lambda: {"python": "test"})
    (tmp_path / "records").mkdir()
    shutil.copy(REPO / "records" / "vocabulary.json", tmp_path / "records" / "vocabulary.json")
    assert cli.main(["pacing-config", "--repo", str(tmp_path)]) == 0
    assert (tmp_path / pacing.CONFIG).read_bytes() == (REPO / pacing.CONFIG).read_bytes()


# The rows and plan commands on synthetic files.


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Days 0 to 22 of random rows through R2's checks and the features command."""
    root = tmp_path_factory.mktemp("pacing")
    data = root / "data"
    data.mkdir()
    archive = data / FILE_NAME
    write_tsv_gz(archive, random_rows(6_000, n_days=23, seed=11))
    r0 = {"sha256": "ab" * 32, "days": count_days(archive)}
    checks = run_checks(archive, data, r0, "ab" * 32, {}, COMMIT)
    (root / "checks.json").write_text(json.dumps(checks), encoding="utf-8")
    (root / "counts.json").write_text(json.dumps(r0), encoding="utf-8")
    patch = pytest.MonkeyPatch()
    patch.setattr(features, "check_versions", lambda: {"python": "test"})
    features.features(
        data,
        root / "checks.json",
        root / "counts.json",
        root / "vocabulary.json",
        data / "features",
        COMMIT,
    )
    patch.undo()
    return {"root": root, "data": data}


@pytest.fixture
def same_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pacing, "check_versions", lambda: {"python": "test"})


def write_validation_rows(synthetic: dict[str, Any], out: Path, **paths: Path) -> dict[str, Any]:
    root = synthetic["root"]
    return pacing.validation_rows(
        synthetic["data"],
        paths.get("checks", root / "checks.json"),
        paths.get("vocabulary", root / "vocabulary.json"),
        synthetic["data"] / "features",
        out,
    )


@pytest.mark.usefixtures("same_versions")
def test_rows_hold_the_validation_rows_in_file_order(
    synthetic: dict[str, Any], tmp_path: Path
) -> None:
    meta = write_validation_rows(synthetic, tmp_path / "rows")
    table = tables.read_table(tmp_path / "rows", "rows", tables.ROWS)
    days = Days([synthetic["data"] / DEV_FILE])
    for name in ("timestamp", "campaign", "cost", "cpo"):
        assert table.columns[name].tolist() == days.column(name, 19, 21).tolist()
    day = np.load(synthetic["data"] / "features" / "day.npy")
    selected = (day >= 19) & (day <= 21)
    x = np.load(synthetic["data"] / "features" / "x.npy")[selected]
    assert table.columns["x"].dtype == np.int64 and table.columns["x"].tolist() == x.tolist()
    y = np.load(synthetic["data"] / "features" / "y.npy")[selected]
    assert table.columns["y"].tolist() == y.tolist()
    record = json.loads((synthetic["root"] / "vocabulary.json").read_text(encoding="utf-8"))
    counts = {d["day"]: d["rows"] for d in record["day_counts"]}
    assert meta["days"] == [19, 20, 21]
    assert [(d["day"], d["rows"]) for d in meta["day_rows"]] == [
        (d, counts[d]) for d in (19, 20, 21)
    ]
    assert meta["day_rows"][0]["first_row"] == 0
    assert meta["day_rows"][1]["first_row"] == counts[19]
    assert meta["timestamp_non_decreasing"] is True
    assert meta["source_sha256"] == sha256_file(synthetic["data"] / DEV_FILE)
    assert meta["x_sha256"] == sha256_file(synthetic["data"] / "features" / "x.npy")


@pytest.mark.usefixtures("same_versions")
def test_rows_refuse_counts_that_differ_before_writing(
    synthetic: dict[str, Any], tmp_path: Path
) -> None:
    record = json.loads((synthetic["root"] / "vocabulary.json").read_text(encoding="utf-8"))
    record["day_counts"][20]["y"] += 1
    path = tmp_path / "vocabulary.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(CountsMismatch, match="day 20 y"):
        write_validation_rows(synthetic, tmp_path / "rows", vocabulary=path)
    assert not (tmp_path / "rows").exists()


@pytest.mark.usefixtures("same_versions")
def test_rows_refuse_arrays_other_than_the_recorded_ones(
    synthetic: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = json.loads((synthetic["root"] / "vocabulary.json").read_text(encoding="utf-8"))
    record["files"]["x.npy"]["sha256"] = "0" * 64
    path = tmp_path / "vocabulary.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(pacing, "Days", None)
    with pytest.raises(ChecksumMismatch):
        write_validation_rows(synthetic, tmp_path / "rows", vocabulary=path)


@pytest.mark.usefixtures("same_versions")
def test_plan_command_writes_four_tables_and_the_scope(
    synthetic: dict[str, Any], tmp_path: Path
) -> None:
    root = synthetic["root"]
    write_validation_rows(synthetic, tmp_path / "rows")
    record = pacing.plans(
        synthetic["data"],
        root / "checks.json",
        tmp_path / "rows",
        tmp_path / "m4",
        tmp_path / "plan.json",
        COMMIT,
    )
    assert json.loads((tmp_path / "plan.json").read_text(encoding="utf-8")) == record
    assert [(e["plan_days"], e["slices"]) for e in record["plans"]] == [
        ([0, 18], 24),
        ([0, 18], 96),
        ([0, 21], 24),
        ([0, 21], 96),
    ]
    days = Days([synthetic["data"] / DEV_FILE])
    for entry in record["plans"]:
        table = tables.read_table(tmp_path / "m4" / entry["table"], "plan", pacing.PLAN_SCHEMA)
        assert table.sha256 == entry["header_sha256"]
        assert table.meta["slices"] == entry["slices"] == table.columns["w"].shape[1]
        first, last = entry["plan_days"]
        campaign, cost = days.column("campaign", first, last), days.column("cost", first, last)
        spend = pacing.row_order_sums(campaign, cost)
        assert table.columns["campaign"].tolist() == sorted(c for c, s in spend.items() if s > 0)
        assert entry["campaigns"] + entry["campaigns_without_plan_spend"] == len(spend)
        w = table.columns["w"]
        assert np.all(np.abs(w.sum(axis=1) - 1.0) < 1e-12)
        assert table.columns["W"][:, -1].tolist() == [np.cumsum(r)[-1] for r in w]
    scope = record["validation_scope"]
    rows = pacing.rows_from(tables.read_table(tmp_path / "rows", "rows", tables.ROWS))
    groups = pacing.group_campaign_days(rows)
    assert sum(d["campaign_days"] for d in scope["days"]) == len(groups)
    for d in scope["days"]:
        assert d["campaign_days"] == d["in_scope"] + d["fewer_rows"] + d["no_spend"]
    assert record["commit"] == COMMIT


# The replay-ref command and its tables.


def small_rows(directory: Path) -> int:
    """Two days of 3 campaigns, 230 rows each, the last campaign of day 20 with 199 rows."""
    rng = np.random.default_rng(5)
    parts = []
    for day in (19, 20):
        for campaign, n in ((4, 230), (8, 230), (9, 230 if day == 19 else 199)):
            t = day * DAY + np.sort(rng.integers(0, DAY, n))
            parts.append((t, np.full(n, campaign), rng.random(n) * 0.01, rng.random(n) * 4))
    order = np.argsort(np.concatenate([p[0] for p in parts]), kind="stable")
    t, c, cost, cpo = (np.concatenate([p[k] for p in parts])[order] for k in range(4))
    n = t.size
    x = rng.integers(0, 3, (n, 11))
    y = (rng.random(n) < 0.2).astype(np.int8)
    pacing.write_rows(directory, x, t.astype(np.int64), c.astype(np.int64), cost, cpo, y, {})
    return n


GRAPHS = {
    "lr": ("trial-lr-1.onnx", ("p",)),
    "ctr": ("final-ctr-deepfm-37-seed0.onnx", ("p",)),
    "cvr": ("final-cvr-deepfm-64-seed0.onnx", ("p",)),
    "esmm": ("final-esmm-38-seed0.onnx", ("pctr", "pcvr", "pctcvr")),
}


def score_tables(root: Path, rows: Path, n: int | None = None) -> dict[str, Path]:
    """A scores table per graph of GRAPHS, scored from the rows table `rows` (`n` rows if given)."""
    table = tables.read_table(rows, "rows", tables.ROWS)
    n = table.columns["timestamp"].shape[0] if n is None else n
    rng = np.random.default_rng(6)
    found = {}
    for name, (graph, outputs) in GRAPHS.items():
        columns = [(o, (rng.random(n) * 0.05).astype(np.float32)) for o in outputs]
        tables.write_table(root / name, "scores", columns, {"graph": graph, "rows": table.sha256})
        found[name] = root / name
    return found


def plan_table(directory: Path, slices: int, plan_days: tuple[int, int] = (0, 18)) -> None:
    rng = np.random.default_rng(7)
    s = rng.random((2, slices))
    s /= s.sum(axis=1, keepdims=True)
    w = 0.5 * s + 0.5 / slices
    arrays = pacing.PlanArrays(
        np.array([4, 9], dtype=np.int64),
        w,
        np.cumsum(w, axis=1),
        np.full(slices, 1 / slices),
        np.cumsum(np.full(slices, 1 / slices)),
    )
    pacing.write_plan(directory, arrays, {"plan_days": list(plan_days), "slices": slices})


@pytest.mark.usefixtures("same_versions")
@pytest.mark.parametrize("model", [LR, PROD, ESMM])
def test_replay_ref_writes_one_table_per_configuration(model: str, tmp_path: Path) -> None:
    small_rows(tmp_path / "rows")
    scores = score_tables(tmp_path, tmp_path / "rows")
    plan_table(tmp_path / "plan", 24)
    dirs = {LR: [scores["lr"]], PROD: [scores["ctr"], scores["cvr"]], ESMM: [scores["esmm"]]}
    seed = None if model == LR else 0
    for pacer, indices in ((NONE, [0]), (PID, [0, 23]), (DUAL, [5])):
        metas = pacing.replay_reference(
            tmp_path / "rows",
            dirs[model],
            model,
            seed,
            tmp_path / "plan",
            REPO / pacing.CONFIG,
            pacer,
            indices,
            0.25,
            tmp_path / "out",
        )
        assert [m["index"] for m in metas] == indices
        for meta in metas:
            run = pacing.Run(
                pacing.pacer_of(pacing.load_config(REPO / pacing.CONFIG)[0], pacer, meta["index"]),
                0.25,
                24,
                0.013305420313527825,
                -math.log(100.0),
                99.0,
            )
            name = pacing.replay_name(model, seed, run)
            table = tables.read_table(
                tmp_path / "out" / name, "replay", pacing.replay_schema(pacer)
            )
            assert table.meta == meta
            assert table.columns["day"].tolist() == [19, 19, 19, 20, 20]
            assert table.columns["campaign"].tolist() == [4, 8, 9, 4, 8]
            assert int(table.columns["wins"].sum()) == meta["totals"]["wins"]
            per_slice = {NONE: (), PID: ("phi", "multiplier"), DUAL: ("mu",)}[pacer]
            for column in per_slice:
                assert table.columns[column].shape == (5, 24)
    product = np.multiply(
        *(
            tables.read_table(scores[k], "scores", [("p", "float32", ("n",))]).columns["p"]
            for k in ("ctr", "cvr")
        ),
        dtype=np.float32,
    )
    rows = tables.read_table(tmp_path / "rows", "rows", tables.ROWS)
    found, _ = pacing.model_scores(PROD, 0, [scores["ctr"], scores["cvr"]], rows)
    assert found == product.astype(np.float64).tolist()


@pytest.mark.usefixtures("same_versions")
def test_replay_ref_refuses_scores_of_other_rows_or_a_missing_graph(tmp_path: Path) -> None:
    n = small_rows(tmp_path / "rows")
    # Another rows table of the same length: the same columns, another meta.
    c = tables.read_table(tmp_path / "rows", "rows", tables.ROWS).columns
    pacing.write_rows(
        tmp_path / "other",
        c["x"],
        c["timestamp"],
        c["campaign"],
        c["cost"],
        c["cpo"],
        c["y"],
        {"source_sha256": "0" * 64},
    )
    scores = score_tables(tmp_path / "of-other", tmp_path / "other")
    longer = score_tables(tmp_path / "longer", tmp_path / "rows", n + 1)
    plan_table(tmp_path / "plan", 24)
    args = (tmp_path / "plan", REPO / pacing.CONFIG, NONE, [0], 0.5, tmp_path / "out")
    with pytest.raises(tables.TableRefused, match="scored from rows table"):
        pacing.replay_reference(tmp_path / "rows", [scores["lr"]], LR, None, *args)
    with pytest.raises(tables.TableRefused, match="rows; the rows table has"):
        pacing.replay_reference(tmp_path / "rows", [longer["lr"]], LR, None, *args)
    with pytest.raises(ValueError, match="LR has no seed"):
        pacing.replay_reference(tmp_path / "rows", [scores["esmm"]], ESMM, None, *args)
    with pytest.raises(ValueError, match="2 score tables"):
        pacing.replay_reference(tmp_path / "rows", [scores["ctr"]], PROD, 0, *args)


@pytest.mark.usefixtures("same_versions")
@pytest.mark.parametrize(
    ("model", "seed", "tables_of"),
    [
        (LR, None, ["ctr"]),
        (ESMM, 0, ["ctr"]),
        (ESMM, 1, ["esmm"]),
        (PROD, 0, ["ctr", "ctr"]),
        (PROD, 0, ["cvr", "ctr"]),
        (PROD, 1, ["ctr", "cvr"]),
    ],
)
def test_replay_ref_refuses_scores_of_another_model_or_seed(
    model: str, seed: int | None, tables_of: list[str], tmp_path: Path
) -> None:
    small_rows(tmp_path / "rows")
    scores = score_tables(tmp_path, tmp_path / "rows")
    plan_table(tmp_path / "plan", 24)
    with pytest.raises(tables.TableRefused, match="scores of graph"):
        pacing.replay_reference(
            tmp_path / "rows",
            [scores[k] for k in tables_of],
            model,
            seed,
            tmp_path / "plan",
            REPO / pacing.CONFIG,
            NONE,
            [0],
            0.5,
            tmp_path / "out",
        )


@pytest.mark.usefixtures("same_versions")
@pytest.mark.parametrize(
    ("plan_days", "meta_slices"), [((0, 21), 24), ((0, 18), 96), ((0, 17), 24)]
)
def test_replay_ref_refuses_a_plan_of_other_days_or_slices(
    plan_days: tuple[int, int], meta_slices: int, tmp_path: Path
) -> None:
    small_rows(tmp_path / "rows")
    scores = score_tables(tmp_path, tmp_path / "rows")
    plan_table(tmp_path / "plan", 24, plan_days)
    if meta_slices != 24:
        header, _ = tables.read_header(tmp_path / "plan")
        header["meta"]["slices"] = meta_slices
        (tmp_path / "plan" / tables.HEADER).write_bytes(tables.header_text(header))
    with pytest.raises(tables.TableRefused, match="expected plan days"):
        pacing.replay_reference(
            tmp_path / "rows",
            [scores["lr"]],
            LR,
            None,
            tmp_path / "plan",
            REPO / pacing.CONFIG,
            NONE,
            [0],
            0.5,
            tmp_path / "out",
        )


def test_test_rows_take_the_plan_of_days_0_to_21() -> None:
    def table(meta: dict[str, Any], width: int = 24) -> tables.Table:
        return tables.Table({"w": np.zeros((1, width))}, meta, "")

    plan_21 = table({"plan_days": [0, 21], "slices": 24})
    pacing.check_plan_days(table({"days": [22, 28]}), plan_21)
    pacing.check_plan_days(table({"days": [19, 21]}), table({"plan_days": [0, 18], "slices": 24}))
    for days in ([19, 22], [], [29]):
        with pytest.raises(tables.TableRefused):
            pacing.check_plan_days(table({"days": days}), plan_21)


def test_replay_table_holds_the_won_rows_hash(tmp_path: Path) -> None:
    case = load("none-budget")
    rows, scores, plan = inputs(case)
    run = run_of(case, case["runs"][0])
    results = pacing.replay(rows, scores, plan, run)
    pacing.write_replay(tmp_path / "replay", results, run, {})
    table = tables.read_table(tmp_path / "replay", "replay", pacing.replay_schema(NONE))
    digest = bytes(table.columns["won_sha256"][0].tolist())
    assert digest == pacing.won_sha256([0, 2, 4, 6, 7])
    pair = (0).to_bytes(8, "little") + (2).to_bytes(8, "little")
    assert pacing.won_sha256([0, 2]) == hashlib.sha256(pair).digest()


def test_a_replay_refuses_a_plan_of_other_slices() -> None:
    case = load("slices-96")
    rows, scores, plan = inputs(case)
    run = run_of(case, case["runs"][0])
    with pytest.raises(ValueError, match="96 slices; the run 24"):
        pacing.replay(rows, scores, plan, Run(run.pacer, 0.5, 24, 0.5, run.phi_low, 99.0))


# The selection of the pacers (D054).


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def trial_lines(config_sha256: str) -> list[dict[str, Any]]:
    lines = []
    for model, r, pacer, index in pacing.expected_trials():
        utility = 10.0 + index % 5 if pacer != NONE else 1.0
        lines.append(
            {
                "model": model,
                "seed": None if model == LR else 0,
                "r": r,
                "pacer": pacer,
                "index": index,
                "slices": 24,
                "campaign_days": 3,
                "binding": 1,
                "wins": 9,
                "utility": utility,
                "value": 20.0,
                "spend": 5.0,
                **{k: "ab" * 32 for k in ("rows_sha256", "plan_sha256", "replay_sha256")},
                "scores_sha256": ["cd" * 32],
                "config_sha256": config_sha256,
                "versions": {"go": "go1.27.4"},
                "commit": COMMIT,
            }
        )
    return lines


@pytest.fixture
def records(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "config").mkdir(parents=True)
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "t@example.invalid")
    git(repo, "config", "commit.gpgsign", "false")
    shutil.copy(REPO / pacing.CONFIG, repo / pacing.CONFIG)
    write_trials(repo, trial_lines(sha256_file(repo / pacing.CONFIG)))
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "records")
    return repo


def write_trials(repo: Path, lines: Sequence[dict[str, Any]]) -> None:
    path = repo / pacing.PACING_TRIALS
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")


def test_select_pacers_takes_the_largest_utility_ties_to_the_smaller_index(records: Path) -> None:
    record = pacing.select_pacers(records)
    # Utility 10 + index mod 5 peaks at 14 for indices 4, 9, 14, 19: index 4 (K_P 0.5, K_I 1,
    # K_D 0) wins the tie.
    for model in pacing.MODELS:
        for r in ("0.25", "0.5"):
            chosen = record["selected"][model][r]
            assert chosen["pid"] == {
                "index": 4,
                "k_p": 0.5,
                "k_i": 1.0,
                "k_d": 0.0,
                "utility": 14.0,
            }
            assert chosen["dual"]["index"] == 4 and chosen["dual"]["utility"] == 14.0
            assert chosen["none"] == {"utility": 1.0}
    assert json.loads((records / pacing.PACING).read_text(encoding="utf-8")) == record
    assert record["trials_sha256"] == sha256_file(records / pacing.PACING_TRIALS)
    assert record["rows_sha256"] == record["plan_sha256"] == "ab" * 32
    assert record["scores_sha256"] == {m: ["cd" * 32] for m in pacing.MODELS}


def test_select_pacers_refuses_a_file_changed_since_its_commit(records: Path) -> None:
    lines = trial_lines(sha256_file(records / pacing.CONFIG))
    lines[3]["utility"] = 99.0
    write_trials(records, lines)
    with pytest.raises(SelectionRefused, match="changed"):
        pacing.select_pacers(records)


@pytest.mark.parametrize(
    "defect", ["missing", "repeated", "seed", "config", "rows", "plan", "scores"]
)
def test_select_pacers_refuses_incomplete_records(records: Path, defect: str) -> None:
    lines = trial_lines(sha256_file(records / pacing.CONFIG))
    if defect == "missing":
        del lines[40]
    elif defect == "repeated":
        lines[40] = lines[41]
    elif defect == "seed":
        lines[100]["seed"] = 1
    elif defect == "config":
        lines[100]["config_sha256"] = "0" * 64
    elif defect == "scores":
        lines[100]["scores_sha256"] = ["0" * 64]
    else:
        lines[100][f"{defect}_sha256"] = "0" * 64
    write_trials(records, lines)
    git(records, "commit", "-q", "-am", "edit")
    with pytest.raises(SelectionRefused):
        pacing.select_pacers(records)
    assert not (records / pacing.PACING).exists()
