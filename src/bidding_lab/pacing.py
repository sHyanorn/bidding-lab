"""Plan shares, budgets and the Python reference replay (METHODS 7, 9 and 10; D051 to D054, D057).

`rows` writes the rows table of the validation days; `plan` the plan tables of D052; `replay-ref`
replays one model's scores with a pacer; `select-pacers` selects each model's `pid` and `dual`
configuration from the committed tuning records; `pacing-config` writes `config/pacing.json`.
The reference replay is a plain loop over Python floats, written to be read against D051, not for
speed: the Go command `replay` must give the same bits (D053).
"""

import hashlib
import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from bidding_lab import tables, train
from bidding_lab.anchor import Days, checked_file, utc_now, write_json
from bidding_lab.checks import DEV_FILE, CountsMismatch
from bidding_lab.counts import SECONDS_PER_DAY, last_click
from bidding_lab.data import sha256_file
from bidding_lab.design import TEST_DAYS
from bidding_lab.features import FIELDS, VALIDATION_DAYS
from bidding_lab.selection import PROD, SelectionRefused, check_committed
from bidding_lab.utility import row_order_sum
from bidding_lab.versions import check_versions

DAY = SECONDS_PER_DAY
MIN_ROWS = 200  # METHODS 9
R_VALUES = (0.25, 0.5)  # METHODS 9
SLICES = (24, 96)  # METHODS 10: hours, and 15 minutes in the secondary run
PLAN_DAYS = ((0, 18), (0, 21))  # METHODS 10: validation replays, test replays
# The days a plan serves: rows of days 19 to 21 replay on plan days 0 to 18, of 22 to 28 on 0 to 21.
REPLAYED_DAYS = {
    PLAN_DAYS[0]: range(VALIDATION_DAYS[0], VALIDATION_DAYS[1] + 1),
    PLAN_DAYS[1]: TEST_DAYS,
}
EXHAUSTION = 0.99  # METHODS 9: tau at the win after which spend first reaches 0.99 B
# METHODS 10: the 24 configurations of each pacer, `pid` in Cartesian order, the last fastest.
K_P = (0.5, 1.0, 2.0, 4.0)
K_I = (0.0, 0.25, 1.0)
K_D = (0.0, 0.5)
DUAL_STEPS = 24
MU_HIGH = 99.0
NONE, PID, DUAL = "none", "pid", "dual"
PACERS = (NONE, PID, DUAL)
MODELS = (train.LR, PROD, train.ESMM)
# The output each model bids with (D051); PROD multiplies two graphs' `p`.
BID_OUTPUT = {train.LR: "p", PROD: "p", train.ESMM: "pctcvr"}

CONFIG = Path("config/pacing.json")
PLAN_RECORD = Path("records/plan.json")
PACING_TRIALS = Path("records/pacing-trials.jsonl")
PACING = Path("records/pacing.json")
# Outside the repository, beside the Parquet files (D057).
M4_DIR = "m4"
ROWS_TABLE = "rows-validation"

PLAN_SCHEMA: tables.Schema = (
    ("campaign", "int64", ("K",)),
    ("w", "float64", ("K", "S")),
    ("W", "float64", ("K", "S")),
    ("default_w", "float64", ("S",)),
    ("default_W", "float64", ("S",)),
)

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
Float32Array = npt.NDArray[np.float32]


# The configuration file of D052.


def pacing_config(positives: int, rows: int) -> dict[str, Any]:
    """D052's numbers, computed once by Python: `y_bar`, `phi_low`, `mu_high` and the 48
    configurations of METHODS 10."""
    return {
        "y_bar": positives / rows,
        "phi_low": -math.log(100.0),
        "mu_high": MU_HIGH,
        "pid": [
            {"index": 6 * a + 2 * b + c, "k_p": k_p, "k_i": k_i, "k_d": k_d}
            for a, k_p in enumerate(K_P)
            for b, k_i in enumerate(K_I)
            for c, k_d in enumerate(K_D)
        ],
        "dual": [
            {"index": j, "epsilon": 10.0 ** (-1.0 + 3.0 * j / 23.0)} for j in range(DUAL_STEPS)
        ],
    }


def config_text(config: dict[str, Any]) -> str:
    return json.dumps(config, indent=2) + "\n"


def write_config(repo: Path, out: Path) -> dict[str, Any]:
    """`config/pacing.json` from the training counts of `records/vocabulary.json`, on the
    registered software, whose C library gives `-log(100)` its bits (D052)."""
    check_versions()
    y_bar = json.loads((repo / train.VOCABULARY).read_text(encoding="utf-8"))["y_bar"]
    config = pacing_config(y_bar["positives"], y_bar["rows"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(config_text(config), encoding="utf-8", newline="\n")
    return config


def load_config(path: Path) -> tuple[dict[str, Any], str]:
    """The configuration file and its SHA-256, after its pacers are the 24 and 24 of D052."""
    config: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    pid = [entry["index"] for entry in config["pid"]]
    dual = [entry["index"] for entry in config["dual"]]
    if pid != list(range(len(K_P) * len(K_I) * len(K_D))) or dual != list(range(DUAL_STEPS)):
        raise ValueError(f"{path}: pid indices {pid}, dual indices {dual}; expected 0 to 23 each")
    return config, sha256_file(path)


# Plan shares (METHODS 10; D052).


@dataclass(frozen=True)
class PlanArrays:
    campaign: IntArray
    w: FloatArray
    W: FloatArray
    default_w: FloatArray
    default_W: FloatArray


def row_order_sums(keys: IntArray, values: FloatArray) -> dict[int, float]:
    """For each key, its values added in row order (METHODS 1)."""
    if keys.size == 0:
        return {}
    order = np.argsort(keys, kind="stable")
    keys, values = keys[order], values[order]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    ends = np.r_[starts[1:], keys.size]
    return {int(keys[s]): row_order_sum(values[s:e]) for s, e in zip(starts, ends, strict=True)}


def shares(s: Sequence[float], slices: int) -> tuple[list[float], list[float]]:
    """`w[h] = 0.5 * s[h] + 0.5 / S` and `W[h] = W[h-1] + w[h]` (D052)."""
    w = [0.5 * s_h + 0.5 / slices for s_h in s]
    cumulative: list[float] = []
    for h, w_h in enumerate(w):
        cumulative.append(w_h if h == 0 else cumulative[-1] + w_h)
    return w, cumulative


def plan_shares(
    timestamp: IntArray, campaign: IntArray, cost: FloatArray, slices: int
) -> PlanArrays:
    """D052 on the rows of the plan days, given in file order: for each campaign with positive
    spend, ascending, `s[h]` is its spend in slice `h` over its spend, each a row-order sum."""
    if slices not in SLICES:
        raise ValueError(f"{slices} slices; expected one of {SLICES}")
    slot = (timestamp % DAY) // (DAY // slices)
    total = row_order_sums(campaign, cost)
    distinct, position = np.unique(campaign, return_inverse=True)
    by_slot = row_order_sums(position.astype(np.int64) * slices + slot, cost)
    planned = [k for k, c in enumerate(distinct.tolist()) if total[c] > 0]
    w = np.empty((len(planned), slices))
    W = np.empty((len(planned), slices))
    for row, k in enumerate(planned):
        spend = total[int(distinct[k])]
        s = [by_slot.get(k * slices + h, 0.0) / spend for h in range(slices)]
        w[row], W[row] = shares(s, slices)
    default_w, default_W = shares([1.0 / slices] * slices, slices)
    return PlanArrays(
        distinct[planned].astype(np.int64), w, W, np.array(default_w), np.array(default_W)
    )


def plan_name(plan_days: tuple[int, int], slices: int) -> str:
    return f"plan-days-{plan_days[0]:02d}-{plan_days[1]:02d}-slices-{slices}"


def write_plan(directory: Path, plan: PlanArrays, meta: dict[str, Any]) -> str:
    columns = [
        ("campaign", plan.campaign),
        ("w", plan.w),
        ("W", plan.W),
        ("default_w", plan.default_w),
        ("default_W", plan.default_W),
    ]
    return tables.write_table(directory, "plan", columns, meta)


# The reference replay (METHODS 7, 9 and 10; D051).


@dataclass(frozen=True)
class Rows:
    """The columns a replay reads, as Python numbers, in rows-table order."""

    timestamp: list[int]
    campaign: list[int]
    cost: list[float]
    cpo: list[float]
    y: list[int]


@dataclass(frozen=True)
class Plan:
    position: dict[int, int]
    w: list[list[float]]
    W: list[list[float]]
    default_w: list[float]
    default_W: list[float]

    def shares(self, campaign: int) -> tuple[list[float], list[float]]:
        """The campaign's plan, or the default for a campaign without plan spend (D052)."""
        k = self.position.get(campaign)
        if k is None:
            return self.default_w, self.default_W
        return self.w[k], self.W[k]


@dataclass(frozen=True)
class Pacer:
    name: str
    index: int = 0
    k_p: float = 0.0
    k_i: float = 0.0
    k_d: float = 0.0
    epsilon: float = 0.0


@dataclass(frozen=True)
class Run:
    pacer: Pacer
    r: float
    slices: int
    y_bar: float
    phi_low: float
    mu_high: float
    min_rows: int = MIN_ROWS


@dataclass(frozen=True)
class CampaignDay:
    day: int
    campaign: int
    rows: int
    budget: float
    wins: int
    won_rows: list[int]
    utility: float
    value: float
    spend: float
    tau: float
    binding: bool
    phi: list[float] | None
    multiplier: list[float] | None
    mu: list[float] | None


@dataclass
class State:
    """One campaign-day's state (D051): remaining budget, sums, the spend `z` of the current
    slice, the controllers, `tau` once set, and the unpaced spend without a budget."""

    remaining: float
    spend: float = 0.0
    value: float = 0.0
    utility: float = 0.0
    z: float = 0.0
    phi: float = 0.0
    mu: float = 0.0
    integral: float = 0.0
    e_prev: float = 0.0
    tau: float | None = None
    unbudgeted: float = 0.0
    won: list[int] = field(default_factory=list)


def plan_from(table: tables.Table) -> Plan:
    c = table.columns
    return Plan(
        {int(k): i for i, k in enumerate(c["campaign"].tolist())},
        c["w"].tolist(),
        c["W"].tolist(),
        c["default_w"].tolist(),
        c["default_W"].tolist(),
    )


def rows_from(table: tables.Table) -> Rows:
    c = table.columns
    return Rows(
        c["timestamp"].tolist(),
        c["campaign"].tolist(),
        c["cost"].tolist(),
        c["cpo"].tolist(),
        c["y"].tolist(),
    )


def day_means(rows: Rows, scores: Sequence[float]) -> dict[int, float]:
    """`m_d`: the row-order sum of the scores of every row of day `d`, every campaign included,
    divided by their number (METHODS 7)."""
    sums: dict[int, float] = {}
    counts: dict[int, int] = {}
    for t, p in zip(rows.timestamp, scores, strict=True):
        d = t // DAY
        sums[d] = sums.get(d, 0.0) + p
        counts[d] = counts.get(d, 0) + 1
    return {d: sums[d] / counts[d] for d in sums}


def group_campaign_days(rows: Rows) -> dict[tuple[int, int], list[int]]:
    """Row indices of each (day, campaign), in file order."""
    groups: dict[tuple[int, int], list[int]] = {}
    for i, (t, c) in enumerate(zip(rows.timestamp, rows.campaign, strict=True)):
        groups.setdefault((t // DAY, c), []).append(i)
    return groups


def logged_spend(indices: Sequence[int], cost: Sequence[float]) -> float:
    """`S_cd`: the row-order sum of `cost` over the campaign-day's rows in file order."""
    total = 0.0
    for i in indices:
        total = total + cost[i]
    return total


def in_scope(rows: int, spend: float, min_rows: int) -> bool:
    """At least `min_rows` rows and positive logged spend (METHODS 9)."""
    return rows >= min_rows and spend > 0.0


def campaign_days(rows: Rows, min_rows: int) -> list[tuple[int, int, list[int], float]]:
    """The campaign-days in scope in ascending (day, campaign) order, with their rows in file
    order and `S_cd`."""
    found = []
    for (day, campaign), indices in sorted(group_campaign_days(rows).items()):
        spend = logged_spend(indices, rows.cost)
        if in_scope(len(indices), spend, min_rows):
            found.append((day, campaign, indices, spend))
    return found


def replay_order(indices: Sequence[int], timestamp: Sequence[int]) -> list[int]:
    """By timestamp, ties in file order: Python's sort is stable."""
    return sorted(indices, key=lambda i: timestamp[i])


def slice_of(timestamp: int, slices: int) -> int:
    return (timestamp % DAY) // (DAY // slices)


def bid(pacer: Pacer, base: float, state: State) -> float:
    if pacer.name == PID:
        return base * math.exp(state.phi)
    if pacer.name == DUAL:
        return base / (1.0 + state.mu)
    return base


def wins(amount: float, remaining: float, price: float) -> bool:
    """The bid capped at the remaining budget, then the second-price test (METHODS 9)."""
    return min(amount, remaining) > price


def exhaustion_level(budget: float) -> float:
    return EXHAUSTION * budget


def exhausted(spend: float, level: float) -> bool:
    return spend >= level


def is_binding(unbudgeted: float, budget: float) -> bool:
    """Unpaced bids without a budget would spend at least `B` (METHODS 9)."""
    return unbudgeted >= budget


def play_row(
    state: State, i: int, rows: Rows, p: float, mean: float, run: Run, level: float
) -> None:
    v, c = rows.cpo[i], rows.cost[i]
    p_cal = (p * run.y_bar) / mean
    base = v * p_cal
    if base > c:
        state.unbudgeted = state.unbudgeted + c
    if not wins(bid(run.pacer, base, state), state.remaining, c):
        return
    y = float(rows.y[i])
    state.remaining = state.remaining - c
    state.spend = state.spend + c
    state.z = state.z + c
    state.value = state.value + y * v
    state.utility = state.utility + (y * v - c)
    state.won.append(i)
    if state.tau is None and exhausted(state.spend, level):
        state.tau = (rows.timestamp[i] % DAY) / DAY


def pid_update(state: State, cumulative: float, budget: float, pacer: Pacer, low: float) -> None:
    e = cumulative - state.spend / budget
    state.integral = state.integral + e
    u = (pacer.k_p * e + pacer.k_i * state.integral) + pacer.k_d * (e - state.e_prev)
    state.phi = min(max(u, low), 0.0)
    state.e_prev = e


def dual_update(state: State, share: float, budget: float, pacer: Pacer, high: float) -> None:
    state.mu = min(max(state.mu - pacer.epsilon * (share - state.z / budget), 0.0), high)


def end_of_slice(state: State, run: Run, share: float, cumulative: float, budget: float) -> None:
    if run.pacer.name == PID:
        pid_update(state, cumulative, budget, run.pacer, run.phi_low)
    elif run.pacer.name == DUAL:
        dual_update(state, share, budget, run.pacer, run.mu_high)
    state.z = 0.0


def replay_slices(
    by_slice: Sequence[Sequence[int]],
    state: State,
    play: Callable[[int], None],
    update: Callable[[int], None],
) -> tuple[list[float], list[float]]:
    """Each slice in turn: `phi` and `mu` at its start, its rows, then the update at its end,
    whether or not it held rows (METHODS 10)."""
    phi, mu = [], []
    for h, rows in enumerate(by_slice):
        phi.append(state.phi)
        mu.append(state.mu)
        for i in rows:
            play(i)
        update(h)
    return phi, mu


def replay_campaign_day(
    day: int,
    campaign: int,
    indices: list[int],
    logged: float,
    rows: Rows,
    scores: Sequence[float],
    mean: float,
    plan: Plan,
    run: Run,
) -> CampaignDay:
    budget = run.r * logged
    level = exhaustion_level(budget)
    w, W = plan.shares(campaign)
    state = State(remaining=budget)
    by_slice: list[list[int]] = [[] for _ in range(run.slices)]
    for i in replay_order(indices, rows.timestamp):
        by_slice[slice_of(rows.timestamp[i], run.slices)].append(i)

    def play(i: int) -> None:
        play_row(state, i, rows, scores[i], mean, run, level)

    def update(h: int) -> None:
        end_of_slice(state, run, w[h], W[h], budget)

    phi, mu = replay_slices(by_slice, state, play, update)
    pid, dual = run.pacer.name == PID, run.pacer.name == DUAL
    return CampaignDay(
        day=day,
        campaign=campaign,
        rows=len(indices),
        budget=budget,
        wins=len(state.won),
        won_rows=state.won,
        utility=state.utility,
        value=state.value,
        spend=state.spend,
        tau=1.0 if state.tau is None else state.tau,
        binding=is_binding(state.unbudgeted, budget),
        phi=phi if pid else None,
        multiplier=[math.exp(x) for x in phi] if pid else None,
        mu=mu if dual else None,
    )


def replay(rows: Rows, scores: Sequence[float], plan: Plan, run: Run) -> list[CampaignDay]:
    """Every campaign-day in scope, in (day, campaign) order (METHODS 9; D051)."""
    if run.slices not in SLICES or run.pacer.name not in PACERS:
        raise ValueError(f"{run.slices} slices, pacer {run.pacer.name!r}")
    if len(plan.default_w) != run.slices:
        raise ValueError(f"the plan has {len(plan.default_w)} slices; the run {run.slices}")
    mean = day_means(rows, scores)
    return [
        replay_campaign_day(day, campaign, indices, spend, rows, scores, mean[day], plan, run)
        for day, campaign, indices, spend in campaign_days(rows, run.min_rows)
    ]


def totals(results: Sequence[CampaignDay]) -> dict[str, Any]:
    """Sums over the campaign-days in the order given, (day, campaign) (D051)."""
    found: dict[str, Any] = {
        "campaign_days": len(results),
        "binding": sum(cd.binding for cd in results),
        "wins": sum(cd.wins for cd in results),
    }
    for name in ("utility", "value", "spend"):
        total = 0.0
        for cd in results:
            total = total + getattr(cd, name)
        found[name] = total
    return found


def won_sha256(won: Sequence[int]) -> bytes:
    """SHA-256 of the won rows' positions in the rows table, int64 little-endian, in replay
    order (D053)."""
    return hashlib.sha256(np.asarray(won, dtype="<i8").tobytes()).digest()


def replay_schema(pacer: str) -> tables.Schema:
    """D057's replay table; `phi` and `multiplier` for `pid`, `mu` for `dual`."""
    per_slice: tuple[tables.Dim, ...] = ("m", "S")
    extra = {
        NONE: (),
        PID: (("phi", "float64", per_slice), ("multiplier", "float64", per_slice)),
        DUAL: (("mu", "float64", per_slice),),
    }[pacer]
    return (
        *((name, "int64", ("m",)) for name in ("day", "campaign", "rows", "wins")),
        *((name, "float64", ("m",)) for name in ("budget", "utility", "value", "spend", "tau")),
        ("binding", "uint8", ("m",)),
        ("won_sha256", "uint8", ("m", 32)),
        *extra,
    )


def write_replay(
    directory: Path, results: Sequence[CampaignDay], run: Run, meta: dict[str, Any]
) -> str:
    m = len(results)
    values: dict[str, npt.NDArray[Any]] = {
        **{
            name: np.array([getattr(cd, name) for cd in results], dtype=np.int64)
            for name in ("day", "campaign", "rows", "wins")
        },
        **{
            name: np.array([getattr(cd, name) for cd in results], dtype=np.float64)
            for name in ("budget", "utility", "value", "spend", "tau")
        },
        "binding": np.array([cd.binding for cd in results], dtype=np.uint8),
        "won_sha256": np.frombuffer(
            b"".join(won_sha256(cd.won_rows) for cd in results), dtype=np.uint8
        ).reshape(m, 32),
    }
    for name in ("phi", "multiplier", "mu"):
        per_slice = [getattr(cd, name) for cd in results]
        if all(v is not None for v in per_slice):
            values[name] = np.array(per_slice, dtype=np.float64).reshape(m, run.slices)
    schema = replay_schema(run.pacer.name)
    return tables.write_table(directory, "replay", [(n, values[n]) for n, _, _ in schema], meta)


# Inputs of a replay from their tables.


def pacer_of(config: dict[str, Any], name: str, index: int) -> Pacer:
    if name == NONE:
        if index != 0:
            raise ValueError(f"none has one configuration, index 0; got {index}")
        return Pacer(NONE)
    entry = config[name][index]
    if entry["index"] != index:
        raise ValueError(f"{name} entry {index} has index {entry['index']}")
    if name == PID:
        return Pacer(PID, index, k_p=entry["k_p"], k_i=entry["k_i"], k_d=entry["k_d"])
    return Pacer(DUAL, index, epsilon=entry["epsilon"])


def graph_patterns(model: str, seed: int | None) -> list[str]:
    """The float32 graphs a model bids with, as patterns of their file names (D051, D055): LR's
    selected trial; ESMM's fit of `seed`; PROD's CTR-DeepFM, then CVR-DeepFM, fits of `seed`."""
    if model == train.LR:
        return [r"trial-lr-\d+\.onnx"]
    kinds = (train.CTR, train.CVR) if model == PROD else (train.ESMM,)
    return [rf"final-{kind}-\d+-seed{seed}\.onnx" for kind in kinds]


def score_table(directory: Path, rows: tables.Table, graph: str) -> tables.Table:
    """A scores table of the rows table `rows` and of a graph whose file name matches `graph`,
    every output float32 `[n]` (D057)."""
    header, _ = tables.read_header(directory)
    schema = [(c["name"], "float32", ("n",)) for c in header["columns"]]
    table = tables.read_table(directory, "scores", schema)
    if table.meta.get("rows") != rows.sha256:
        raise tables.TableRefused(
            f"{directory}: scored from rows table {table.meta.get('rows')}; expected {rows.sha256}"
        )
    if not re.fullmatch(graph, str(table.meta.get("graph"))):
        raise tables.TableRefused(
            f"{directory}: scores of graph {table.meta.get('graph')!r}; expected {graph}"
        )
    n, found = rows.columns["timestamp"].shape[0], table.columns[schema[0][0]].shape[0]
    if found != n:
        raise tables.TableRefused(f"{directory}: {found} rows; the rows table has {n}")
    return table


def model_scores(
    model: str, seed: int | None, directories: Sequence[Path], rows: tables.Table
) -> tuple[list[float], list[str]]:
    """The float32 score each row bids with, as float64 (D051): LR's `p`, ESMM's `pctcvr`, or
    PROD's float32 product of CTR-DeepFM's and CVR-DeepFM's `p`, taken after scoring. Each table
    must be scored from `rows` with the model's graph of `seed`."""
    patterns = graph_patterns(model, seed)
    if len(directories) != len(patterns):
        raise ValueError(f"{model} needs {len(patterns)} score tables; got {len(directories)}")
    found = [score_table(d, rows, g) for d, g in zip(directories, patterns, strict=True)]
    outputs = [t.columns[BID_OUTPUT[model]] for t in found]
    p: Float32Array = outputs[0]
    if model == PROD:
        p = np.multiply(outputs[0], outputs[1], dtype=np.float32)
    return p.astype(np.float64).tolist(), [t.sha256 for t in found]


def check_plan_days(rows: tables.Table, plan: tables.Table) -> None:
    """METHODS 10: rows of validation days replay on the plan of days 0 to 18, rows of test days
    on the plan of days 0 to 21; the plan's meta names its days and its slices."""
    days = rows.meta.get("days") or [-1]
    expected = [list(p) for p, served in REPLAYED_DAYS.items() if set(days) <= set(served)]
    found = [plan.meta.get("plan_days"), plan.meta.get("slices")]
    width = plan.columns["w"].shape[1]
    if not expected or found != [expected[0], width]:
        raise tables.TableRefused(
            f"rows of days {rows.meta.get('days')} with a plan of days {found[0]} and "
            f"{found[1]} slices in its meta, {width} in its columns; expected plan days "
            f"{expected[0] if expected else 'none'}"
        )


def replay_name(model: str, seed: int | None, run: Run) -> str:
    seed_part = "" if seed is None else f"-seed{seed}"
    pacer = run.pacer
    return f"replay-{model}{seed_part}-r{run.r}-{pacer.name}-{pacer.index}-s{run.slices}-python"


def replay_reference(
    rows_dir: Path,
    score_dirs: Sequence[Path],
    model: str,
    seed: int | None,
    plan_dir: Path,
    config_path: Path,
    pacer: str,
    indices: Sequence[int],
    r: float,
    out_dir: Path,
) -> list[dict[str, Any]]:
    """The `replay-ref` command: versions checked before any table is read; one replay table per
    configuration in `out_dir`, totals in its meta. Returns the metas."""
    versions = check_versions()
    if model not in MODELS or r not in R_VALUES:
        raise ValueError(f"model {model!r}, r {r}; expected one of {MODELS} and {R_VALUES}")
    if (seed is None) != (model == train.LR):
        raise ValueError(f"{model} with seed {seed}: LR has no seed, the networks have one")
    config, config_sha256 = load_config(config_path)
    rows_table = tables.read_table(rows_dir, "rows", tables.ROWS)
    rows = rows_from(rows_table)
    scores, scores_sha256 = model_scores(model, seed, score_dirs, rows_table)
    plan_table = tables.read_table(plan_dir, "plan", PLAN_SCHEMA)
    check_plan_days(rows_table, plan_table)
    plan = plan_from(plan_table)
    slices = len(plan.default_w)
    metas = []
    for index in indices:
        run = Run(
            pacer_of(config, pacer, index),
            r,
            slices,
            config["y_bar"],
            config["phi_low"],
            config["mu_high"],
        )
        results = replay(rows, scores, plan, run)
        meta = {
            "model": model,
            "seed": seed,
            "r": r,
            "pacer": pacer,
            "index": index,
            "slices": slices,
            "replayer": "python",
            "rows_sha256": rows_table.sha256,
            "scores_sha256": scores_sha256,
            "plan_sha256": plan_table.sha256,
            "config_sha256": config_sha256,
            "totals": totals(results),
            "versions": versions,
        }
        write_replay(out_dir / replay_name(model, seed, run), results, run, meta)
        metas.append(meta)
    return metas


# The rows table (D057).


def rows_meta(timestamp: IntArray, sources: dict[str, Any]) -> dict[str, Any]:
    """Days, each day's first row and number of rows, and whether `timestamp` never decreases."""
    day = timestamp // DAY
    days = sorted(set(day.tolist()))
    return {
        "days": days,
        "day_rows": [
            {"day": d, "first_row": int(np.argmax(day == d)), "rows": int((day == d).sum())}
            for d in days
        ],
        "timestamp_non_decreasing": bool((np.diff(timestamp) >= 0).all()),
        **sources,
    }


def write_rows(
    directory: Path,
    x: npt.NDArray[np.integer[Any]],
    timestamp: IntArray,
    campaign: IntArray,
    cost: FloatArray,
    cpo: FloatArray,
    y: npt.NDArray[np.int8],
    sources: dict[str, Any],
) -> str:
    """The rows table of D057 in the source's file order; returns its header's SHA-256."""
    n = timestamp.shape[0]
    shapes = {a.shape for a in (campaign, cost, cpo, y)}
    if x.shape != (n, len(FIELDS)) or shapes != {(n,)}:
        raise ValueError(f"x {x.shape} and columns {shapes}; expected ({n}, 11) and ({n},)")
    columns: list[tuple[str, npt.NDArray[Any]]] = [
        ("x", x.astype(np.int64)),
        ("timestamp", timestamp.astype(np.int64)),
        ("campaign", campaign.astype(np.int64)),
        ("cost", cost.astype(np.float64)),
        ("cpo", cpo.astype(np.float64)),
        ("y", y.astype(np.int8)),
    ]
    return tables.write_table(directory, "rows", columns, rows_meta(timestamp, sources))


def validation_rows(
    data_dir: Path, checks_path: Path, vocabulary_path: Path, arrays_dir: Path, out: Path
) -> dict[str, Any]:
    """The `rows` command: the rows of validation days 19 to 21 in file order, `x` and `y` from
    the encoded arrays. Versions, the file of days 0 to 21 and the arrays are checked before any
    row is read; the table is written only after the known answers hold: the arrays' days equal
    the file's, `y` equals `click x lc` from the file, and rows, clicks and `y` per day equal
    `records/vocabulary.json`'s `day_counts`. Returns the table's meta."""
    versions = check_versions()
    checks = json.loads(checks_path.read_text(encoding="utf-8"))
    vocabulary = json.loads(vocabulary_path.read_text(encoding="utf-8"))
    dev_path = data_dir / DEV_FILE
    sources: dict[str, Any] = {"source_sha256": checked_file(dev_path, checks["files"][DEV_FILE])}
    for name in ("x.npy", "day.npy", "y.npy"):
        sources[f"{name[:-4]}_sha256"] = checked_file(arrays_dir / name, vocabulary["files"][name])
    first, last = VALIDATION_DAYS
    day_all = np.load(arrays_dir / "day.npy")
    selected = (day_all >= first) & (day_all <= last)
    days = Days([dev_path])
    timestamp = days.column("timestamp", first, last)
    click = days.column("click", first, last)
    lc = last_click(
        *(days.column(c, first, last) for c in ("attribution", "click_pos", "click_nb"))
    )
    y = np.load(arrays_dir / "y.npy")[selected]
    wrong = []
    if not np.array_equal(timestamp // DAY, day_all[selected]):
        wrong.append("the arrays' days differ from the file's")
    elif not np.array_equal(y, click * lc):
        wrong.append("y.npy differs from click x lc of the file")
    expected = {d["day"]: d for d in vocabulary["day_counts"]}
    day = timestamp // DAY
    for d in range(first, last + 1):
        found = {"rows": int((day == d).sum()), "clicks": int(click[day == d].sum())}
        found["y"] = int(y[day == d].sum())
        wrong += [
            f"day {d} {k}: {v}, recorded {expected[d][k]}"
            for k, v in found.items()
            if v != expected[d][k]
        ]
    if wrong:
        raise CountsMismatch("; ".join(wrong))
    x = np.load(arrays_dir / "x.npy", mmap_mode="r")[selected]
    campaign, cost, cpo = (days.column(c, first, last) for c in ("campaign", "cost", "cpo"))
    write_rows(out, x, timestamp, campaign, cost, cpo, y, {**sources, "versions": versions})
    header, _ = tables.read_header(out)
    meta: dict[str, Any] = header["meta"]
    return meta


# The plan command (D052) and the scope of the validation days (METHODS 9).


def scope_counts(rows: Rows, planned: set[int]) -> dict[str, Any]:
    """Per day: campaign-days, those in scope, those out by rows and by spend, and the
    campaign-days in scope whose campaign has no plan spend."""
    per_day: dict[int, dict[str, int]] = {}
    for (day, campaign), indices in sorted(group_campaign_days(rows).items()):
        counts = per_day.setdefault(
            day,
            {"campaign_days": 0, "in_scope": 0, "fewer_rows": 0, "no_spend": 0, "default_plan": 0},
        )
        spend = logged_spend(indices, rows.cost)
        counts["campaign_days"] += 1
        if in_scope(len(indices), spend, MIN_ROWS):
            counts["in_scope"] += 1
            counts["default_plan"] += campaign not in planned
        elif len(indices) < MIN_ROWS:
            counts["fewer_rows"] += 1
        else:
            counts["no_spend"] += 1
    return {"min_rows": MIN_ROWS, "days": [{"day": d, **c} for d, c in per_day.items()]}


def plans(
    data_dir: Path,
    checks_path: Path,
    rows_dir: Path,
    out_dir: Path,
    record_path: Path,
    commit: str,
) -> dict[str, Any]:
    """The `plan` command: the four plan tables of D052 in `out_dir` and, in the record, their
    SHA-256, campaign counts and the scope of the validation rows table."""
    versions = check_versions()
    checks = json.loads(checks_path.read_text(encoding="utf-8"))
    dev_path = data_dir / DEV_FILE
    sha256 = checked_file(dev_path, checks["files"][DEV_FILE])
    rows_table = tables.read_table(rows_dir, "rows", tables.ROWS)
    days = Days([dev_path])
    first, last = PLAN_DAYS[0][0], max(d for _, d in PLAN_DAYS)
    timestamp = days.column("timestamp", first, last)
    campaign = days.column("campaign", first, last)
    cost = days.column("cost", first, last)
    day = timestamp // DAY
    entries = []
    validation_plan: set[int] = set()
    for plan_days in PLAN_DAYS:
        keep = (day >= plan_days[0]) & (day <= plan_days[1])
        seen = np.unique(campaign[keep]).size
        for slices in SLICES:
            plan = plan_shares(timestamp[keep], campaign[keep], cost[keep], slices)
            name = plan_name(plan_days, slices)
            meta = {"plan_days": list(plan_days), "slices": slices, "source_sha256": sha256}
            entries.append(
                {
                    "plan_days": list(plan_days),
                    "slices": slices,
                    "table": name,
                    "header_sha256": write_plan(out_dir / name, plan, meta),
                    "campaigns": int(plan.campaign.size),
                    "campaigns_without_plan_spend": seen - int(plan.campaign.size),
                }
            )
            if plan_days == PLAN_DAYS[0]:
                validation_plan = set(plan.campaign.tolist())
    record = {
        "file": DEV_FILE,
        "sha256": sha256,
        "rows_table_sha256": rows_table.sha256,
        "plans": entries,
        "validation_scope": scope_counts(rows_from(rows_table), validation_plan),
        "versions": versions,
        "commit": commit,
        "utc": utc_now(),
    }
    write_json(record_path, record)
    return record


# Selection of the pacers from the committed tuning records (D054).

TRIAL_KEYS = (
    "model",
    "seed",
    "r",
    "pacer",
    "index",
    "slices",
    "campaign_days",
    "binding",
    "wins",
    "utility",
    "value",
    "spend",
    "rows_sha256",
    "scores_sha256",
    "plan_sha256",
    "config_sha256",
    "replay_sha256",
    "versions",
    "commit",
)


def expected_trials() -> list[tuple[str, float, str, int]]:
    """(model, r, pacer, index) of every line D054 asks for: `none` as index 0 and the 48."""
    configurations = [(NONE, 0)] + [(p, i) for p in (PID, DUAL) for i in range(DUAL_STEPS)]
    return [(m, r, p, i) for m in MODELS for r in R_VALUES for p, i in configurations]


def checked_trials(
    repo: Path, config_sha256: str
) -> tuple[dict[tuple[str, float, str, int], float], dict[str, Any]]:
    """Total utility of each tuning line, after the file holds exactly D054's lines at seed 0
    (LR without a seed), 24 slices and this configuration file, every line on one rows table and
    one plan table, and each model's lines on one list of score tables; and those inputs."""
    lines = train.read_lines(repo / PACING_TRIALS)
    found: dict[tuple[str, float, str, int], float] = {}
    tables_used: dict[str, set[str]] = {"rows_sha256": set(), "plan_sha256": set()}
    scores: dict[str, set[tuple[str, ...]]] = {}
    for line in lines:
        missing = [k for k in TRIAL_KEYS if k not in line]
        if missing:
            raise SelectionRefused(f"{PACING_TRIALS}: a line without {missing}")
        key = (line["model"], line["r"], line["pacer"], line["index"])
        seed = None if line["model"] == train.LR else 0
        if key in found or line["seed"] != seed or line["slices"] != SLICES[0]:
            raise SelectionRefused(
                f"{PACING_TRIALS}: {key} repeated, or seed {line['seed']}, slices {line['slices']}"
            )
        if line["config_sha256"] != config_sha256:
            raise SelectionRefused(f"{PACING_TRIALS}: {key} used another configuration file")
        found[key] = float(line["utility"])
        for k, used in tables_used.items():
            used.add(line[k])
        scores.setdefault(line["model"], set()).add(tuple(line["scores_sha256"]))
    expected = set(expected_trials())
    if set(found) != expected:
        absent, extra = expected - set(found), set(found) - expected
        raise SelectionRefused(f"{PACING_TRIALS}: missing {absent}; not expected {extra}")
    mixed = [k for k, v in tables_used.items() if len(v) != 1]
    mixed += [f"scores_sha256 of {m}" for m, v in scores.items() if len(v) != 1]
    if mixed:
        raise SelectionRefused(f"{PACING_TRIALS}: the lines differ in {mixed}")
    inputs: dict[str, Any] = {k: next(iter(v)) for k, v in tables_used.items()}
    inputs["scores_sha256"] = {m: list(next(iter(scores[m]))) for m in MODELS}
    return found, inputs


def select_pacers(repo: Path) -> dict[str, Any]:
    """D054: per model and `r`, the `pid` and the `dual` configuration with the largest total
    utility, ties to the smaller index. Reads only the committed records and the configuration
    file; writes `records/pacing.json`."""
    records_commit = check_committed(repo, [PACING_TRIALS, CONFIG])
    config, config_sha256 = load_config(repo / CONFIG)
    utility, inputs = checked_trials(repo, config_sha256)
    selected: dict[str, Any] = {}
    for model in MODELS:
        selected[model] = {}
        for r in R_VALUES:
            chosen: dict[str, Any] = {"none": {"utility": utility[(model, r, NONE, 0)]}}
            for pacer in (PID, DUAL):
                index = min(range(DUAL_STEPS), key=lambda i: (-utility[(model, r, pacer, i)], i))
                chosen[pacer] = {
                    **config[pacer][index],
                    "utility": utility[(model, r, pacer, index)],
                }
            selected[model][str(r)] = chosen
    record = {
        "records_commit": records_commit,
        "trials_sha256": sha256_file(repo / PACING_TRIALS),
        "config_sha256": config_sha256,
        **inputs,
        "selected": selected,
        "utc": utc_now(),
    }
    write_json(repo / PACING, record)
    return record
