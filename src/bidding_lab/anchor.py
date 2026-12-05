"""The anchor: LCB and AB on the notebook's rolling windows, their utilities and the statistics of
PREREGISTRATION 7 (METHODS 5.1, 8 and 12; decisions D024 to D029).

`dev` is step R3: test day 21 trained on days 0 to 20, from the file of days 0 to 21 only. The read
command (`reads.py`) runs step R4 on test days 22 to 28 through `read_runs`. This module opens only
the files it is given and never names the test file.

Each hash size runs in a process of its own under a memory guard (PREREGISTRATION S8): 3 GiB at
2^18, 6 GiB at 2^24. Results hold aggregates only: sums, counts, intervals, fit fields.
"""

import json
import math
import multiprocessing
import os
import tempfile
import threading
import time
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sp
from scipy.optimize import fmin_l_bfgs_b
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from bidding_lab.attribution import (
    LAMBDA_DAYS,
    LambdaFit,
    RootFit,
    attr_nllh_exact_grad,
    attribution_weights,
    bid_factor,
    fit_lambda,
    lambda_rows,
    mle_fit,
)
from bidding_lab.checks import DEV_FILE, SCHEMA
from bidding_lab.counts import SECONDS_PER_DAY, IntArray, last_click
from bidding_lab.data import ChecksumMismatch, sha256_file
from bidding_lab.hashing import hash_fields
from bidding_lab.utility import (
    FloatArray,
    empirical_utility,
    expected_utility,
    row_order_sum,
    won,
)
from bidding_lab.versions import check_versions

# The notebook's full run (cell 34): 21 training days before each test day, 2^18 columns.
WINDOW_DAYS = 21
TEST_DAYS = tuple(range(22, 29))
DEV_TEST_DAY = 21
REGISTERED_BITS = 18
SECONDARY_BITS = 24
GIB = 1 << 30
MEMORY_LIMITS = {REGISTERED_BITS: 3 * GIB, SECONDARY_BITS: 6 * GIB}

BETA = 1000.0
BETAS = {"1000": BETA, "inf": math.inf}
BIDDERS = ("LCB", "AB")
# U_A: normalised weights; U_A*: the same without the division; U_LC: lc (METHODS 8).
UTILITIES = ("U_A", "U_A*", "U_LC")
Series = tuple[str, str, str]
SERIES: tuple[Series, ...] = tuple((b, u, k) for b in BIDDERS for u in UTILITIES for k in BETAS)

# METHODS 12: row replicates (purpose 8) and campaign replicates (purpose 7).
SEED = 20261203
ROW_PURPOSE = 8
CAMPAIGN_PURPOSE = 7
REPLICATES = 2_000
ALPHA = 0.05

# PREREGISTRATION 7 and the paper's Tables 1 and 2 (pages 11 and 12).
R_A_PAPER = 0.1232
R_LC_PAPER = -0.1415
T_A = 0.030
LAMBDA_PAPER = 6.25e-6
LAMBDA_FLAG = 0.01
TABLE_2: dict[str, Any] = {
    "win_rate": {"LCB": 0.94, "AB": 0.89},
    "U_A": {"1000": {"LCB": 1679, "AB": 1886}, "inf": {"LCB": 3383, "AB": 3549}},
    "U_A*": {"1000": {"LCB": 2852, "AB": 3396}, "inf": {"LCB": 5105, "AB": 5408}},
    "U_A_half_width_1000": {"LCB": 31, "AB": 39},
}

# Variants of PREREGISTRATION 7's causes, declared before the read entry (D027). Computed at
# 2^18 on the same files and rows as the registered anchor, reported beside it, never labelled.
VARIANTS = {
    "solver_0_19": (
        "both bidders fitted by scikit-learn 0.19's lbfgs rule: the sum of the log loss plus "
        "||w||^2 / (2 C), fmin_l_bfgs_b with pgtol 1e-4, factr 1e7, maxls 20, at most 100 "
        "iterations; registered lambda"
    ),
    "lambda_mle": (
        "every bid factor (AB's bids, the U_A and U_A* weights) at the maximum-likelihood "
        "lambda instead of the registered one; registered fits"
    ),
}
# scikit-learn 0.19.2's LogisticRegression(solver="lbfgs") defaults: C 1, tol 1e-4 as pgtol,
# max_iter 100; scipy's fmin_l_bfgs_b defaults for the rest.
C = 1.0
SOLVER_0_19: dict[str, float] = {"m": 10, "factr": 1e7, "pgtol": 1e-4, "maxls": 20, "maxiter": 100}

EXIT_OVER_MEMORY = 3
COMPLETE = "complete"
OVER_LIMIT = "over memory limit"
GUARD_SECONDS = 0.2
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
DEFAULT_THREADS = 4

DayArray = npt.NDArray[np.int16]
BoolArray = npt.NDArray[np.bool_]


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


# Reading the Parquet files of R2.


class Days:
    """Rows of R2's Parquet files in file order, selected by day (METHODS 1).

    Only the row groups that hold a selected row are read, one column at a time.
    """

    def __init__(self, paths: Sequence[Path]) -> None:
        self.paths = tuple(paths)
        self._files = [pq.ParquetFile(p) for p in self.paths]
        self._days: list[DayArray] = []
        self._offsets: list[IntArray] = []
        for path, f in zip(self.paths, self._files, strict=True):
            if not f.schema_arrow.equals(SCHEMA):
                raise ValueError(f"{path}: schema differs from the one R2 writes")
            timestamp = f.read(columns=["timestamp"]).column(0).to_numpy()
            self._days.append((timestamp // SECONDS_PER_DAY).astype(np.int16))
            sizes = [f.metadata.row_group(i).num_rows for i in range(f.metadata.num_row_groups)]
            self._offsets.append(np.concatenate([[0], np.cumsum(sizes, dtype=np.int64)]))
        present = [d for d in self._days if d.size]
        if not present:
            raise ValueError("no rows")
        self.first = int(min(d.min() for d in present))
        self.last = int(max(d.max() for d in present))

    def count(self, first: int, last: int) -> int:
        return sum(int(((d >= first) & (d <= last)).sum()) for d in self._days)

    def column(self, name: str, first: int, last: int) -> npt.NDArray[Any]:
        """Values of column `name` on the rows of days `first` to `last`, in file order."""
        parts = []
        for f, day, offsets in zip(self._files, self._days, self._offsets, strict=True):
            selected = (day >= first) & (day <= last)
            if not selected.any():
                continue
            groups = [
                i for i in range(offsets.size - 1) if selected[offsets[i] : offsets[i + 1]].any()
            ]
            values = f.read_row_groups(groups, columns=[name]).column(0).to_numpy()
            mask = np.concatenate([selected[offsets[i] : offsets[i + 1]] for i in groups])
            parts.append(values[mask])
        if not parts:
            return np.empty(0, dtype=SCHEMA.field(name).type.to_pandas_dtype())
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def days_of(self, first: int, last: int) -> DayArray:
        parts = [d[(d >= first) & (d <= last)] for d in self._days]
        return np.concatenate(parts)


# lambda (METHODS 5.1; D026).


@dataclass(frozen=True)
class Lambdas:
    rows: int
    not_positive: int
    fit_rows: int
    registered: LambdaFit
    exact_call: LambdaFit
    root: RootFit | None
    mle_error: str | None

    @property
    def mle(self) -> float | None:
        return self.root.lam if self.root is not None else None


def fit_lambdas(days: Days) -> Lambdas:
    """lambda on days 1 to 20: the notebook's call with its gradient function (registered), the
    same call with the exact derivative, and the root of the exact derivative (D026)."""
    first, last = LAMBDA_DAYS.start, LAMBDA_DAYS.stop - 1
    click_pos = days.column("click_pos", first, last)
    click_nb = days.column("click_nb", first, last)
    keep = click_pos == click_nb - 1

    def kept(name: str) -> IntArray:
        values: IntArray = days.column(name, first, last)[keep]
        return values

    rows = lambda_rows(
        kept("timestamp"),
        click_pos[keep],
        click_nb[keep],
        kept("conversion"),
        kept("conversion_timestamp"),
        kept("attribution"),
    )
    root: RootFit | None = None
    error: str | None = None
    try:
        root = mle_fit(rows.x, rows.a)
    except ValueError as e:
        error = str(e)
    return Lambdas(
        rows=rows.rows,
        not_positive=rows.not_positive,
        fit_rows=int(rows.x.size),
        registered=fit_lambda(rows.x, rows.a),
        exact_call=fit_lambda(rows.x, rows.a, jac=attr_nllh_exact_grad),
        root=root,
        mle_error=error,
    )


def _fit_record(fit: LambdaFit) -> dict[str, Any]:
    return {
        "lambda": fit.lam,
        "nit": fit.nit,
        "nfev": fit.nfev,
        "status": fit.status,
        "message": fit.message,
        "evaluated": list(fit.evaluated),
    }


def lambda_flag(lam: float) -> bool:
    """PREREGISTRATION 7: flagged when lambda differs from 6.25e-6 by more than 1%, relative."""
    return abs(lam - LAMBDA_PAPER) / LAMBDA_PAPER > LAMBDA_FLAG


def lambda_record(lambdas: Lambdas) -> dict[str, Any]:
    lam = lambdas.registered.lam
    found = lambdas.root
    root: dict[str, Any] = (
        {
            "lambda": found.lam,
            "iterations": found.iterations,
            "function_calls": found.function_calls,
            "converged": found.converged,
            "flag": found.flag,
        }
        if found is not None
        else {"error": lambdas.mle_error}
    )
    return {
        "days": [LAMBDA_DAYS.start, LAMBDA_DAYS.stop - 1],
        "rows": lambdas.rows,
        "delay_not_positive": lambdas.not_positive,
        "fit_rows": lambdas.fit_rows,
        "registered": _fit_record(lambdas.registered),
        "exact_derivative_same_call": _fit_record(lambdas.exact_call),
        "exact_derivative_root": root,
        "paper": LAMBDA_PAPER,
        "relative_difference": abs(lam - LAMBDA_PAPER) / LAMBDA_PAPER,
        "flag": lambda_flag(lam),
    }


# Attribution weights of U_A over every row of the files (D025).


@dataclass(frozen=True)
class Attributed:
    """Rows with `attribution = 1` of every day of the files, in file order."""

    day: DayArray
    conversion_id: IntArray
    time_since_last_click: FloatArray

    def weights(self, lam: float) -> FloatArray:
        """Cell 18 with `normalize=True`: each row's bf over the sum of bf over its conversion."""
        ones: IntArray = np.ones(self.day.size, dtype=np.int64)
        bf = bid_factor(self.time_since_last_click, lam)
        return attribution_weights(self.conversion_id, ones, bf, normalize=True)


def attributed_rows(days: Days) -> Attributed:
    first, last = days.first, days.last
    attributed = days.column("attribution", first, last) == 1
    return Attributed(
        day=days.days_of(first, last)[attributed],
        conversion_id=days.column("conversion_id", first, last)[attributed],
        time_since_last_click=days.column("time_since_last_click", first, last)[attributed],
    )


def day_weights(
    attributed: Attributed, weights: FloatArray, day: int, attribution: IntArray
) -> FloatArray:
    """The normalised weights of one day's rows: those of its attributed rows, 0 elsewhere."""
    of_day = weights[attributed.day == day]
    rows = attribution == 1
    if of_day.size != int(rows.sum()):
        raise ValueError(f"day {day}: {of_day.size} attributed rows, expected {int(rows.sum())}")
    w = np.zeros(attribution.size, dtype=np.float64)
    w[rows] = of_day
    return w


def normaliser_counts(
    attributed: Attributed, days: tuple[int, int], test_days: Sequence[int]
) -> dict[str, Any]:
    """The days the normaliser sums over, and how many attributed conversions of the test days
    have attributed rows on earlier days (D025)."""
    first = min(test_days)
    test_ids = np.unique(attributed.conversion_id[np.isin(attributed.day, test_days)])
    earlier = np.unique(attributed.conversion_id[attributed.day < first])
    return {
        "days": list(days),
        "attributed_rows": int(attributed.day.size),
        "test_day_attributed_conversions": int(test_ids.size),
        "earlier_days": [days[0], first - 1],
        "with_attributed_rows_on_earlier_days": int(np.isin(test_ids, earlier).sum()),
    }


# Bidders (METHODS 5.1).


def registered_model() -> LogisticRegression:
    """scikit-learn's L-BFGS logistic regression at its defaults (METHODS 5.1)."""
    return LogisticRegression(solver="lbfgs")


Predictor = Callable[[sp.csr_matrix], FloatArray]


def fit_registered(x: sp.csr_matrix, y: npt.NDArray[np.int8]) -> tuple[Predictor, dict[str, Any]]:
    """Fit one bidder; return its prediction function, float64 as the notebook's (D029), and
    its fit fields."""
    model = registered_model()
    start = time.monotonic()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x, y)
    seconds = time.monotonic() - start

    def predict(x_test: sp.csr_matrix) -> FloatArray:
        p: FloatArray = np.ascontiguousarray(model.predict_proba(x_test)[:, 1], dtype=np.float64)
        return p

    return predict, {
        "n_iter": int(model.n_iter_[0]),
        "seconds": round(seconds, 2),
        "warnings": sorted({str(w.message) for w in caught}),
    }


def log_logistic(z: FloatArray) -> FloatArray:
    """log(1 / (1 + exp(-z))), without overflow."""
    result: FloatArray = -np.logaddexp(0.0, -z)
    return result


def loss_0_19(
    w: FloatArray, x: sp.csr_matrix, signs: FloatArray, alpha: float
) -> tuple[float, FloatArray]:
    """scikit-learn 0.19's `_logistic_loss_and_grad`: the summed log loss plus
    `alpha ||coef||^2 / 2`, intercept last and not penalised, labels coded -1 and +1."""
    coef, intercept = w[:-1], w[-1]
    yz = signs * (x @ coef + intercept)
    loss = -float(np.sum(log_logistic(yz))) + 0.5 * alpha * float(coef @ coef)
    z0 = (expit(yz) - 1) * signs
    grad = np.empty_like(w)
    grad[:-1] = x.T @ z0 + alpha * coef
    grad[-1] = z0.sum()
    return loss, grad


def fit_0_19(x: sp.csr_matrix, y: npt.NDArray[np.int8]) -> tuple[Predictor, dict[str, Any]]:
    """The variant `solver_0_19` (D027): 0.19's `fmin_l_bfgs_b(func, w0, pgtol=tol,
    maxiter=max_iter)` from w = 0, with scipy's defaults m 10, factr 1e7, maxls 20."""
    signs = np.where(y == 1, 1.0, -1.0)
    start = time.monotonic()
    w, _, info = fmin_l_bfgs_b(
        loss_0_19, np.zeros(x.shape[1] + 1), args=(x, signs, 1.0 / C), **SOLVER_0_19
    )
    seconds = time.monotonic() - start

    def predict(x_test: sp.csr_matrix) -> FloatArray:
        p: FloatArray = expit(x_test @ w[:-1] + w[-1])
        return p

    return predict, {
        "nit": int(info["nit"]),
        "funcalls": int(info["funcalls"]),
        "warnflag": int(info["warnflag"]),
        "task": str(info["task"]),
        "seconds": round(seconds, 2),
    }


def calibrate(p: FloatArray, target: float) -> FloatArray:
    """Cell 27: `p x m / mean(p)`, the mean over the test day's rows added in row order."""
    scaled: FloatArray = p * (target / (row_order_sum(p) / p.size))
    return scaled


def calibrated_bids(
    raw: dict[str, FloatArray], t: FloatArray, lam: float, target: float
) -> dict[str, FloatArray]:
    """Cell 27: AB's prediction times the bid factor, then both calibrated to `target`."""
    return {
        "LCB": calibrate(raw["LCB"], target),
        "AB": calibrate(raw["AB"] * bid_factor(t, lam), target),
    }


def bidder_utilities(
    p: FloatArray, attributions: dict[str, FloatArray], v: FloatArray, c: FloatArray
) -> dict[tuple[str, str], FloatArray]:
    """Per-row utilities of one bidder's calibrated predictions, keyed (utility, beta)."""
    rows: dict[tuple[str, str], FloatArray] = {}
    for name, a in attributions.items():
        rows[(name, "1000")] = expected_utility(a, v, c, p, BETA)
        rows[(name, "inf")] = empirical_utility(a, v, c, p)
    return rows


class RowOrderTotal:
    """A sum continued across arrays in row order: equal to `row_order_sum` of their
    concatenation."""

    def __init__(self) -> None:
        self.value = 0.0

    def add(self, values: FloatArray) -> None:
        self.value = row_order_sum(np.concatenate(([self.value], values)))


# Statistics (METHODS 12; D028).


def percentile_interval(values: FloatArray) -> tuple[float, float]:
    """The notebook's bootstrap interval (cell 13): of B sorted values, those at positions
    `int(alpha / 2 B)` and `int((1 - alpha / 2) B)`, 50 and 1950 for B = 2,000."""
    s = np.sort(values)
    b = s.size
    return float(s[int((ALPHA / 2.0) * b)]), float(s[int((1 - ALPHA / 2.0) * b)])


def half_width(interval: tuple[float, float]) -> float:
    """Cell 29: half the width of the interval, the ± of Table 2."""
    return (interval[1] - interval[0]) / 2.0


def tolerance(h_lcb: float, h_ab: float, u_lcb: float) -> float:
    """`sqrt(h_LCB^2 + h_AB^2) / |U(LCB)|` (PREREGISTRATION 7): t_LC under U_LC, and the same
    construction under U_A, reported beside 0.030."""
    return math.sqrt(h_lcb**2 + h_ab**2) / abs(u_lcb)


def row_draws(n: int) -> Callable[[int], FloatArray]:
    """Replicate q's weights: how often each of the n rows is drawn by
    `default_rng([20261203, 8, q]).integers(0, n, n)`."""

    def weights(q: int) -> FloatArray:
        idx = np.random.default_rng([SEED, ROW_PURPOSE, q]).integers(0, n, n)
        return np.bincount(idx, minlength=n).astype(np.float64)

    return weights


def campaign_draws(campaign: IntArray) -> Callable[[int], FloatArray]:
    """Replicate q's weights: how often each row's campaign is drawn by
    `default_rng([20261203, 7, q]).integers(0, K, K)` over the K campaigns in sorted order."""
    _, index = np.unique(campaign, return_inverse=True)
    k = int(index.max()) + 1 if index.size else 0

    def weights(q: int) -> FloatArray:
        draws = np.random.default_rng([SEED, CAMPAIGN_PURPOSE, q]).integers(0, k, k)
        counts: FloatArray = np.bincount(draws, minlength=k).astype(np.float64)
        return counts[index]

    return weights


def replicate_sums(
    rows: FloatArray, weights: Callable[[int], FloatArray], replicates: int
) -> FloatArray:
    """Replicate sums of each row array `rows[j]`, one draw per replicate for every array, so
    LCB and AB are paired; each sum added in row order (D029)."""
    out = np.empty((replicates, rows.shape[0]), dtype=np.float64)
    for q in range(replicates):
        w = weights(q)
        for j in range(rows.shape[0]):
            out[q, j] = row_order_sum(w * rows[j])
    return out


def excludes_zero(interval: tuple[float, float]) -> bool:
    return interval[0] > 0 or interval[1] < 0


def rule_checks(
    r_a: float,
    r_a_interval: tuple[float, float],
    r_lc: float,
    r_lc_interval: tuple[float, float],
    t_lc: float,
    t_a: float = T_A,
) -> dict[str, bool]:
    """The conditions of PREREGISTRATION 7's rules."""
    return {
        "r_A_within_t_A": abs(r_a - R_A_PAPER) <= t_a,
        "r_LC_within_t_LC": abs(r_lc - R_LC_PAPER) <= t_lc,
        "r_A_positive": r_a > 0,
        "r_LC_negative": r_lc < 0,
        "r_A_interval_excludes_0": excludes_zero(r_a_interval),
        "r_LC_interval_excludes_0": excludes_zero(r_lc_interval),
    }


def anchor_label(
    r_a: float,
    r_a_interval: tuple[float, float],
    r_lc: float,
    r_lc_interval: tuple[float, float],
    t_lc: float,
    t_a: float = T_A,
) -> str:
    """PREREGISTRATION 7, rules in order: 1 "reproduced", 2 "direction reproduced",
    3 "not reproduced"."""
    c = rule_checks(r_a, r_a_interval, r_lc, r_lc_interval, t_lc, t_a)
    direction = (
        c["r_A_positive"]
        and c["r_LC_negative"]
        and c["r_A_interval_excludes_0"]
        and c["r_LC_interval_excludes_0"]
    )
    if direction and c["r_A_within_t_A"] and c["r_LC_within_t_LC"]:
        return "reproduced"
    if direction:
        return "direction reproduced"
    return "not reproduced"


def _relative(first: float, second: float) -> float:
    return first / second - 1 if second != 0 else math.nan


def intervals(replicates: FloatArray, totals: dict[Series, float]) -> dict[str, Any]:
    """Intervals and half-widths of every sum, and AB over LCB under each utility and beta."""
    index = {s: j for j, s in enumerate(SERIES)}
    sums: dict[str, Any] = {}
    for b, u, k in SERIES:
        interval = percentile_interval(replicates[:, index[(b, u, k)]])
        sums.setdefault(b, {}).setdefault(u, {})[k] = {
            "interval": list(interval),
            "half_width": half_width(interval),
        }
    relative: dict[str, Any] = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for u in UTILITIES:
            for k in BETAS:
                ab = replicates[:, index[("AB", u, k)]]
                lcb = replicates[:, index[("LCB", u, k)]]
                relative.setdefault(u, {})[k] = {
                    "value": _relative(totals[("AB", u, k)], totals[("LCB", u, k)]),
                    "interval": list(percentile_interval(ab / lcb - 1)),
                }
    return {"sums": sums, "AB_over_LCB": relative}


def statistics(
    replicates: FloatArray, totals: dict[Series, float], registered: bool
) -> dict[str, Any]:
    """r_A, r_LC, h_b, t_LC, the same construction under U_A, the rule conditions and, for the
    registered run, the label (PREREGISTRATION 7)."""
    found = intervals(replicates, totals)
    rel, sums = found["AB_over_LCB"], found["sums"]
    r_a, r_lc = rel["U_A"]["1000"], rel["U_LC"]["1000"]

    def h(bidder: str, utility: str) -> float:
        value: float = sums[bidder][utility]["1000"]["half_width"]
        return value

    t_lc = tolerance(h("LCB", "U_LC"), h("AB", "U_LC"), totals[("LCB", "U_LC", "1000")])
    t_a_own = tolerance(h("LCB", "U_A"), h("AB", "U_A"), totals[("LCB", "U_A", "1000")])
    args = (r_a["value"], tuple(r_a["interval"]), r_lc["value"], tuple(r_lc["interval"]), t_lc)
    result: dict[str, Any] = {
        "r_A": r_a,
        "r_LC": r_lc,
        "t_A": T_A,
        "t_LC": t_lc,
        "t_A_same_construction": t_a_own,
        "h_b": {b: {u: h(b, u) for u in ("U_A", "U_LC")} for b in BIDDERS},
        "rules": rule_checks(*args),
        **found,
    }
    if registered:
        result["label"] = anchor_label(*args)
    return result


# One run: every test day at one hash size.


@dataclass(frozen=True)
class AnchorJob:
    """One anchor run, picklable for its own process."""

    paths: tuple[str, ...]
    test_days: tuple[int, ...]
    bits: int
    lam: float
    lam_mle: float | None
    variants: bool
    registered: bool
    threads: int
    memory_limit: int
    replicates: int = REPLICATES


class Stage:
    """What the run is doing, for the memory guard's record."""

    def __init__(self) -> None:
        self.now = "start"


def evaluate_day(
    days: Days,
    day: int,
    job: AnchorJob,
    attributed: Attributed,
    weights: dict[str, FloatArray],
    rows_out: FloatArray,
    campaign_out: IntArray,
    variant_totals: dict[str, dict[Series, RowOrderTotal]],
    stage: Stage,
) -> dict[str, Any]:
    """Train both bidders on days `day - 21` to `day - 1`, predict `day`, write its per-row
    utilities into `rows_out` (one row per SERIES) and return the day's aggregates."""
    first, last = day - WINDOW_DAYS, day - 1
    seconds: dict[str, float] = {}
    tick = time.monotonic()
    stage.now = f"day {day}: labels"
    n_train = days.count(first, last)
    attribution_train = days.column("attribution", first, last)
    lc_train = last_click(
        attribution_train,
        days.column("click_pos", first, last),
        days.column("click_nb", first, last),
    )
    labels = {"LCB": lc_train.astype(np.int8), "AB": attribution_train.astype(np.int8)}
    # Cell 22: the mean of last_click over the training days, the calibration target.
    target = int(lc_train.sum()) / n_train
    del attribution_train, lc_train

    stage.now = f"day {day}: training matrix"
    x = hash_fields(lambda name: days.column(name, first, last), n_train, 2**job.bits)
    seconds["training_matrix"] = time.monotonic() - tick

    predictors: dict[str, Predictor] = {}
    fits: dict[str, Any] = {}
    predictors_0_19: dict[str, Predictor] = {}
    fits_0_19: dict[str, Any] = {}
    for bidder in BIDDERS:
        stage.now = f"day {day}: fit {bidder}"
        predictors[bidder], fits[bidder] = fit_registered(x, labels[bidder])
    if job.variants:
        for bidder in BIDDERS:
            stage.now = f"day {day}: fit {bidder}, solver_0_19"
            predictors_0_19[bidder], fits_0_19[bidder] = fit_0_19(x, labels[bidder])
    del x, labels

    stage.now = f"day {day}: predictions"
    tick = time.monotonic()
    n_test = days.count(day, day)
    x_test = hash_fields(lambda name: days.column(name, day, day), n_test, 2**job.bits)
    raw = {b: predictors[b](x_test) for b in BIDDERS}
    raw_0_19 = {b: f(x_test) for b, f in predictors_0_19.items()}
    del x_test, predictors, predictors_0_19
    seconds["predictions"] = time.monotonic() - tick

    stage.now = f"day {day}: utilities"
    tick = time.monotonic()
    v = days.column("cpo", day, day)
    c = days.column("cost", day, day)
    attribution = days.column("attribution", day, day)
    lc = last_click(
        attribution, days.column("click_pos", day, day), days.column("click_nb", day, day)
    ).astype(np.float64)
    t = days.column("time_since_last_click", day, day)
    conversion_id = days.column("conversion_id", day, day)
    campaign_out[:] = days.column("campaign", day, day)

    def attributions(lam: float, normalised: FloatArray) -> dict[str, FloatArray]:
        bf = bid_factor(t, lam)
        return {
            "U_A": day_weights(attributed, normalised, day, attribution),
            "U_A*": attribution_weights(conversion_id, attribution, bf, normalize=False),
            "U_LC": lc,
        }

    p = calibrated_bids(raw, t, job.lam, target)
    a = attributions(job.lam, weights["registered"])
    bidders: dict[str, Any] = {}
    for bidder in BIDDERS:
        per_row = bidder_utilities(p[bidder], a, v, c)
        sums: dict[str, dict[str, float]] = {}
        for (u, k), values in per_row.items():
            rows_out[SERIES.index((bidder, u, k))] = values
            sums.setdefault(u, {})[k] = row_order_sum(values)
        n_won = int(won(p[bidder], v, c).sum())
        before = raw[bidder] if bidder == "LCB" else raw[bidder] * bid_factor(t, job.lam)
        bidders[bidder] = {
            "mean_prediction_before_calibration": row_order_sum(before) / n_test,
            "won": n_won,
            "win_rate": n_won / n_test,
            "utilities": sums,
        }

    variants: dict[str, Any] = {}
    if job.variants:
        runs: dict[str, tuple[dict[str, FloatArray], dict[str, FloatArray]]] = {
            "solver_0_19": (calibrated_bids(raw_0_19, t, job.lam, target), a)
        }
        if job.lam_mle is not None:
            runs["lambda_mle"] = (
                calibrated_bids(raw, t, job.lam_mle, target),
                attributions(job.lam_mle, weights["lambda_mle"]),
            )
        for name, (vp, va) in runs.items():
            day_record: dict[str, Any] = {}
            for bidder in BIDDERS:
                per_row = bidder_utilities(vp[bidder], va, v, c)
                for (u, k), values in per_row.items():
                    variant_totals[name][(bidder, u, k)].add(values)
                n_won = int(won(vp[bidder], v, c).sum())
                day_record[bidder] = {
                    "won": n_won,
                    "utilities": {
                        u: {k: row_order_sum(per_row[(u, k)]) for k in BETAS} for u in UTILITIES
                    },
                }
            if name == "solver_0_19":
                day_record["fits"] = fits_0_19
            variants[name] = day_record
    seconds["utilities"] = time.monotonic() - tick
    return {
        "day": day,
        "training_days": [first, last],
        "training_rows": n_train,
        "test_rows": n_test,
        "calibration_target": target,
        "fits": fits,
        "bidders": bidders,
        "variants": variants,
        "seconds": {k: round(s, 2) for k, s in seconds.items()},
        "vm_hwm_bytes": proc_status("VmHWM"),
    }


def run_anchor(job: AnchorJob, stage: Stage) -> dict[str, Any]:
    """Every test day of `job`, the totals over them and their statistics."""
    start = time.monotonic()
    stage.now = "reading days"
    days = Days([Path(p) for p in job.paths])
    for day in job.test_days:
        if day - WINDOW_DAYS < days.first or day > days.last:
            raise ValueError(f"test day {day} needs days {day - WINDOW_DAYS} to {day}")
    stage.now = "attribution weights"
    attributed = attributed_rows(days)
    weights = {"registered": attributed.weights(job.lam)}
    if job.variants and job.lam_mle is not None:
        weights["lambda_mle"] = attributed.weights(job.lam_mle)
    sizes = [days.count(d, d) for d in job.test_days]
    n = sum(sizes)
    rows = np.empty((len(SERIES), n), dtype=np.float64)
    campaign = np.empty(n, dtype=np.int64)
    variant_names = [name for name in VARIANTS if name != "lambda_mle" or job.lam_mle is not None]
    variant_totals = {
        name: {s: RowOrderTotal() for s in SERIES} for name in variant_names if job.variants
    }
    day_records = []
    offset = 0
    for day, size in zip(job.test_days, sizes, strict=True):
        part = slice(offset, offset + size)
        day_records.append(
            evaluate_day(
                days,
                day,
                job,
                attributed,
                weights,
                rows[:, part],
                campaign[part],
                variant_totals,
                stage,
            )
        )
        offset += size
    totals = {s: row_order_sum(rows[j]) for j, s in enumerate(SERIES)}
    stage.now = "row replicates"
    tick = time.monotonic()
    by_row = replicate_sums(rows, row_draws(n), job.replicates)
    row_seconds = time.monotonic() - tick
    stage.now = "campaign replicates"
    tick = time.monotonic()
    by_campaign = replicate_sums(rows, campaign_draws(campaign), job.replicates)
    campaign_seconds = time.monotonic() - tick
    won_total = {b: sum(r["bidders"][b]["won"] for r in day_records) for b in BIDDERS}
    variants: dict[str, Any] = {}
    if job.variants and job.lam_mle is None:
        variants["lambda_mle"] = {
            "description": VARIANTS["lambda_mle"],
            "not_computed": "no maximum-likelihood lambda",
        }
    for name, sums in variant_totals.items():
        vt = {s: total.value for s, total in sums.items()}
        n_won = {b: sum(r["variants"][name][b]["won"] for r in day_records) for b in BIDDERS}
        variants[name] = {
            "description": VARIANTS[name],
            "totals": _totals(vt, n_won, n),
            "AB_over_LCB": {
                u: {k: _relative(vt[("AB", u, k)], vt[("LCB", u, k)]) for k in BETAS}
                for u in UTILITIES
            },
        }
    return {
        "bits": job.bits,
        "hash_columns": 2**job.bits,
        "test_days": list(job.test_days),
        "registered": job.registered,
        "lambda": job.lam,
        "lambda_mle": job.lam_mle,
        "threads": job.threads,
        "replicates": job.replicates,
        "normaliser": normaliser_counts(attributed, (days.first, days.last), job.test_days),
        "days": day_records,
        "totals": _totals(totals, won_total, n),
        "statistics": statistics(by_row, totals, job.registered),
        "campaign_resampling": intervals(by_campaign, totals),
        "paper": {"r_A": R_A_PAPER, "r_LC": R_LC_PAPER, "table_2": TABLE_2},
        "variants": variants,
        "seconds": {
            "row_replicates": round(row_seconds, 1),
            "campaign_replicates": round(campaign_seconds, 1),
            "run": round(time.monotonic() - start, 1),
        },
    }


def _totals(sums: dict[Series, float], n_won: dict[str, int], n: int) -> dict[str, Any]:
    return {
        b: {
            "won": n_won[b],
            "auctions": n,
            "win_rate": n_won[b] / n,
            "utilities": {u: {k: sums[(b, u, k)] for k in BETAS} for u in UTILITIES},
        }
        for b in BIDDERS
    }


# The memory guard (PREREGISTRATION S8).


def proc_status(field: str) -> int:
    """A size field of /proc/self/status (VmRSS, VmHWM), in bytes."""
    with open("/proc/self/status", encoding="ascii") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1]) * 1024
    raise RuntimeError(f"{field} not in /proc/self/status")


class MemoryGuard(threading.Thread):
    """Reads VmHWM, the kernel's peak of the resident set, every 0.2 s; above `limit` it calls
    `on_exceed(rss, hwm)` and ends the process with exit code 3. A peak between two readings is
    seen at the next one, since VmHWM never falls."""

    def __init__(
        self,
        limit: int,
        on_exceed: Callable[[int, int], None],
        interval: float = GUARD_SECONDS,
        end: Callable[[int], None] = os._exit,
    ) -> None:
        super().__init__(daemon=True)
        self.limit = limit
        self.on_exceed = on_exceed
        self.interval = interval
        self.end = end
        self._stopped = threading.Event()

    def run(self) -> None:
        while True:
            hwm = proc_status("VmHWM")
            if hwm > self.limit:
                try:
                    self.on_exceed(proc_status("VmRSS"), hwm)
                finally:
                    self.end(EXIT_OVER_MEMORY)
                return
            if self._stopped.wait(self.interval):
                return

    def stop(self) -> None:
        self._stopped.set()
        self.join()


def run_job(job: AnchorJob, out: str) -> None:
    """Run `job` under the memory guard and write its record to `out`."""
    stage = Stage()
    utc_start = utc_now()
    path = Path(out)

    def over_limit(rss: int, hwm: int) -> None:
        # S8: a run over its limit gives no result and no label; it is rerun or reported as
        # not run.
        write_json(
            path,
            {
                "bits": job.bits,
                "status": OVER_LIMIT,
                "stage": stage.now,
                "memory": {
                    "limit_bytes": job.memory_limit,
                    "vm_rss_bytes": rss,
                    "vm_hwm_bytes": hwm,
                    "over_limit": True,
                },
                "utc_start": utc_start,
                "utc_end": utc_now(),
            },
        )

    pa.set_cpu_count(job.threads)
    pa.set_io_thread_count(job.threads)
    guard = MemoryGuard(job.memory_limit, over_limit)
    guard.start()
    try:
        record = run_anchor(job, stage)
    finally:
        guard.stop()
    hwm = proc_status("VmHWM")
    if hwm > job.memory_limit:
        # The peak passed the limit after the guard's last reading.
        stage.now = "finished, peak over the limit"
        over_limit(proc_status("VmRSS"), hwm)
        return
    record = {
        "status": COMPLETE,
        **record,
        "memory": {"limit_bytes": job.memory_limit, "vm_hwm_bytes": hwm, "over_limit": False},
        "utc_start": utc_start,
        "utc_end": utc_now(),
    }
    write_json(path, record)


class RunFailed(RuntimeError):
    """A run's process ended without a record: an error, or a signal such as the kernel's."""

    def __init__(self, bits: int, exit_code: int | None) -> None:
        super().__init__(f"the run at 2^{bits} ended with exit code {exit_code}")
        self.exit_code = exit_code


def run_guarded(job: AnchorJob, spawn: bool = True) -> dict[str, Any]:
    """Run `job` in a process of its own (or in this one, for tests) and return its record; a
    run ended by the guard returns the guard's record."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "run.json"
        start = time.monotonic()
        if spawn:
            saved = {name: os.environ.get(name) for name in THREAD_VARIABLES}
            os.environ.update(dict.fromkeys(THREAD_VARIABLES, str(job.threads)))
            try:
                process = multiprocessing.get_context("spawn").Process(
                    target=run_job, args=(job, str(out))
                )
                process.start()
            finally:
                for name, value in saved.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value
            process.join()
            code = process.exitcode
        else:
            run_job(job, str(out))
            code = 0
        if code not in (0, EXIT_OVER_MEMORY) or not out.exists():
            raise RunFailed(job.bits, code)
        record: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    record["wall_seconds"] = round(time.monotonic() - start, 1)
    return record


# Step R3 and the runs of step R4.


def checked_file(path: Path, expected: dict[str, Any]) -> str:
    """The SHA-256 of `path`, after its size and SHA-256 match R2's record."""
    size, sha256 = path.stat().st_size, sha256_file(path)
    if (size, sha256) != (expected["bytes"], expected["sha256"]):
        raise ChecksumMismatch(
            f"{path}: {size} bytes, SHA-256 {sha256}; records/checks.json has "
            f"{expected['bytes']} and {expected['sha256']}"
        )
    return sha256


def run_key(bits: int) -> str:
    return f"2^{bits}"


def dev(
    data_dir: Path,
    checks: dict[str, Any],
    out: Path,
    commit: str,
    bits: int | None,
    threads: int = DEFAULT_THREADS,
    spawn: bool = True,
    replicates: int = REPLICATES,
    memory_limit: int | None = None,
) -> int:
    """Step R3 on the file of days 0 to 21 only: lambda, then with `bits` the anchor on test
    day 21 trained on days 0 to 20. Updates `out`; returns 0, or 3 if the run went over its
    memory limit."""
    versions = check_versions()
    dev_path = data_dir / DEV_FILE
    sha256 = checked_file(dev_path, checks["files"][DEV_FILE])
    record: dict[str, Any] = (
        json.loads(out.read_text(encoding="utf-8"))
        if out.exists()
        else {"file": DEV_FILE, "sha256": sha256, "lambda": None, "runs": {}}
    )
    if record["sha256"] != sha256:
        raise ChecksumMismatch(f"{out} is of SHA-256 {record['sha256']}, not {sha256}")
    start, utc_start = time.monotonic(), utc_now()
    lambdas = fit_lambdas(Days([dev_path]))
    found = lambda_record(lambdas)
    previous = record["lambda"]
    if previous is not None and previous["registered"]["lambda"] != lambdas.registered.lam:
        raise RuntimeError(
            f"lambda {lambdas.registered.lam!r} differs from the recorded "
            f"{previous['registered']['lambda']!r}"
        )
    record["lambda"] = {
        **found,
        "commit": commit,
        "versions": versions,
        "utc_start": utc_start,
        "wall_seconds": round(time.monotonic() - start, 1),
        "vm_hwm_bytes": proc_status("VmHWM"),
    }
    code = 0
    if bits is not None:
        job = AnchorJob(
            paths=(str(dev_path),),
            test_days=(DEV_TEST_DAY,),
            bits=bits,
            lam=lambdas.registered.lam,
            lam_mle=lambdas.mle,
            variants=bits == REGISTERED_BITS,
            registered=False,
            threads=threads,
            memory_limit=memory_limit or MEMORY_LIMITS[bits],
            replicates=replicates,
        )
        result = run_guarded(job, spawn)
        record["runs"][run_key(bits)] = {**result, "commit": commit, "versions": versions}
        code = 0 if result["status"] == COMPLETE else EXIT_OVER_MEMORY
    write_json(out, record)
    return code


def read_runs(
    dev_path: Path,
    test_path: Path,
    threads: int = DEFAULT_THREADS,
    spawn: bool = True,
    replicates: int = REPLICATES,
    bits: Sequence[int] = (REGISTERED_BITS, SECONDARY_BITS),
    memory_limits: dict[int, int] | None = None,
) -> Iterator[dict[str, Any]]:
    """The runs of step R4, once its entry is committed: lambda on days 1 to 20 of the first
    file, then test days 22 to 28 at 2^18 (registered, with the variants) and at 2^24, each in a
    process of its own.

    Yields the results after each run, so that the read command commits the registered results
    before the next run starts. A later run starts only after a complete registered run; one
    whose process ends without a record is recorded as failed (reported as not run).
    """
    limits = memory_limits or MEMORY_LIMITS
    lambdas = fit_lambdas(Days([dev_path]))
    results: dict[str, Any] = {"lambda": lambda_record(lambdas), "runs": {}}
    for b in bits:
        registered = b == bits[0]
        job = AnchorJob(
            paths=(str(dev_path), str(test_path)),
            test_days=TEST_DAYS,
            bits=b,
            lam=lambdas.registered.lam,
            lam_mle=lambdas.mle,
            variants=registered,
            registered=registered,
            threads=threads,
            memory_limit=limits[b],
            replicates=replicates,
        )
        if registered:
            run = run_guarded(job, spawn)
            results["registered_status"] = run["status"]
            results["label"] = run["statistics"]["label"] if run["status"] == COMPLETE else None
        elif results["registered_status"] != COMPLETE:
            run = {
                "bits": b,
                "status": "not started",
                "reason": "the registered run is not complete",
            }
        else:
            try:
                run = run_guarded(job, spawn)
            except RunFailed as error:
                run = {"bits": b, "status": "failed", "exit_code": error.exit_code}
        results["runs"][run_key(b)] = run
        yield results
