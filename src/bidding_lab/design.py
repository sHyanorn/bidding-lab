"""PREREGISTRATION 10 values and stop conditions S1 to S4, from records/counts.json."""

import math
from dataclasses import dataclass
from typing import Any

from bidding_lab.data import SHA256

TRAIN_DAYS = range(0, 19)
VALIDATION_DAYS = range(19, 22)
TEST_DAYS = range(22, 29)
DEVELOPMENT_DAYS = range(0, 22)
STUDY_DAYS = range(0, 29)

AUC_LEVELS = (0.65, 0.70, 0.80, 0.90)
RHOS = (0.5, 0.8, 0.9)
Z_SUM = 2.80  # 1.96 + 0.84: two-sided 5% test, 80% power

S2_ROWS = (16_450_000, 16_550_000)  # [low, high)
S3_A, S3_RHO, S3_MDD = 0.65, 0.8, 0.0325
S4_FRACTION = 0.5


def hanley_mcneil_se(a: float, n_pos: int, n_neg: int) -> float:
    """Standard error of an AUC `a` (Hanley and McNeil 1982, page 32; Q1 and Q2, page 33)."""
    if n_pos == 0 or n_neg == 0:
        return math.inf
    q1 = a / (2 - a)
    q2 = 2 * a * a / (1 + a)
    variance = a * (1 - a) + (n_pos - 1) * (q1 - a * a) + (n_neg - 1) * (q2 - a * a)
    return math.sqrt(variance / (n_pos * n_neg))


def design_mdd(a: float, n_pos: int, n_neg: int, rho: float) -> float:
    return Z_SUM * math.sqrt(2 * (1 - rho)) * hanley_mcneil_se(a, n_pos, n_neg)


@dataclass(frozen=True)
class Design:
    test_rows: int
    n_pos: int
    lc_without_click: int
    ctcvr_train: int
    ctcvr_validation: int
    clicks_train: int
    se: dict[float, float]
    mdd: dict[tuple[float, float], float]
    # Empty, with the reason in rate_problem, when a rate has no value.
    conversion_rate_ratio: dict[int, float]
    rate_problem: str | None


def _by_day(days: list[dict[str, int]]) -> dict[int, dict[str, int]]:
    return {d["day"]: d for d in days}


def _sum(by_day: dict[int, dict[str, int]], key: str, days: range) -> int:
    return sum(by_day[d][key] for d in days if d in by_day)


class RateUndefined(ValueError):
    pass


def conversion_rate_ratios(by_day: dict[int, dict[str, int]]) -> dict[int, float]:
    """Each test day's conversion-row rate over the unweighted mean of the 22 daily rates of
    days 0 to 21 (PREREGISTRATION 10)."""
    days = [*DEVELOPMENT_DAYS, *TEST_DAYS]
    empty = [d for d in days if d not in by_day or by_day[d]["rows"] == 0]
    if empty:
        listed = ", ".join(map(str, empty))
        raise RateUndefined(f"days without rows: {listed}")
    rate = {d: by_day[d]["conversion_rows"] / by_day[d]["rows"] for d in days}
    mean = sum(rate[d] for d in DEVELOPMENT_DAYS) / len(DEVELOPMENT_DAYS)
    if mean == 0:
        raise RateUndefined("no conversion rows on days 0 to 21")
    return {d: rate[d] / mean for d in TEST_DAYS}


def design(days: list[dict[str, int]]) -> Design:
    by_day = _by_day(days)
    test_rows = _sum(by_day, "rows", TEST_DAYS)
    n_pos = _sum(by_day, "click_lc", TEST_DAYS)
    n_neg = test_rows - n_pos
    ratios: dict[int, float] = {}
    problem: str | None = None
    try:
        ratios = conversion_rate_ratios(by_day)
    except RateUndefined as error:
        problem = str(error)
    return Design(
        test_rows=test_rows,
        n_pos=n_pos,
        lc_without_click=_sum(by_day, "lc", TEST_DAYS) - n_pos,
        ctcvr_train=_sum(by_day, "click_lc", TRAIN_DAYS),
        ctcvr_validation=_sum(by_day, "click_lc", VALIDATION_DAYS),
        clicks_train=_sum(by_day, "clicks", TRAIN_DAYS),
        se={a: hanley_mcneil_se(a, n_pos, n_neg) for a in AUC_LEVELS},
        mdd={(a, r): design_mdd(a, n_pos, n_neg, r) for a in AUC_LEVELS for r in RHOS},
        conversion_rate_ratio=ratios,
        rate_problem=problem,
    )


def s1_passes(sha256: str) -> bool:
    return sha256 == SHA256


def s2_failures(days: list[dict[str, int]]) -> list[str]:
    by_day = _by_day(days)
    failures: list[str] = []
    total = sum(d["rows"] for d in days)
    if not S2_ROWS[0] <= total < S2_ROWS[1]:
        failures.append(f"total rows {total:,} outside [{S2_ROWS[0]:,}, {S2_ROWS[1]:,})")
    empty = [d for d in STUDY_DAYS if d not in by_day or by_day[d]["rows"] == 0]
    if empty:
        listed = ", ".join(map(str, empty))
        failures.append(f"days without rows: {listed}")
    return failures


def s3_triggered(mdd: float) -> bool:
    return mdd > S3_MDD


def s4_flagged(ratios: dict[int, float]) -> list[int]:
    return [d for d, ratio in ratios.items() if ratio < S4_FRACTION]


def report(record: dict[str, Any]) -> tuple[list[str], bool]:
    """Lines in the order of PREREGISTRATION 10's table, then S1 to S4.

    The flag is True when the study ends (S1, S2) or S4 cannot be computed.
    """
    days: list[dict[str, int]] = record["days"]
    sha256: str = record["sha256"]
    v = design(days)
    lines = [
        f"Test rows, days 22 to 28: {v.test_rows:,}",
        f"n_A, click x lc, days 22 to 28: {v.n_pos:,}",
        f"Rows with lc = 1 and click = 0, days 22 to 28: {v.lc_without_click:,}",
        f"CTCVR positives, training days 0 to 18: {v.ctcvr_train:,}",
        f"CTCVR positives, validation days 19 to 21: {v.ctcvr_validation:,}",
        f"Clicks, training days 0 to 18: {v.clicks_train:,}",
    ]
    for a in AUC_LEVELS:
        lines.append(f"SE(A = {a:.2f}): {v.se[a]:.6f}")
    for a in AUC_LEVELS:
        for r in RHOS:
            lines.append(f"Design MDD (A = {a:.2f}, rho = {r:.1f}): {v.mdd[(a, r)]:.6f}")
    for d, ratio in v.conversion_rate_ratio.items():
        flag = " (below 0.5)" if ratio < S4_FRACTION else ""
        label = f"Conversion-row rate over the mean of days 0 to 21, day {d}"
        lines.append(f"{label}: {ratio:.6f}{flag}")
    if v.rate_problem:
        lines.append(f"Conversion-row rate ratios: not computable, {v.rate_problem}")

    s1 = s1_passes(sha256)
    if s1:
        lines.append("S1: pass")
    else:
        lines.append(
            f"S1: SHA-256 {sha256} is not {SHA256}; "
            "download once more, and if it still differs the study ends"
        )
    s2 = s2_failures(days)
    if s2:
        reasons = "; ".join(s2)
        lines.append(f"S2: {reasons}; the study ends")
    else:
        lines.append("S2: pass")
    s3_mdd = v.mdd[(S3_A, S3_RHO)]
    if s3_triggered(s3_mdd):
        lines.append(f"S3: design MDD {s3_mdd:.6f} above {S3_MDD}; H1, H3 and H5 without labels")
    else:
        lines.append(f"S3: pass, design MDD {s3_mdd:.6f} at most {S3_MDD}")
    s4 = s4_flagged(v.conversion_rate_ratio)
    if v.rate_problem:
        lines.append(f"S4: not computable, {v.rate_problem}; stop")
    elif s4:
        flagged = ", ".join(map(str, s4))
        lines.append(f"S4: flagged test days {flagged}; results also without them")
    else:
        lines.append("S4: pass, no test day below half the mean rate")
    return lines, not s1 or bool(s2) or v.rate_problem is not None
