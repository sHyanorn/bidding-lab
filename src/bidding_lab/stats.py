"""Statistics of the main study (METHODS 7 and 12; PREREGISTRATION 5, 8 and 9; D040 to D045).

Every function works on the rows it is given, validation rows in the dry run and test rows in the
main read, and opens no file. A point value weights each row 1; campaign replicate `q` weights
each row by its campaign's draw count (METHODS 12). Sums are float64 in row order (METHODS 1).
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from bidding_lab.anchor import REPLICATES, campaign_draws
from bidding_lab.counts import IntArray
from bidding_lab.utility import FloatArray, row_order_sum

ALPHA = 0.05  # Holm's family-wise level (PREREGISTRATION 9) and the 95% intervals
BAND_ALPHA = 0.10  # the 90% interval of "within 3%"
MARGIN = 0.03
MDD_FACTOR = 2.80
ECE_BINS = 20
SEEDS = 5
HIGHER, LOWER, WITHIN, UNDECIDED = "higher", "lower", "within 3%", "undecided"


def _predictions(p: npt.NDArray[Any]) -> FloatArray:
    """Float32 probabilities (METHODS 1) as float64. NaN or a value outside [0, 1] raises: under S8
    a trial with a non-finite prediction counts as infinite log loss, which its caller records."""
    if p.dtype != np.float32 or p.ndim != 1:
        raise ValueError(f"predictions: expected a 1-d float32 array, got {p.ndim}-d {p.dtype}")
    outside = int(np.count_nonzero(~((p >= 0) & (p <= 1))))
    if outside:
        raise ValueError(f"{outside} predictions are NaN or outside [0, 1]")
    return p.astype(np.float64)


def _labels(y: npt.NDArray[Any], n: int) -> FloatArray:
    if y.shape != (n,):
        raise ValueError(f"labels: expected shape ({n},), got {y.shape}")
    if not ((y == 0) | (y == 1)).all():
        raise ValueError("labels: expected 0 and 1 only")
    return y.astype(np.float64)


def _weights(weights: FloatArray | None, n: int) -> FloatArray:
    if weights is None:
        return np.ones(n)
    if weights.shape != (n,):
        raise ValueError(f"weights: expected shape ({n},), got {weights.shape}")
    return weights


def _finite(values: FloatArray, infinite: bool = False) -> FloatArray:
    """The values, refused when one is NaN, or infinite unless `infinite` (a log loss, D084)."""
    bad = int(np.count_nonzero(np.isnan(values) if infinite else ~np.isfinite(values)))
    if bad:
        raise ValueError(f"{bad} of {values.size} replicate values are not finite")
    return values


def _weighted_mean(values: FloatArray, w: FloatArray) -> float:
    return row_order_sum(w * values) / row_order_sum(w)


# Model statistics (METHODS 7 and 12).


def log_loss_function(
    y: npt.NDArray[Any], p: npt.NDArray[Any]
) -> Callable[[FloatArray | None], float]:
    """The log loss of `p` against `y` as a function of row weights: the weighted mean of
    `-log p` on rows with `y = 1` and `-log1p(-p)` on rows with `y = 0`, logs of the float32
    probabilities in float64, no clipping, a row-order sum divided by the weight total, `n` for
    the point value. A row with `p = 0` and `y = 1`, or `p = 1` and `y = 0`, makes the loss
    infinite unless its weight is 0: a row a replicate does not draw is not in it (D045). The
    logs are taken once, so replicates cost a product and two sums."""
    q = _predictions(p)
    label = _labels(y, q.size)
    with np.errstate(divide="ignore"):
        loss = np.where(label == 1, -np.log(q), -np.log1p(-q))
    n = q.size

    def weighted(weights: FloatArray | None = None) -> float:
        w = _weights(weights, n)
        terms = np.multiply(w, loss, out=np.zeros(n), where=w > 0)
        return row_order_sum(terms) / row_order_sum(w)

    return weighted


def log_loss(y: npt.NDArray[Any], p: npt.NDArray[Any], weights: FloatArray | None = None) -> float:
    return log_loss_function(y, p)(weights)


def mean_ratio_function(
    y: npt.NDArray[Any], p: npt.NDArray[Any]
) -> Callable[[FloatArray | None], float]:
    """`mean(p) / mean(y)` (METHODS 7), each a weighted mean, as a function of row weights."""
    q = _predictions(p)
    label = _labels(y, q.size)

    def weighted(weights: FloatArray | None = None) -> float:
        w = _weights(weights, q.size)
        return _weighted_mean(q, w) / _weighted_mean(label, w)

    return weighted


def mean_ratio(
    y: npt.NDArray[Any], p: npt.NDArray[Any], weights: FloatArray | None = None
) -> float:
    return mean_ratio_function(y, p)(weights)


def ece(y: npt.NDArray[Any], p: npt.NDArray[Any]) -> float:
    """Expected calibration error over 20 equal-count bins of `p` (METHODS 7):
    `sum_b (n_b / n) |mean_b(p) - mean_b(y)|`. The bins are 20 contiguous parts of the rows sorted
    by `p` with a stable sort, split by `np.array_split`; each bin's sums run in row order
    (D043). Point value only: no replicate weights."""
    q = _predictions(p)
    label = _labels(y, q.size)
    n = q.size
    if n < ECE_BINS:
        raise ValueError(f"{n} rows: {ECE_BINS} equal-count bins need at least {ECE_BINS}")
    terms = np.empty(ECE_BINS)
    for b, part in enumerate(np.array_split(np.argsort(q, kind="stable"), ECE_BINS)):
        rows = np.sort(part)
        gap = row_order_sum(q[rows]) / rows.size - row_order_sum(label[rows]) / rows.size
        terms[b] = rows.size / n * abs(gap)
    return row_order_sum(terms)


def auc_function(y: npt.NDArray[Any], p: npt.NDArray[Any]) -> Callable[[FloatArray | None], float]:
    """The AUC of `p` against `y` as a function of row weights (METHODS 12): the Mann-Whitney
    statistic `sum_{i pos, j neg} w_i w_j ([p_i > p_j] + 0.5 [p_i = p_j]) / (W_pos W_neg)`.

    The rows are sorted once; each call adds the weights per distinct value of `p` by
    `np.bincount` (row order) and passes once over the values in ascending order, so 2,000
    replicates cost 2,000 linear passes, not 2,000 sorts. With draw counts as weights every sum is
    an integer or a half-integer, exact in float64."""
    score = _predictions(p)
    positive = _labels(y, score.size) == 1
    order = np.argsort(score, kind="stable")
    ordered = score[order]
    new_value = np.empty(score.size, dtype=bool)
    new_value[:1] = True
    new_value[1:] = ordered[1:] != ordered[:-1]
    level = np.empty(score.size, dtype=np.int64)
    level[order] = np.cumsum(new_value) - 1
    levels = int(level.max()) + 1 if level.size else 0
    pos, neg = np.flatnonzero(positive), np.flatnonzero(~positive)
    level_pos, level_neg = level[pos], level[neg]
    n = score.size

    def weighted(weights: FloatArray | None = None) -> float:
        w = _weights(weights, n)
        w_pos, w_neg = w[pos], w[neg]
        at_pos = np.bincount(level_pos, weights=w_pos, minlength=levels)
        at_neg = np.bincount(level_neg, weights=w_neg, minlength=levels)
        cumulative_neg = np.cumsum(at_neg)
        below_neg = np.concatenate(([0.0], cumulative_neg[:-1]))
        total_pos, total_neg = row_order_sum(w_pos), row_order_sum(w_neg)
        if total_pos == 0 or total_neg == 0:
            raise ValueError(f"positive weight {total_pos}, negative weight {total_neg}: no AUC")
        return row_order_sum(at_pos * (below_neg + 0.5 * at_neg)) / (total_pos * total_neg)

    return weighted


def auc(y: npt.NDArray[Any], p: npt.NDArray[Any], weights: FloatArray | None = None) -> float:
    return auc_function(y, p)(weights)


# The campaign bootstrap (METHODS 12; D040, D041, D044).


def campaign_replicates(
    campaign: IntArray,
    statistics: Callable[[FloatArray], Sequence[float] | FloatArray],
    replicates: int = REPLICATES,
) -> FloatArray:
    """Row `q` holds `statistics` of replicate `q`'s row weights, the draw counts of
    `anchor.campaign_draws` over the campaigns of the rows evaluated (D044). Every statistic in
    one row sees the same draw, so contrasts formed within a row are paired."""
    weights = campaign_draws(campaign)
    return np.array(
        [np.asarray(statistics(weights(q)), dtype=np.float64) for q in range(replicates)]
    )


@dataclass(frozen=True)
class Contrast:
    """A contrast `D`: its point value (seed 0, every row weighted 1) and its replicate values on
    the same scale. Only a relative utility contrast takes the "within 3%" label."""

    value: float
    replicates: FloatArray
    relative: bool = False
    # Utility contrasts: replicates in which U(second) <= 0 (D041).
    second_not_positive: int | None = None


def difference(
    first: float, second: float, first_replicates: FloatArray, second_replicates: FloatArray
) -> Contrast:
    """The absolute contrast `first - second`: every AUC contrast (PREREGISTRATION 5). Two
    infinite log losses give NaN, which D084 records as undefined."""
    with np.errstate(invalid="ignore"):
        return Contrast(first - second, first_replicates - second_replicates)


def utility_contrast(
    first: float, second: float, first_replicates: FloatArray, second_replicates: FloatArray
) -> Contrast:
    """`U(first) / U(second) - 1` when the point value `U(second)` is positive, otherwise
    `U(first) - U(second)` (PREREGISTRATION 5). The point value fixes the form for every replicate
    (D041)."""
    not_positive = int(np.count_nonzero(second_replicates <= 0))
    if second <= 0:
        return Contrast(first - second, first_replicates - second_replicates, False, not_positive)
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = first_replicates / second_replicates - 1
    return Contrast(first / second - 1, relative, True, not_positive)


def percentile_interval(
    values: FloatArray, alpha: float = ALPHA, infinite: bool = False
) -> tuple[float, float]:
    """D028's index rule (D040): of B sorted values, those at positions `int(alpha / 2 B)` and
    `int((1 - alpha / 2) B)` counted from 0; 50 and 1950 for the 95% interval at B = 2,000, 100
    and 1900 for the 90% interval."""
    s = np.sort(_finite(values, infinite))
    b = s.size
    return float(s[int((alpha / 2.0) * b)]), float(s[int((1 - alpha / 2.0) * b)])


def p_value(values: FloatArray, infinite: bool = False) -> float:
    """Two-sided: twice the smaller of the shares of replicate values at or below 0 and at or above
    0, capped at 1 (METHODS 12)."""
    d = _finite(values, infinite)
    smaller = min(int(np.count_nonzero(d <= 0)), int(np.count_nonzero(d >= 0)))
    return min(1.0, 2 * smaller / d.size)


def holm(p: Sequence[float]) -> list[float]:
    """Holm's step-down adjusted p-values for one family (METHODS 12): with the m p-values in
    ascending order, the j-th becomes the largest of `min(1, (m - i + 1) p_(i))` over `i <= j`.
    An adjusted value below 0.05 is a rejection at family-wise level 0.05."""
    m = len(p)
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(np.argsort(np.asarray(p, dtype=np.float64), kind="stable").tolist()):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def mdd(values: FloatArray) -> float:
    """`2.80 x` the standard deviation of the replicate values, ddof 1 (METHODS 12)."""
    d = _finite(values)
    mean = row_order_sum(d) / d.size
    return MDD_FACTOR * math.sqrt(row_order_sum((d - mean) ** 2) / (d.size - 1))


def within_band(interval: tuple[float, float]) -> bool:
    """The 90% interval lies strictly inside (-0.03, 0.03) (METHODS 12)."""
    return interval[0] > -MARGIN and interval[1] < MARGIN


def seed_rule(values: Sequence[float]) -> bool:
    """The values at seeds 0 to 4 all have the sign of the seed-0 value (PREREGISTRATION 5); a
    value of 0 has no sign and fails the rule (D042)."""
    if len(values) != SEEDS:
        raise ValueError(f"seed rule: expected {SEEDS} values, got {len(values)}")
    sign = np.sign(values[0])
    return bool(sign != 0 and all(np.sign(v) == sign for v in values))


def label(value: float, p: float, seeds_agree: bool, band: bool | None) -> str:
    """PREREGISTRATION 8, rules in order. `p` is the Holm-adjusted p-value, or the unadjusted one
    where a rule says so; `band` is whether the 90% interval lies inside (-0.03, 0.03), None for a
    contrast that is not a relative utility contrast."""
    if p < ALPHA and seeds_agree and value > 0:
        return HIGHER
    if p < ALPHA and seeds_agree and value < 0:
        return LOWER
    if band:
        return WITHIN
    return UNDECIDED


def family(
    contrasts: Sequence[Contrast],
    seeds: Sequence[Sequence[float] | None],
    holm_adjusted: bool = True,
    size: int | None = None,
) -> list[dict[str, Any]]:
    """What PREREGISTRATION 8 reports for each contrast of one family of Section 9: point value,
    95% interval, p-value, Holm-adjusted p-value, MDD, the seed rule, the label and, for a
    relative contrast, the 90% interval and whether it lies inside the band.

    `seeds[j]` holds contrast j's values at seeds 0 to 4, or None for a contrast without a network,
    to which the seed rule does not apply. With `holm_adjusted=False` the labels read unadjusted
    p-values, as H3's contrasts at beta = infinity do (PREREGISTRATION 8). `size` is the family's
    registered size when S8 leaves some of its contrasts not computed: each counts in Holm's
    procedure with p = 1, so the others are adjusted as in the whole family (D081).
    """
    if len(seeds) != len(contrasts):
        raise ValueError(f"{len(contrasts)} contrasts, {len(seeds)} seed lists")
    missing = (len(contrasts) if size is None else size) - len(contrasts)
    if missing < 0:
        raise ValueError(f"{len(contrasts)} contrasts in a family of {size}")
    p = [p_value(c.replicates) for c in contrasts]
    adjusted = holm(p + [1.0] * missing)[: len(p)]
    out: list[dict[str, Any]] = []
    for c, s, p_raw, p_holm in zip(contrasts, seeds, p, adjusted, strict=True):
        if s is not None and s[0] != c.value:
            raise ValueError(f"seed 0's value {s[0]} is not the point value {c.value}")
        agree = None if s is None else seed_rule(s)
        record: dict[str, Any] = {
            "value": c.value,
            "relative": c.relative,
            "interval_95": list(percentile_interval(c.replicates)),
            "p": p_raw,
            "mdd": mdd(c.replicates),
            "seed_rule": agree,
        }
        if holm_adjusted:
            record["p_holm"] = p_holm
        band = None
        if c.relative:
            interval_90 = percentile_interval(c.replicates, BAND_ALPHA)
            band = within_band(interval_90)
            record |= {"interval_90": list(interval_90), "within_3_percent": band}
        if c.second_not_positive is not None:
            record["replicates_second_not_positive"] = c.second_not_positive
        p_rule = p_holm if holm_adjusted else p_raw
        record["label"] = label(c.value, p_rule, agree is not False, band)
        out.append(record)
    return out
