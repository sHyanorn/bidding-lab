import math
import time
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from sklearn.metrics import log_loss as sklearn_log_loss
from sklearn.metrics import roc_auc_score

from bidding_lab import anchor
from bidding_lab.counts import IntArray
from bidding_lab.stats import (
    Contrast,
    auc,
    auc_function,
    campaign_replicates,
    difference,
    ece,
    family,
    holm,
    label,
    log_loss,
    log_loss_function,
    mdd,
    mean_ratio,
    mean_ratio_function,
    p_value,
    percentile_interval,
    seed_rule,
    utility_contrast,
    within_band,
)
from bidding_lab.utility import FloatArray

F32 = npt.NDArray[np.float32]
Labels = npt.NDArray[np.int8]


def f32(*values: float) -> F32:
    return np.array(values, dtype=np.float32)


def labels(*values: int) -> Labels:
    return np.array(values, dtype=np.int8)


def arr(*values: float) -> FloatArray:
    return np.array(values, dtype=np.float64)


def tied_rows(n: int, seed: int) -> tuple[Labels, F32]:
    """Labels and float32 scores on 40 levels, so that most scores are tied."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(np.int8)
    p = (rng.integers(0, 40, n) / 64).astype(np.float32)
    return y, p


# Model statistics.


def test_log_loss_on_hand_values() -> None:
    # ln 2 for p = 0.5 at either label; 2 ln 2 for p = 0.25 at y = 1 and p = 0.75 at y = 0.
    y, p = labels(1, 0, 1, 0), f32(0.5, 0.5, 0.25, 0.75)
    assert log_loss(y, p) == pytest.approx(1.5 * math.log(2), rel=1e-15)
    assert log_loss(y, p, arr(1, 1, 0, 0)) == pytest.approx(math.log(2), rel=1e-15)
    # Logs in float64 of the float32 value: 1 - 1e-30 is 1 in float64, log1p keeps the loss.
    tiny = float(np.float32(1e-30))
    assert log_loss(labels(0), f32(1e-30)) == pytest.approx(tiny, rel=1e-12, abs=0)


def test_log_loss_is_infinite_at_a_certain_wrong_prediction() -> None:
    assert log_loss(labels(1, 0), f32(0, 0.5)) == math.inf
    assert log_loss(labels(0, 1), f32(1, 0.5)) == math.inf
    # A row a replicate does not draw is not in it.
    assert log_loss(labels(1, 0), f32(0, 0.5), arr(0, 3)) == pytest.approx(math.log(2))


def test_log_loss_equals_sklearns_away_from_its_clipping() -> None:
    rng = np.random.default_rng(1)
    y = (rng.random(5_000) < 0.2).astype(np.int8)
    p = (0.01 + 0.98 * rng.random(5_000)).astype(np.float32)
    w = rng.random(5_000) * 3
    for weights in (None, w):
        expected = sklearn_log_loss(y, p.astype(np.float64), sample_weight=weights)
        assert abs(log_loss(y, p, weights) - expected) <= 1e-12


@pytest.mark.parametrize(
    "p", [f32(0.5, np.nan), f32(0.5, 1.5), f32(-0.1, 0.5), np.array([0.5, 0.5])]
)
def test_predictions_are_float32_probabilities(p: npt.NDArray[Any]) -> None:
    with pytest.raises(ValueError, match="predictions"):
        log_loss(labels(1, 0), p)


def test_labels_are_0_and_1() -> None:
    with pytest.raises(ValueError, match="0 and 1 only"):
        log_loss(labels(1, 2), f32(0.5, 0.5))
    with pytest.raises(ValueError, match="expected shape"):
        auc(labels(1, 0, 1), f32(0.5, 0.5))


def test_mean_ratio_on_hand_values() -> None:
    y, p = labels(1, 0, 0, 1), f32(0.5, 0.25, 0.25, 0.5)
    assert mean_ratio(y, p) == 0.75
    # Weighted: (2 x 0.5 + 0.25 + 0.5) / 4 over (2 + 1) / 4.
    assert mean_ratio(y, p, arr(2, 0, 1, 1)) == pytest.approx(1.75 / 3, rel=1e-15)


def test_ece_on_a_hand_case() -> None:
    # p = k / 64 for k = 0 to 39, in shuffled row order; y = 1 at k = 0 and 5. Two rows per bin,
    # (k = 2b, 2b + 1), mean p (2b + 0.5) / 64: bins 0 and 2 have mean y 0.5, the others 0.
    # ECE = (2 / 40) x (31.5 + 2.5 + 27.5 + sum_{b=3..19} (2b + 0.5)) / 64 = (2 / 40) x 444 / 64.
    k = np.random.default_rng(2).permutation(40)
    p = (k / 64).astype(np.float32)
    y = np.isin(k, (0, 5)).astype(np.int8)
    assert ece(y, p) == pytest.approx(0.346875, rel=1e-14)


def test_ece_bins_split_ties_in_row_order() -> None:
    # Every p equal: the bins are rows (0, 1), (2, 3), ..., each with one y = 1, so ECE is 0.
    # Ordering ties by label would put the 20 zeros in the first 10 bins: ECE 0.5.
    y = np.tile(labels(1, 0), 20)
    assert ece(y, np.full(40, 0.5, dtype=np.float32)) == 0.0


def test_ece_needs_20_rows() -> None:
    with pytest.raises(ValueError, match="at least 20"):
        ece(labels(1, 0), f32(0.5, 0.5))


def test_auc_equals_sklearns_with_ties_and_weights() -> None:
    y, p = tied_rows(3_000, 3)
    w = np.random.default_rng(4).random(3_000) * 3
    assert abs(auc(y, p) - roc_auc_score(y, p)) <= 1e-12
    assert abs(auc(y, p, w) - roc_auc_score(y, p, sample_weight=w)) <= 1e-12
    # A tied positive and negative count 0.5: AUC 0.5, not 0.
    assert auc(labels(1, 0), f32(0.5, 0.5)) == 0.5
    assert auc(labels(0, 1, 0, 1), f32(0.1, 0.2, 0.3, 0.4)) == 0.75


def test_integer_weights_equal_repeated_rows() -> None:
    y, p = tied_rows(2_000, 5)
    w = np.random.default_rng(6).integers(0, 4, 2_000).astype(np.float64)
    ry, rp = np.repeat(y, w.astype(np.int64)), np.repeat(p, w.astype(np.int64))
    assert auc(y, p, w) == auc(ry, rp)
    assert log_loss(y, p, w) == pytest.approx(log_loss(ry, rp), rel=1e-13)
    assert mean_ratio(y, p, w) == pytest.approx(mean_ratio(ry, rp), rel=1e-13)


def test_the_auc_function_sorts_once_and_serves_every_weight() -> None:
    y, p = tied_rows(1_000, 7)
    weighted = auc_function(y, p)
    assert weighted(None) == auc(y, p) == weighted(np.ones(1_000))
    w = np.random.default_rng(8).random(1_000)
    assert weighted(w) == auc(y, p, w)
    with pytest.raises(ValueError, match="no AUC"):
        weighted(np.where(y == 1, 0.0, 1.0))


# The campaign bootstrap.


def test_campaign_weights_are_the_anchors_draws_on_the_same_seeds() -> None:
    campaign: IntArray = np.random.default_rng(9).integers(0, 30, 500) * 7 + 3
    replicates = campaign_replicates(campaign, lambda w: w, 6)
    for q in range(6):
        np.testing.assert_array_equal(replicates[q], anchor.campaign_draws(campaign)(q))
    # The rows evaluated choose the campaigns drawn: two campaigns, two draws.
    subset: IntArray = np.array([5, 40, 5])
    counts = np.bincount(np.random.default_rng([20261203, 7, 0]).integers(0, 2, 2), minlength=2)
    np.testing.assert_array_equal(campaign_replicates(subset, lambda w: w, 1)[0], counts[[0, 1, 0]])


def test_statistics_of_one_replicate_share_its_draw() -> None:
    y, p = tied_rows(400, 10)
    campaign: IntArray = np.random.default_rng(11).integers(0, 20, 400)
    weighted = auc_function(y, p)

    def statistics(w: FloatArray) -> list[float]:
        return [weighted(w), weighted(w), mean_ratio(y, p, w)]

    values = campaign_replicates(campaign, statistics)
    assert values.shape == (anchor.REPLICATES, 3)
    np.testing.assert_array_equal(values[:, 0], values[:, 1])
    assert np.unique(values[:, 0]).size > 100
    np.testing.assert_array_equal(values, campaign_replicates(campaign, statistics))


def test_intervals_take_d028s_positions() -> None:
    values = np.random.default_rng(12).permutation(2_000).astype(np.float64)
    assert percentile_interval(values) == (50.0, 1950.0)
    assert percentile_interval(values, 0.10) == (100.0, 1900.0)
    noise = np.random.default_rng(13).normal(size=2_000)
    assert percentile_interval(noise) == anchor.percentile_interval(noise)


def test_p_value_counts_both_sides_and_is_capped() -> None:
    assert p_value(np.full(2_000, 0.1)) == 0.0
    assert p_value(np.full(2_000, -0.1)) == 0.0
    assert p_value(np.repeat(arr(-1, 1), 1_000)) == 1.0
    assert p_value(np.zeros(2_000)) == 1.0
    # A replicate at 0 counts on both sides.
    assert p_value(np.concatenate([np.zeros(10), np.ones(1_990)])) == 0.01
    assert p_value(np.concatenate([-np.ones(30), np.ones(1_970)])) == 0.03


def test_non_finite_replicates_raise() -> None:
    for function in (percentile_interval, p_value, mdd):
        with pytest.raises(ValueError, match="1 of 3 replicate values are not finite"):
            function(arr(0.1, math.inf, 0.2))


def test_holm_on_hand_p_values() -> None:
    # Sorted (0.01, 0.03, 0.04) x (3, 2, 1) = (0.03, 0.06, 0.04); the running maximum gives 0.06.
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06], rel=1e-15)
    assert holm([0.6, 0.7]) == [1.0, 1.0]


def test_holm_rejects_as_the_step_down_procedure() -> None:
    rng = np.random.default_rng(14)
    for _ in range(200):
        p = (rng.random(int(rng.integers(1, 19))) * 0.1).tolist()
        adjusted = holm(p)
        order = sorted(range(len(p)), key=lambda i: p[i])
        for alpha in (0.01, 0.05, 0.1):
            rejected = set()
            for rank, i in enumerate(order):
                if p[i] >= alpha / (len(p) - rank):
                    break
                rejected.add(i)
            assert {i for i, a in enumerate(adjusted) if a < alpha} == rejected


def test_mdd_is_2_80_standard_deviations_with_ddof_1() -> None:
    assert mdd(arr(1, 2, 3, 4)) == pytest.approx(2.80 * math.sqrt(5 / 3), rel=1e-15)
    values = np.random.default_rng(15).normal(size=2_000)
    assert mdd(values) == pytest.approx(2.80 * float(np.std(values, ddof=1)), rel=1e-12)


def test_the_band_is_open_at_its_edges() -> None:
    assert within_band((-0.0299, 0.0299))
    assert not within_band((-0.03, 0.01))
    assert not within_band((-0.01, 0.03))


def test_seed_rule_with_a_sign_flip_and_a_zero() -> None:
    assert seed_rule([0.02, 0.01, 0.03, 0.02, 0.001])
    assert seed_rule([-0.02, -0.01, -0.03, -0.02, -0.001])
    assert not seed_rule([0.02, 0.01, -0.001, 0.02, 0.01])
    assert not seed_rule([0.02, 0.01, 0.03, 0.02, -0.001])
    assert not seed_rule([0.02, 0.01, 0.0, 0.02, 0.01])
    assert not seed_rule([0.0, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="expected 5 values"):
        seed_rule([0.02, 0.01])


# Contrasts and labels.


def test_labels_follow_the_rules_in_order() -> None:
    assert label(0.01, 0.0, True, True) == "higher"
    assert label(-0.01, 0.01, True, True) == "lower"
    assert label(0.01, 0.0, False, True) == "within 3%"
    assert label(0.01, 0.05, True, True) == "within 3%"
    assert label(0.01, 0.05, True, False) == "undecided"
    # An absolute contrast takes no "within 3%" label.
    assert label(0.001, 0.5, True, None) == "undecided"


def shifted(value: float, spread: float, below_zero: int) -> FloatArray:
    """2,000 replicate values around `value`, `below_zero` of them at -spread."""
    values = value + spread * np.linspace(-1, 1, 2_000)
    values[:below_zero] = -spread
    return values


def test_a_holm_higher_contrast_inside_the_band_is_higher() -> None:
    c = Contrast(0.01, shifted(0.01, 0.004, 0), relative=True)
    (record,) = family([c], [[0.01, 0.02, 0.01, 0.005, 0.03]])
    assert record["within_3_percent"] and record["p_holm"] == 0.0
    assert record["label"] == "higher"


def test_the_band_reads_the_90_percent_interval() -> None:
    # Positions 100 and 1900 lie inside (-0.03, 0.03), positions 50 and 1950 outside.
    replicates = np.linspace(-0.033, 0.033, 2_000)
    (record,) = family([Contrast(0.0, replicates, relative=True)], [[0.0] * 5])
    assert record["interval_90"] == list(percentile_interval(replicates, 0.10))
    assert not within_band(percentile_interval(replicates))
    assert record["within_3_percent"] and record["label"] == "within 3%"


def test_a_family_labels_by_holm_adjusted_p_values() -> None:
    # p = 0.01, 0.04, 0.03: Holm gives 0.03, 0.06, 0.06.
    contrasts = [Contrast(0.5, shifted(0.5, 0.1, n)) for n in (10, 40, 30)]
    seeds = [[0.5, 0.4, 0.6, 0.5, 0.5]] * 3
    records = family(contrasts, seeds)
    assert [r["p"] for r in records] == [0.01, 0.04, 0.03]
    assert [r["p_holm"] for r in records] == pytest.approx([0.03, 0.06, 0.06])
    assert [r["label"] for r in records] == ["higher", "undecided", "undecided"]
    # H3 at beta = infinity: unadjusted p-values.
    unadjusted = family(contrasts, seeds, holm_adjusted=False)
    assert [r["label"] for r in unadjusted] == ["higher"] * 3
    assert "p_holm" not in unadjusted[0]


def test_a_family_of_its_registered_size_counts_each_missing_contrast_with_p_1() -> None:
    # p = 0.01 and 0.03 in a family of 3 (D081): Holm over 0.01, 0.03, 1 gives 0.03 and 0.06.
    contrasts = [Contrast(0.5, shifted(0.5, 0.1, n)) for n in (10, 30)]
    seeds = [[0.5, 0.4, 0.6, 0.5, 0.5]] * 2
    records = family(contrasts, seeds, size=3)
    assert [r["p_holm"] for r in records] == pytest.approx([0.03, 0.06])
    assert [r["label"] for r in records] == ["higher", "undecided"]
    assert [r["p_holm"] for r in family(contrasts, seeds)] == pytest.approx([0.02, 0.03])
    with pytest.raises(ValueError, match="in a family of 1"):
        family(contrasts, seeds, size=1)


def test_the_weight_functions_equal_the_statistics_on_repeated_rows() -> None:
    """D045: whole-number weights give the statistic of the rows repeated by their counts."""
    y, p = tied_rows(1_000, 17)
    w = np.random.default_rng(18).integers(0, 3, 1_000).astype(np.float64)
    rows = np.repeat(np.arange(1_000), w.astype(np.int64))
    q = p.astype(np.float64)
    with np.errstate(divide="ignore"):
        loss = -np.mean(np.where(y[rows] == 1, np.log(q[rows]), np.log1p(-q[rows])))
    assert log_loss_function(y, p)(w) == pytest.approx(loss, rel=1e-12)
    ratio = np.mean(q[rows]) / np.mean(y[rows])
    assert mean_ratio_function(y, p)(w) == pytest.approx(ratio, rel=1e-12)
    assert log_loss_function(y, p)(None) == log_loss(y, p)


def test_a_family_reports_interval_mdd_and_the_seed_rule() -> None:
    replicates = shifted(-0.2, 0.05, 0)
    (record,) = family([Contrast(-0.2, replicates)], [[-0.2, -0.1, 0.01, -0.2, -0.3]])
    assert record["interval_95"] == list(percentile_interval(replicates))
    assert record["mdd"] == mdd(replicates)
    assert record["seed_rule"] is False and record["label"] == "undecided"
    assert "within_3_percent" not in record
    # LR against nothing with a network: the seed rule does not apply.
    (lr,) = family([Contrast(-0.2, replicates)], [None])
    assert lr["seed_rule"] is None and lr["label"] == "lower"


def test_seed_0_must_be_the_point_value() -> None:
    with pytest.raises(ValueError, match="not the point value"):
        family([Contrast(0.5, shifted(0.5, 0.1, 0))], [[0.4, 0.5, 0.5, 0.5, 0.5]])


def test_the_point_value_of_u_second_fixes_the_form_of_every_replicate() -> None:
    first, second = arr(110, 60, 20, 90), arr(100, 50, -10, 0.5)
    relative = utility_contrast(110, 100, first, second)
    assert relative.relative and relative.value == pytest.approx(0.1)
    np.testing.assert_allclose(relative.replicates, [0.1, 0.2, -3.0, 179.0])
    assert relative.second_not_positive == 1
    # U(second) at or below 0: absolute in every replicate, even where U(second) > 0.
    absolute = utility_contrast(5, -5, first, second)
    assert not absolute.relative and absolute.value == 10
    np.testing.assert_array_equal(absolute.replicates, first - second)
    assert absolute.second_not_positive == 1
    assert utility_contrast(5, 0, first, second).relative is False


def test_an_absolute_utility_contrast_has_no_band() -> None:
    small = shifted(0.001, 0.0005, 0)
    c = utility_contrast(0.001, 0.0, small, np.zeros(2_000))
    (record,) = family([c], [[0.001] * 5])
    assert "within_3_percent" not in record and record["replicates_second_not_positive"] == 2_000
    assert record["label"] == "higher"


def test_an_auc_contrast_is_the_difference() -> None:
    c = difference(0.7, 0.65, arr(0.71, 0.69), arr(0.64, 0.66))
    assert c.value == pytest.approx(0.05) and not c.relative and c.second_not_positive is None
    np.testing.assert_allclose(c.replicates, [0.07, 0.03])


# Speed, outside CI: pytest -m slow.


@pytest.mark.slow
def test_2000_weighted_auc_replicates_on_test_size_take_under_10_minutes() -> None:
    # 3,537,873 test rows, 44,786 CTCVR positives, 700 campaigns (PREREGISTRATION 10).
    rng = np.random.default_rng(16)
    n = 3_537_873
    campaign: IntArray = rng.integers(0, 700, n)
    y = (rng.random(n) < 44_786 / n).astype(np.int8)
    p = rng.random(n, dtype=np.float32)
    start = time.perf_counter()
    weighted = auc_function(y, p)
    values = campaign_replicates(campaign, lambda w: [weighted(w)])
    seconds = time.perf_counter() - start
    print(f"2,000 weighted AUC replicates on {n:,} rows: {seconds:.1f} s")
    assert values.shape == (2_000, 1)
    assert seconds < 600
