from typing import Any

import numpy as np
import pytest
from scipy.optimize import minimize

from bidding_lab import attribution
from bidding_lab.attribution import (
    attr_nllh,
    attr_nllh_exact_grad,
    attr_nllh_grad,
    attribution_weights,
    bid_factor,
    fit_lambda,
    lambda_rows,
    mle_lambda,
)
from bidding_lab.counts import IntArray
from bidding_lab.utility import FloatArray

DAY = 86_400


def arr(*values: float) -> FloatArray:
    return np.array(values, dtype=np.float64)


def ints(*values: int) -> IntArray:
    return np.array(values, dtype=np.int64)


def model_rows(n: int, lam: float, mean_days: float, seed: int) -> tuple[FloatArray, FloatArray]:
    """Delays and labels from the notebook's model: P(a = 1 | x) = exp(-lam x)."""
    rng = np.random.default_rng(seed)
    x = rng.exponential(mean_days * DAY, n) + 1.0
    a = (rng.random(n) < np.exp(-lam * x)).astype(np.float64)
    return x, a


# Cell 15 as written, with its loops.
def notebook_attr_nllh(l: FloatArray, x: FloatArray, y: FloatArray) -> float:  # noqa: E741
    loss = 0.0
    lamb = l[0]
    n = x.shape[0]
    for i in range(n):
        if y[i] == 1:
            loss += lamb * x[i]
        else:
            loss -= np.log(1 - np.exp(-lamb * x[i]))
    return float(loss / float(n))


def notebook_attr_nllh_grad(l: FloatArray, x: FloatArray, y: FloatArray) -> FloatArray:  # noqa: E741
    grad = 0.0
    lamb = l[0]
    n = x.shape[0]
    for i in range(n):
        grad += x[i] * y[i] / (1 - np.exp(-lamb * x[i]))
    return np.array([grad / float(n)])


@pytest.mark.parametrize("lam", [1e-15, 1e-9, 6.25e-6, 1e-4])
def test_objective_and_gradient_equal_cell_15(lam: float) -> None:
    # Integer delays up to 30 days; at 1e-15, 1 - exp(-lam x) keeps few digits, so the more
    # accurate log(-expm1(-lam x)) in place of the notebook's log(1 - exp(-lam x)) changes the
    # objective.
    rng = np.random.default_rng(2)
    x = rng.integers(1, 30 * DAY, 2_000).astype(np.float64)
    a = (rng.random(2_000) < np.exp(-6.25e-6 * x)).astype(np.float64)
    assert attr_nllh(lam, x, a) == pytest.approx(notebook_attr_nllh(arr(lam), x, a), rel=1e-12)
    expected = notebook_attr_nllh_grad(arr(lam), x, a)[0]
    assert attr_nllh_grad(lam, x, a) == pytest.approx(expected, rel=1e-12)


def test_objective_and_gradients_add_in_row_order() -> None:
    # At lambda = 100 each term is exact: lambda x on rows with a = 1, and x / (1 - exp(-100 x))
    # = x since exp(-100 x) is below half an ulp of 1. Added in row order, each later term
    # rounds away against the first (spacings 2048 at 1e19, 16 at 1e17); numpy's pairwise mean
    # adds them to each other first and keeps part of them.
    x = arr(1e17, *[5.0] * 15)
    a = np.ones(16)
    assert attr_nllh(100.0, x, a) == 1e19 / 16 != float(np.mean(100.0 * x))
    assert attr_nllh_grad(100.0, x, a) == 1e17 / 16 != float(np.mean(x))
    assert attr_nllh_exact_grad(100.0, x, a) == 1e17 / 16


@pytest.mark.parametrize("lam", [2e-6, 3e-5])
def test_the_exact_derivative_is_the_objectives_and_the_notebooks_function_is_not(
    lam: float,
) -> None:
    # Away from the minimum near 6.25e-6, where the derivative is 0 and a relative test fails.
    x, a = model_rows(20_000, 6.25e-6, 1.0, seed=3)
    h = lam * 1e-4
    central = (attr_nllh(lam + h, x, a) - attr_nllh(lam - h, x, a)) / (2 * h)
    assert attr_nllh_exact_grad(lam, x, a) == pytest.approx(central, rel=1e-6)
    assert attr_nllh_grad(lam, x, a) != pytest.approx(central, rel=0.1)


def test_fit_lambda_makes_the_notebooks_call(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        return minimize(*args, **kwargs)

    monkeypatch.setattr(attribution, "minimize", spy)
    x, a = model_rows(500, 6.25e-6, 1.0, seed=4)
    fit = fit_lambda(x, a)
    ((args, kwargs),) = calls
    assert args[1] == 1e-3
    assert kwargs["method"] == "L-BFGS-B"
    assert kwargs["bounds"] == ((1e-15, 1e-4),)
    assert kwargs["options"] == {"maxiter": 20}
    assert kwargs["jac"](arr(3e-6))[0] == attr_nllh_grad(3e-6, x, a)
    assert args[0](arr(3e-6)) == attr_nllh(3e-6, x, a)
    # The start 1e-3 lies above the upper bound; scipy clips it to 1e-4.
    assert fit.evaluated[0] == 1e-4
    assert fit.nfev == len(fit.evaluated)


# The next two tests pin scipy 1.18.1, the registered version (PREREGISTRATION 13). The points
# evaluated come from scipy's L-BFGS-B line search and its handling of the bounds; another scipy
# may change them, and with them the registered lambda, so a change of scipy fails here instead
# of passing unseen.
def test_the_notebooks_call_returns_a_sixteenth_of_the_upper_bound() -> None:
    # The notebook's gradient function is positive for every lambda, so the search only moves
    # down from 1e-4: a step to the lower bound, then four halvings of 1e-4 with three
    # evaluations each. With a true lambda of 6.25e-6 it stops at 1e-4 / 2^4 to within 1e-9
    # (each point carries the rounding of the steps before it), the paper's "about 6.25e-6"
    # (page 9).
    x, a = model_rows(200_000, 6.25e-6, 1.0, seed=1)
    fit = fit_lambda(x, a)
    halvings = [1e-4 / 2**k for k in (1, 1, 1, 2, 2, 2, 3, 3, 3, 4)]
    assert list(fit.evaluated) == pytest.approx([1e-4, 1e-15, 1e-4, *halvings], rel=1e-9, abs=0)
    assert fit.evaluated[0] == 1e-4
    assert fit.lam == fit.evaluated[-1]
    assert fit.nfev == 13
    assert fit.nit == 1
    # The same call with the exact derivative stops early, above the maximum-likelihood lambda:
    # its projected gradient is below scipy's default gtol of 1e-5 at every lambda under 1e-5.
    exact = fit_lambda(x, a, jac=attr_nllh_exact_grad)
    assert exact.lam > 1.1 * mle_lambda(x, a)


def test_the_notebooks_call_can_return_the_lower_bound() -> None:
    # A true lambda of 3e-6 with a mean delay of one day: the first step to 1e-15 is kept.
    x, a = model_rows(200_000, 3e-6, 1.0, seed=1)
    fit = fit_lambda(x, a)
    assert fit.lam == 1e-15
    assert fit.evaluated == (1e-4, 1e-15)


def test_mle_lambda_is_the_root_of_the_exact_derivative() -> None:
    x, a = model_rows(200_000, 6.25e-6, 1.0, seed=1)
    mle = mle_lambda(x, a)
    assert attr_nllh_exact_grad(mle * (1 - 1e-9), x, a) < 0
    assert attr_nllh_exact_grad(mle * (1 + 1e-9), x, a) > 0
    assert mle == pytest.approx(6.25e-6, rel=0.01)
    assert attr_nllh(mle, x, a) < attr_nllh(fit_lambda(x, a).lam, x, a)


def test_mle_lambda_without_both_labels_raises() -> None:
    x = arr(10.0, 20.0)
    with pytest.raises(ValueError, match="does not change sign"):
        mle_lambda(x, arr(1, 1))


def test_lambda_rows_take_last_clicks_of_days_1_to_20_with_a_positive_delay() -> None:
    #   timestamp, click_pos, click_nb, conversion, conversion_timestamp, attribution
    rows = [
        (DAY - 1, 0, 1, 1, DAY + 10, 1),  # day 0: not a fit day
        (DAY, 1, 2, 1, DAY + 10, 1),  # day 1, kept, x = 10
        (21 * DAY - 1, 0, 1, 1, 21 * DAY + 5, 0),  # day 20, kept, x = 6
        (21 * DAY, 0, 1, 1, 21 * DAY + 5, 1),  # day 21: not a fit day
        (5 * DAY, 0, 2, 1, 5 * DAY + 7, 1),  # not the last click
        (5 * DAY, 0, 1, 1, 5 * DAY, 1),  # x = 0, left out (S5b)
        (5 * DAY, 0, 1, 0, -1, 0),  # no conversion: x = -1, left out (S5b)
        (5 * DAY, 0, 1, 1, 5 * DAY - 3, 1),  # x = -3, left out (S5b)
        (0, 0, 1, 1, 0, 1),  # day 0 with x = 0: not counted
    ]
    columns = [ints(*column) for column in zip(*rows, strict=True)]
    fit = lambda_rows(*columns)
    assert fit.x.tolist() == [10.0, 6.0]
    assert fit.a.tolist() == [1.0, 0.0]
    assert fit.rows == 5
    assert fit.not_positive == 3


def test_bid_factor_without_an_earlier_click_at_0_and_after_a_day() -> None:
    lam = 6.25e-6
    bf = bid_factor(arr(-1, 0, DAY), lam)
    assert bf.tolist() == [1.0, 0.0, pytest.approx(1 - np.exp(-0.54), rel=1e-15)]


def test_bid_factor_equals_cell_20() -> None:
    rng = np.random.default_rng(5)
    t = rng.integers(0, 30 * DAY, 1_000).astype(np.float64)
    t[::7] = -1
    t[::11] = 0
    for lam in (1e-15, 6.25e-6, 1e-4):
        attr_pred = np.exp(-lam * t)
        attr_pred *= (t >= 0).astype(float)
        assert np.array_equal(bid_factor(t, lam), 1 - attr_pred)


def test_attribution_weights_on_hand_conversions() -> None:
    conversion_id = ints(7, 9, 7, 7, 9, 7, 3, 3, -1)
    attributed = ints(1, 1, 1, 0, 1, 1, 1, 1, 0)
    bf = arr(0.1, 0.4, 0.15, 0.9, 0.0, 0.25, 0.0, 0.0, 0.5)
    normed = attribution_weights(conversion_id, attributed, bf, normalize=True)
    # Conversion 7: 0.1, 0.15 and 0.25 over their sum 0.5; its unattributed row gets 0.
    # Conversion 9: 0.4 and 0 over 0.4. Conversion 3: every factor 0, so 0.
    assert normed.tolist() == pytest.approx([0.2, 1.0, 0.3, 0, 0, 0.5, 0, 0, 0], abs=1e-15)
    raw = attribution_weights(conversion_id, attributed, bf, normalize=False)
    assert raw.tolist() == [0.1, 0.4, 0.15, 0, 0, 0.25, 0, 0, 0]


def random_conversions(n: int, seed: int) -> tuple[IntArray, IntArray, IntArray, FloatArray]:
    rng = np.random.default_rng(seed)
    timestamp = np.sort(rng.integers(0, 30 * DAY, n))
    conversion_id = rng.integers(0, 800, n)
    attributed = (rng.random(n) < 0.6).astype(np.int64)
    t = rng.integers(-1, 10 * DAY, n).astype(np.float64)
    t[rng.random(n) < 0.1] = 0
    t[::13] = -1
    t[conversion_id < 10] = 0  # conversions whose factors are all 0
    return timestamp, conversion_id, attributed, bid_factor(t, 6.25e-6)


def test_normalised_weights_sum_to_1_per_conversion() -> None:
    _, conversion_id, attributed, bf = random_conversions(5_000, seed=6)
    weights = attribution_weights(conversion_id, attributed, bf, normalize=True)
    on = attributed == 1
    sums = np.bincount(conversion_id[on], weights=weights[on], minlength=800)
    bf_sums = np.bincount(conversion_id[on], weights=bf[on], minlength=800)
    present = np.bincount(conversion_id[on], minlength=800) > 0
    assert (bf_sums[:10] == 0).all()
    np.testing.assert_allclose(sums[present & (bf_sums > 0)], 1.0, rtol=1e-14)
    assert (sums[present & (bf_sums == 0)] == 0).all()
    assert (weights[~on] == 0).all()


def notebook_aa_attributions(
    conversion_id: IntArray,
    timestamp: IntArray,
    attributed: IntArray,
    bf: FloatArray,
    normalize: bool,
) -> FloatArray:
    # Cell 18, with pandas' groupby replaced by lists of each conversion's rows in row order.
    by_conversion: dict[int, list[tuple[int, int, int, float]]] = {}
    for i in np.flatnonzero(attributed == 1):
        row = (int(conversion_id[i]), int(timestamp[i]), int(i), float(bf[i]))
        by_conversion.setdefault(row[0], []).append(row)
    new_clicks_data = []
    for evts in by_conversion.values():
        sorted_clicks = sorted(evts, key=lambda x: x[1])
        bf_pred = [_[3] for _ in sorted_clicks]
        sum_bf = np.sum(bf_pred)
        for pos, (_, _, idx_, _bf) in enumerate(sorted_clicks):
            aa_attr = bf_pred[pos]
            if normalize:
                if sum_bf > 0.0:
                    aa_attr /= sum_bf
                else:
                    aa_attr = 0.0
            new_clicks_data.append((idx_, aa_attr))
    joined = np.zeros(bf.size)
    for idx_, aa_attr in new_clicks_data:
        joined[idx_] = aa_attr
    return joined


@pytest.mark.parametrize("normalize", [True, False])
def test_attribution_weights_equal_cell_18(normalize: bool) -> None:
    # The notebook adds each conversion's factors with numpy's pairwise sum, here in row order
    # (the rows are in timestamp order); the last bits may differ when a conversion has 8 rows
    # or more.
    timestamp, conversion_id, attributed, bf = random_conversions(5_000, seed=7)
    expected = notebook_aa_attributions(conversion_id, timestamp, attributed, bf, normalize)
    weights = attribution_weights(conversion_id, attributed, bf, normalize)
    np.testing.assert_allclose(weights, expected, rtol=1e-14, atol=0)
