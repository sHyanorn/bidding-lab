import numpy as np
import pytest
from scipy import stats
from scipy.integrate import quad
from scipy.special import gammainc

from bidding_lab.utility import (
    FloatArray,
    empirical_utility,
    expected_utility,
    row_order_sum,
    won,
)


def arr(*values: float) -> FloatArray:
    return np.array(values, dtype=np.float64)


def test_row_order_sum_adds_in_row_order() -> None:
    # Each 1 added to 1e16 one at a time rounds away (the spacing there is 2); numpy's pairwise
    # sum adds the ones to each other first and keeps 14 of them.
    values = arr(1e16, *[1.0] * 15)
    assert row_order_sum(values) == 1e16
    assert float(np.sum(values)) == 1e16 + 14
    assert row_order_sum(arr()) == 0.0


def test_empirical_utility_on_hand_rows() -> None:
    # (a, v, c, p): won with a = 1; won with a = 0; a tie p v = c, lost; a bid below the price;
    # a negative price, won by a bid of 0.
    a = arr(1, 0, 1, 1, 0)
    v = arr(4, 4, 4, 4, 4)
    c = arr(1.5, 1.5, 2, 1.5, -0.5)
    p = arr(0.5, 0.5, 0.5, 0.25, 0)
    assert won(p, v, c).tolist() == [True, True, False, False, True]
    assert empirical_utility(a, v, c, p).tolist() == [2.5, -1.5, 0.0, 0.0, 0.5]


def integrated(a: float, v: float, c: float, p: float, beta: float) -> float:
    """Eq. 9 by quadrature: the integral of (a v - x) over prices x from 0 to the bid p v, x drawn
    from Gamma(shape beta c + 1, rate beta); in y = beta x the price is a standard Gamma."""
    k = beta * c + 1
    bid = beta * p * v

    def integrand(y: float) -> float:
        return float((a * v - y / beta) * stats.gamma.pdf(y, k))

    # Nearly all the mass lies below k + 40: integrate it apart so that quad does not miss it.
    split = min(bid, k + 40)
    total = float(quad(integrand, 0, split, epsabs=0, epsrel=1e-13, limit=200)[0])
    if bid > split:
        total += float(quad(integrand, split, bid, epsabs=0, epsrel=1e-13, limit=200)[0])
    return total


@pytest.mark.parametrize("a", [0.0, 1.0])
@pytest.mark.parametrize("c", [0.0, 0.002, -0.0005])
@pytest.mark.parametrize("bid", [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3])
def test_expected_utility_is_eq_9_integrated(a: float, c: float, bid: float) -> None:
    # beta = 1000 (registered); bid is beta p v; shapes 1, 3 and 0.5.
    beta, p = 1000.0, 0.05
    v = bid / (beta * p)
    closed = expected_utility(arr(a), arr(v), arr(c), arr(p), beta)[0]
    assert closed == pytest.approx(integrated(a, v, c, p, beta), rel=1e-9)


def notebook_empirical_utility(
    a: FloatArray, v: FloatArray, c: FloatArray, p: FloatArray
) -> tuple[FloatArray, FloatArray]:
    # Cell 24; `dtype=np.int` was numpy's alias of int, removed in numpy 1.24.
    won = np.array(p * v > c, dtype=int)
    return (a * v) * won, -c * won


def notebook_expected_utility(
    a: FloatArray, v: FloatArray, c: FloatArray, p: FloatArray, beta: float = 1000
) -> FloatArray:
    # Cell 24.
    result: FloatArray = a * v * gammainc(beta * c + 1, beta * p * v) - (
        (beta * c + 1) / beta
    ) * gammainc(beta * c + 2, beta * p * v)
    return result


def test_utilities_equal_the_notebooks_expressions() -> None:
    rng = np.random.default_rng(0)
    n = 10_000
    a = rng.random(n) * (rng.random(n) < 0.3)
    v = rng.random(n) * 10
    c = rng.random(n) * 1e-2 - 5e-4
    p = rng.random(n) * 1e-2
    c[:100] = p[:100] * v[:100]  # ties
    revenue, cost = notebook_empirical_utility(a, v, c, p)
    assert np.array_equal(empirical_utility(a, v, c, p), revenue + cost)
    for beta in (1000.0, 10.0):
        assert np.array_equal(
            expected_utility(a, v, c, p, beta), notebook_expected_utility(a, v, c, p, beta)
        )


@pytest.mark.parametrize("c", [-0.0011, -0.001])
def test_a_shape_at_or_below_0_raises(c: float) -> None:
    # -0.0011 gives shape -0.1, where scipy returns NaN; -0.001 gives shape 0, where scipy
    # returns 1, the limit of a price fixed at 0. Neither is a Gamma distribution.
    with pytest.raises(ValueError, match="1 rows with cost at or below -1/beta"):
        expected_utility(arr(1, 1), arr(1, 1), arr(0, c), arr(0.5, 0.5), 1000.0)
    expected_utility(arr(1), arr(1), arr(-0.0009), arr(0.5), 1000.0)


@pytest.mark.parametrize("beta", [np.inf, 0.0])
def test_expected_utility_takes_a_finite_positive_beta(beta: float) -> None:
    with pytest.raises(ValueError, match="expected a finite positive value"):
        expected_utility(arr(1), arr(1), arr(0), arr(0.5), beta)


def test_a_negative_bid_raises() -> None:
    # cpo below 0 gives a negative bid, where scipy returns NaN; a bid of 0 gives 0.
    with pytest.raises(ValueError, match="1 rows with a negative bid"):
        expected_utility(arr(1, 1), arr(-1, 1), arr(0, 0), arr(0.5, 0.5), 1000.0)
    assert expected_utility(arr(1), arr(0), arr(0), arr(0.5), 1000.0).tolist() == [0.0]
