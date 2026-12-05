"""Utilities of bids replayed on logged auctions (METHODS 8; the notebook's cell 24).

Row `i` has value `v = cpo`, price `c = cost`, prediction `p` and attribution `a`; the bid is
`p v` and the auction is won when the bid is above the price. Functions return one utility per
row; registered totals are `row_order_sum` of them.
"""

import numpy as np
import numpy.typing as npt
from scipy.special import gammainc

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


def row_order_sum(values: FloatArray) -> float:
    """The sum of `values` added one after another in row order (METHODS 1).

    numpy's `sum` adds pairwise, so its last bits depend on the array's length and layout; the
    notebook's loops add in row order.
    """
    if values.size == 0:
        return 0.0
    return float(np.cumsum(values, dtype=np.float64)[-1])


def won(p: FloatArray, v: FloatArray, c: FloatArray) -> BoolArray:
    """The bid `p v` wins when it is above the price `c`; a tie is lost (METHODS 8)."""
    result: BoolArray = p * v > c
    return result


def empirical_utility(a: FloatArray, v: FloatArray, c: FloatArray, p: FloatArray) -> FloatArray:
    """Utility at beta = infinity: `a v - c` on won rows, 0 on lost rows (the paper, Eq. 7 and 8).

    The notebook returns `a v` and `-c` on won rows apart and adds them; the sum per row is the
    same number.
    """
    utility: FloatArray = np.where(won(p, v, c), a * v - c, 0.0)
    return utility


def expected_utility(
    a: FloatArray, v: FloatArray, c: FloatArray, p: FloatArray, beta: float
) -> FloatArray:
    """Expected utility at a finite beta (the paper, Eq. 9 and 10).

    The price is drawn from a Gamma distribution with shape `beta c + 1` and rate beta, so the
    expectation of `(a v - price) 1[p v > price]` is
    `a v P(beta c + 1, beta p v) - ((beta c + 1) / beta) P(beta c + 2, beta p v)`,
    with `P` the regularised lower incomplete gamma function. The expression is the notebook's
    `expected_utility`, operation for operation.

    Raises where the expression has no value and scipy would return NaN or a limit: a shape
    `beta c + 1` at or below 0 (no Gamma distribution), or a negative bid `beta p v`.
    """
    if not 0 < beta < np.inf:
        raise ValueError(f"beta {beta}: expected a finite positive value; use empirical_utility")
    shape = beta * c + 1
    if (shape <= 0).any():
        n = int((shape <= 0).sum())
        raise ValueError(f"{n} rows with cost at or below -1/beta: the Gamma shape is not positive")
    if (beta * p * v < 0).any():
        n = int((beta * p * v < 0).sum())
        raise ValueError(f"{n} rows with a negative bid: P(k, x) has no value for x < 0")
    utility: FloatArray = a * v * gammainc(beta * c + 1, beta * p * v) - (
        (beta * c + 1) / beta
    ) * gammainc(beta * c + 2, beta * p * v)
    return utility
