"""The lambda fit, bid factor and attribution weights of the anchor bidders (METHODS 5.1, 8).

Each function computes what the notebook computes in cells 7, 15, 18 and 20, vectorised. The
labels are `counts.last_click` (LCB) and the `attribution` column (AB).
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize

from bidding_lab.counts import SECONDS_PER_DAY, IntArray
from bidding_lab.utility import FloatArray, row_order_sum

# Cell 19: learn_attribution_model(df, 21, 20) fits on days 21 - 20 to 20.
LAMBDA_DAYS = range(1, 21)
# Cell 15: minimize(attr_nllh, 1e-3, method='L-BFGS-B', jac=attr_nllh_grad,
# options={'disp': True, 'maxiter': 20}, bounds=((1e-15, 1e-4),)).
LAMBDA_START = 1e-3
LAMBDA_BOUNDS = (1e-15, 1e-4)
LAMBDA_MAXITER = 20
# The bracket of the root of the exact derivative; the derivative increases in lambda.
MLE_BRACKET = (1e-12, 1e-2)
NO_DELAY = -1

Gradient = Callable[[float, FloatArray, FloatArray], float]


def delay(conversion: IntArray, conversion_timestamp: IntArray, timestamp: IntArray) -> IntArray:
    """The notebook's gap_click_sale (cell 7): the time from the row to its conversion on rows
    with `conversion = 1`, -1 on the others."""
    x: IntArray = np.where(conversion == 1, conversion_timestamp - timestamp, NO_DELAY)
    return x


@dataclass(frozen=True)
class LambdaRows:
    x: FloatArray  # delay in seconds, positive, in row order
    a: FloatArray  # attribution, 0 or 1
    rows: int  # last-click rows of days 1 to 20
    not_positive: int  # of these, rows with a delay of 0 or less, left out (S5b)


def lambda_rows(
    timestamp: IntArray,
    click_pos: IntArray,
    click_nb: IntArray,
    conversion: IntArray,
    conversion_timestamp: IntArray,
    attribution: IntArray,
) -> LambdaRows:
    """The rows of the lambda fit, days 1 to 20 and `click_pos = click_nb - 1` (cell 15),
    without the rows whose delay is not positive, where the objective has no value
    (PREREGISTRATION S5b).
    """
    day = timestamp // SECONDS_PER_DAY
    fit = (day >= LAMBDA_DAYS.start) & (day < LAMBDA_DAYS.stop) & (click_pos == click_nb - 1)
    x = delay(conversion, conversion_timestamp, timestamp)[fit]
    positive = x > 0
    return LambdaRows(
        x=x[positive].astype(np.float64),
        a=attribution[fit][positive].astype(np.float64),
        rows=int(fit.sum()),
        not_positive=int((~positive).sum()),
    )


def attr_nllh(lam: float, x: FloatArray, a: FloatArray) -> float:
    """The notebook's objective (cell 15): the mean of `lambda x` on rows with `a = 1` and of
    `-log(1 - exp(-lambda x))` on the others, added in row order as its loop adds them."""
    terms = lam * x
    other = a != 1
    terms[other] = -np.log(1 - np.exp(-lam * x[other]))
    return row_order_sum(terms) / x.size


def attr_nllh_grad(lam: float, x: FloatArray, a: FloatArray) -> float:
    """The notebook's gradient function (cell 15), `mean[a x / (1 - exp(-lambda x))]`.

    It is not the derivative of `attr_nllh` (METHODS 5.1); the registered lambda uses it unchanged.
    """
    return row_order_sum(x * a / (1 - np.exp(-lam * x))) / x.size


def attr_nllh_exact_grad(lam: float, x: FloatArray, a: FloatArray) -> float:
    """The derivative of `attr_nllh`, `mean[a x - (1 - a) x e / (1 - e)]` with
    `e = exp(-lambda x)`."""
    e = np.exp(-lam * x)
    return row_order_sum(a * x - (1 - a) * x * e / (1 - e)) / x.size


@dataclass(frozen=True)
class LambdaFit:
    lam: float
    nit: int
    nfev: int
    status: int
    message: str
    evaluated: tuple[float, ...]  # every lambda at which the objective was evaluated, in order


def fit_lambda(x: FloatArray, a: FloatArray, jac: Gradient = attr_nllh_grad) -> LambdaFit:
    """The notebook's optimize_lambda (cell 15): L-BFGS-B on `attr_nllh` from 1e-3 within
    [1e-15, 1e-4], at most 20 iterations, with the gradient function `jac`.

    scipy clips the start to the bounds, so the first lambda evaluated is 1e-4. The notebook's
    option `disp` printed progress only; scipy 1.18.1 warns that it is unknown, so it is left out.
    With `jac=attr_nllh_grad` this is the registered lambda; with `attr_nllh_exact_grad`, the same
    call with the exact derivative, reported beside it (METHODS 5.1).
    """
    if x.size == 0:
        raise ValueError("no rows to fit lambda on")
    evaluated: list[float] = []

    def objective(lam: FloatArray) -> float:
        evaluated.append(float(lam[0]))
        return attr_nllh(float(lam[0]), x, a)

    def gradient(lam: FloatArray) -> FloatArray:
        return np.array([jac(float(lam[0]), x, a)])

    result = minimize(
        objective,
        LAMBDA_START,
        method="L-BFGS-B",
        jac=gradient,
        options={"maxiter": LAMBDA_MAXITER},
        bounds=(LAMBDA_BOUNDS,),
    )
    return LambdaFit(
        lam=float(result.x[0]),
        nit=int(result.nit),
        nfev=int(result.nfev),
        status=int(result.status),
        message=str(result.message),
        evaluated=tuple(evaluated),
    )


@dataclass(frozen=True)
class RootFit:
    lam: float
    iterations: int
    function_calls: int
    converged: bool
    flag: str


def mle_fit(x: FloatArray, a: FloatArray) -> RootFit:
    """`mle_lambda` with brentq's fields: iterations, function calls, whether it converged."""
    low, high = MLE_BRACKET
    if not attr_nllh_exact_grad(low, x, a) < 0 < attr_nllh_exact_grad(high, x, a):
        raise ValueError(f"the exact derivative does not change sign on [{low}, {high}]")
    root, info = brentq(
        attr_nllh_exact_grad, low, high, args=(x, a), xtol=1e-18, rtol=1e-14, full_output=True
    )
    return RootFit(
        lam=float(root),
        iterations=int(info.iterations),
        function_calls=int(info.function_calls),
        converged=bool(info.converged),
        flag=str(info.flag),
    )


def mle_lambda(x: FloatArray, a: FloatArray) -> float:
    """The root of the exact derivative by brentq: the lambda that minimises `attr_nllh`, the
    maximum-likelihood lambda, reported beside the registered lambda.

    The objective is convex in lambda, so a root in the bracket is its only minimum. Raises when the
    derivative does not change sign over the bracket.
    """
    return mle_fit(x, a).lam


def bid_factor(t: FloatArray, lam: float) -> FloatArray:
    """Cell 20: `bf = 1 - exp(-lambda t)` on rows with an earlier click (`t >= 0`), 1 on the others.

    The notebook multiplies `exp(-lambda t)` by the mask `t >= 0`; this gives the same numbers
    without evaluating `exp` at negative `t`.
    """
    bf: FloatArray = np.where(t >= 0, 1 - np.exp(-lam * np.maximum(t, 0)), 1.0)
    return bf


def attribution_weights(
    conversion_id: IntArray, attribution: IntArray, bf: FloatArray, normalize: bool
) -> FloatArray:
    """Cell 18's compute_aa_attributions on the rows given: on rows with `attribution = 1`, the
    row's `bf` divided by the sum of `bf` over the rows of its `conversion_id` (0 if that sum is
    0) when `normalize`, the row's `bf` otherwise; 0 on every other row.

    The sums add each conversion's rows in row order; the notebook adds them in timestamp order.
    """
    weights = np.zeros(bf.size, dtype=np.float64)
    attributed = attribution == 1
    if not normalize:
        weights[attributed] = bf[attributed]
        return weights
    _, group = np.unique(conversion_id[attributed], return_inverse=True)
    sums = np.bincount(group, weights=bf[attributed])[group]
    normed = np.zeros(sums.size, dtype=np.float64)
    np.divide(bf[attributed], sums, out=normed, where=sums > 0)
    weights[attributed] = normed
    return weights
