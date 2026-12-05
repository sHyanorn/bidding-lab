import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest
import scipy.sparse as sp
from scipy.optimize import fmin_l_bfgs_b

from bidding_lab import anchor, cli, versions
from bidding_lab.anchor import (
    SERIES,
    AnchorJob,
    Attributed,
    Days,
    RowOrderTotal,
    Stage,
    anchor_label,
    calibrate,
    calibrated_bids,
    campaign_draws,
    day_weights,
    fit_lambdas,
    lambda_flag,
    loss_0_19,
    normaliser_counts,
    percentile_interval,
    registered_model,
    replicate_sums,
    row_draws,
    run_anchor,
    statistics,
)
from bidding_lab.attribution import (
    attr_nllh_exact_grad,
    bid_factor,
    fit_lambda,
    lambda_rows,
    mle_lambda,
)
from bidding_lab.checks import DEV_FILE, STUDY_COLUMNS, run_checks
from bidding_lab.counts import IntArray, count_days, last_click
from bidding_lab.data import FILE_NAME, ChecksumMismatch, sha256_file
from bidding_lab.hashing import hash_fields
from bidding_lab.synthetic import DEFAULTS, random_rows, write_tsv_gz
from bidding_lab.utility import FloatArray, empirical_utility, expected_utility, row_order_sum

DAY = 86_400
SHA = "ab" * 32
COMMIT = "c0" * 20
GIB = 1 << 30


def arr(*values: float) -> FloatArray:
    return np.array(values, dtype=np.float64)


def ints(*values: int) -> IntArray:
    return np.array(values, dtype=np.int64)


def anchor_rows(n: int, seed: int) -> list[dict[str, int | float]]:
    """Random rows over 30 days; conversions of up to three rows share an id and an attribution,
    so attribution weights divide by sums over several rows and days."""
    rows = random_rows(n, n_days=30, seed=seed)
    converted = [r for r in rows if r.get("conversion") == 1]
    for k, r in enumerate(converted):
        first = converted[k - k % 3]
        r["conversion_id"] = first["conversion_id"]
        r["attribution"] = first["attribution"]
    return rows


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """R2's two files written from a synthetic 30-day archive, its record and its rows."""
    root = tmp_path_factory.mktemp("anchor")
    data = root / "data"
    data.mkdir()
    rows = anchor_rows(6_000, seed=11)
    archive = data / FILE_NAME
    write_tsv_gz(archive, rows)
    record = run_checks(
        archive, data, {"sha256": SHA, "days": count_days(archive)}, SHA, {}, COMMIT
    )
    (root / "checks.json").write_text(json.dumps(record), encoding="utf-8")
    kept = [r for r in rows if int(r["timestamp"]) < 29 * DAY]
    columns = {
        name: np.array([r.get(name, DEFAULTS[name]) for r in kept]) for name in STUDY_COLUMNS
    }
    return {"root": root, "data": data, "checks": record, "columns": columns}


def files(synthetic: dict[str, Any]) -> list[Path]:
    data: Path = synthetic["data"]
    return [data / DEV_FILE, *sorted((data / "test").glob("*.parquet"))]


def job(synthetic: dict[str, Any], **changes: Any) -> AnchorJob:
    values: dict[str, Any] = {
        "paths": tuple(str(p) for p in files(synthetic)),
        "test_days": (22, 23),
        "bits": 10,
        "lam": 1e-5,
        "lam_mle": 2e-5,
        "variants": True,
        "registered": True,
        "threads": 2,
        "memory_limit": 16 * GIB,
        "replicates": 40,
    }
    return AnchorJob(**(values | changes))


@pytest.fixture(scope="module")
def run(synthetic: dict[str, Any]) -> dict[str, Any]:
    return run_anchor(job(synthetic), Stage())


def all_lists(value: Any) -> list[list[Any]]:
    if isinstance(value, dict):
        return [x for v in value.values() for x in all_lists(v)]
    if isinstance(value, list):
        return [value, *(x for v in value for x in all_lists(v))]
    return []


# Reading the files.


@pytest.mark.parametrize("day", [21, 22, 28])
def test_windows_hold_the_rows_of_days_d_minus_21_to_d_minus_1_in_file_order(
    synthetic: dict[str, Any], day: int
) -> None:
    days = Days(files(synthetic))
    c = synthetic["columns"]
    in_window = (c["timestamp"] // DAY >= day - 21) & (c["timestamp"] // DAY <= day - 1)
    for name in ("timestamp", "campaign", "cat8", "cost"):
        np.testing.assert_array_equal(days.column(name, day - 21, day - 1), c[name][in_window])
    assert days.count(day - 21, day - 1) == int(in_window.sum())
    np.testing.assert_array_equal(
        days.column("timestamp", day, day), c["timestamp"][c["timestamp"] // DAY == day]
    )


def test_each_day_is_trained_on_the_21_days_before_it(run: dict[str, Any]) -> None:
    for record in run["days"]:
        d = record["day"]
        assert record["training_days"] == [d - 21, d - 1]
    assert [r["day"] for r in run["days"]] == [22, 23]


def test_a_file_of_another_schema_is_refused(tmp_path: Path, synthetic: dict[str, Any]) -> None:
    table = pq.read_table(files(synthetic)[0]).drop_columns(["cat9"])
    pq.write_table(table, tmp_path / "other.parquet")
    with pytest.raises(ValueError, match="schema"):
        Days([tmp_path / "other.parquet"])


# lambda.


def test_lambda_is_the_notebooks_call_with_both_exact_readings_beside(
    synthetic: dict[str, Any],
) -> None:
    c = synthetic["columns"]
    found = fit_lambdas(Days(files(synthetic)[:1]))
    rows = lambda_rows(
        c["timestamp"],
        c["click_pos"],
        c["click_nb"],
        c["conversion"],
        c["conversion_timestamp"],
        c["attribution"],
    )
    assert found.registered == fit_lambda(rows.x, rows.a)
    assert found.exact_call == fit_lambda(rows.x, rows.a, jac=attr_nllh_exact_grad)
    assert found.mle == mle_lambda(rows.x, rows.a)
    assert (found.rows, found.fit_rows) == (rows.rows, rows.x.size)
    record = anchor.lambda_record(found)
    # Full precision: the JSON value reads back as the same float.
    assert json.loads(json.dumps(record))["registered"]["lambda"] == found.registered.lam
    root = record["exact_derivative_root"]
    assert root["lambda"] == found.mle
    assert root["converged"] is True and root["iterations"] > 0 and root["function_calls"] > 0


@pytest.mark.parametrize(
    ("factor", "flagged"),
    [
        (1.0, False),
        (1.0099, False),
        (1.0101, True),
        (0.9901, False),
        (0.9899, True),
        (1.6e-10, True),
    ],
)
def test_lambda_is_flagged_above_1_percent_from_the_paper(factor: float, flagged: bool) -> None:
    assert lambda_flag(6.25e-6 * factor) is flagged


# Bids.


def test_calibration_gives_the_training_mean_of_lc() -> None:
    p = np.random.default_rng(1).random(1_001) * 1e-2
    assert row_order_sum(calibrate(p, 0.0371)) / p.size == pytest.approx(0.0371, rel=1e-12)


def test_ab_is_multiplied_by_the_bid_factor_before_calibration() -> None:
    rng = np.random.default_rng(2)
    raw = {"LCB": rng.random(500) * 0.1, "AB": rng.random(500) * 0.1}
    t = np.where(rng.random(500) < 0.5, -1.0, rng.random(500) * 4 * DAY)
    bids = calibrated_bids(raw, t, 6.25e-6, 0.05)
    bf = bid_factor(t, 6.25e-6)
    np.testing.assert_array_equal(bids["AB"], calibrate(raw["AB"] * bf, 0.05))
    assert not np.allclose(bids["AB"], calibrate(raw["AB"], 0.05) * bf)
    np.testing.assert_array_equal(bids["LCB"], calibrate(raw["LCB"], 0.05))


def test_bidders_are_logistic_regressions_at_their_defaults() -> None:
    params = registered_model().get_params()
    assert params["solver"] == "lbfgs"
    assert (params["C"], params["tol"], params["max_iter"]) == (1.0, 1e-4, 100)
    assert (params["l1_ratio"], params["fit_intercept"]) == (0.0, True)


def test_utilities_are_expected_at_beta_1000_and_empirical_at_infinity() -> None:
    rng = np.random.default_rng(7)
    p, v, c = rng.random(200) * 0.1, rng.random(200) * 10, rng.random(200) * 0.5
    a = {"U_A": rng.random(200), "U_LC": (rng.random(200) < 0.3).astype(np.float64)}
    rows = anchor.bidder_utilities(p, a, v, c)
    assert set(rows) == {(u, k) for u in a for k in ("1000", "inf")}
    for u, values in a.items():
        np.testing.assert_array_equal(rows[(u, "1000")], expected_utility(values, v, c, p, 1000.0))
        np.testing.assert_array_equal(rows[(u, "inf")], empirical_utility(values, v, c, p))


# Attribution weights of U_A.


def test_u_a_weights_divide_by_the_sum_over_every_day_of_the_files(
    synthetic: dict[str, Any],
) -> None:
    c = synthetic["columns"]
    attributed = anchor.attributed_rows(Days(files(synthetic)))
    assert (int(attributed.day.min()), int(attributed.day.max())) == (0, 28)
    lam = 2e-5
    rows = c["attribution"] == 1
    bf = bid_factor(c["time_since_last_click"][rows].astype(np.float64), lam)
    ids = c["conversion_id"][rows]
    expected = np.array([b / bf[ids == i].sum() for b, i in zip(bf, ids, strict=True)])
    spanning = [
        i for i in np.unique(ids) if np.unique(c["timestamp"][rows][ids == i] // DAY).size > 1
    ]
    assert spanning
    np.testing.assert_allclose(attributed.weights(lam), expected, rtol=1e-12)


def test_a_day_takes_the_weights_of_its_attributed_rows() -> None:
    attributed = Attributed(
        day=np.array([20, 21, 21, 22], dtype=np.int16),
        conversion_id=ints(5, 5, 6, 6),
        time_since_last_click=arr(10.0, 30.0, 10.0, 10.0),
    )
    weights = attributed.weights(0.01)
    bf = bid_factor(arr(10.0, 30.0), 0.01)
    assert weights[1] == pytest.approx(bf[1] / bf.sum(), rel=1e-15)
    np.testing.assert_array_equal(
        day_weights(attributed, weights, 21, ints(0, 1, 0, 1)), arr(0, weights[1], 0, weights[2])
    )
    with pytest.raises(ValueError, match="attributed rows"):
        day_weights(attributed, weights, 21, ints(1, 0, 0, 0))


def test_the_normaliser_counts_test_conversions_with_rows_on_earlier_days() -> None:
    attributed = Attributed(
        day=np.array([3, 21, 22, 22, 23, 28], dtype=np.int16),
        conversion_id=ints(1, 2, 2, 3, 1, 4),
        time_since_last_click=arr(1, 1, 1, 1, 1, 1),
    )
    counts = normaliser_counts(attributed, (0, 28), range(22, 29))
    assert counts["test_day_attributed_conversions"] == 4
    assert counts["with_attributed_rows_on_earlier_days"] == 2
    assert counts["earlier_days"] == [0, 21]


# Sums and statistics.


def test_a_running_total_is_the_row_order_sum_of_the_concatenation() -> None:
    parts = [arr(1e16, 1.0, 1.0), arr(*[1.0] * 7), arr(-1e16, 3.0)]
    total = RowOrderTotal()
    for part in parts:
        total.add(part)
    assert total.value == row_order_sum(np.concatenate(parts))
    assert total.value != float(np.sum(np.concatenate(parts)))


def test_row_replicates_are_the_registered_draw_counts() -> None:
    for q in (0, 1, 1999):
        idx = np.random.default_rng([20261203, 8, q]).integers(0, 37, 37)
        np.testing.assert_array_equal(row_draws(37)(q), np.bincount(idx, minlength=37))


def test_replicates_are_reproducible_and_paired_across_bidders() -> None:
    u = np.random.default_rng(3).random(300)
    rows = np.vstack([u, u, 2 * u])
    first = replicate_sums(rows, row_draws(300), 30)
    np.testing.assert_array_equal(first, replicate_sums(rows, row_draws(300), 30))
    # The same draw for every sum: identical rows give identical replicate sums.
    np.testing.assert_array_equal(first[:, 0], first[:, 1])
    np.testing.assert_array_equal(first[:, 2], 2 * first[:, 0])
    assert np.unique(first[:, 0]).size == 30


def test_campaign_replicates_weight_rows_by_their_campaigns_draw_count() -> None:
    campaign = ints(40, 7, 40, 9, 7)
    for q in (0, 5):
        draws = np.random.default_rng([20261203, 7, q]).integers(0, 3, 3)
        counts = np.bincount(draws, minlength=3)  # campaigns 7, 9, 40 in sorted order
        expected = counts[[2, 0, 2, 1, 0]]
        np.testing.assert_array_equal(campaign_draws(campaign)(q), expected)


def test_percentiles_take_the_notebooks_indices() -> None:
    values = np.random.default_rng(4).permutation(2_000).astype(np.float64)
    assert percentile_interval(values) == (50.0, 1950.0)
    assert np.percentile(values, [2.5, 97.5]).tolist() != [50.0, 1950.0]
    assert percentile_interval(np.arange(100.0)) == (2.0, 97.0)


def hand_replicates(columns: dict[anchor.Series, FloatArray]) -> FloatArray:
    out = np.ones((2_000, len(SERIES)))
    for s, values in columns.items():
        out[:, SERIES.index(s)] = values
    return out


def test_t_lc_and_the_same_construction_under_u_a_on_hand_replicates() -> None:
    grid = np.arange(2_000.0)
    replicates = hand_replicates(
        {
            ("LCB", "U_LC", "1000"): grid,
            ("AB", "U_LC", "1000"): 2 * grid,
            ("LCB", "U_A", "1000"): 3 * grid,
            ("AB", "U_A", "1000"): 4 * grid,
        }
    )
    totals = dict.fromkeys(SERIES, 1.0) | {
        ("LCB", "U_LC", "1000"): -10_000.0,
        ("LCB", "U_A", "1000"): 20_000.0,
    }
    found = statistics(replicates, totals, registered=False)
    assert found["h_b"] == {
        "LCB": {"U_A": 2850.0, "U_LC": 950.0},
        "AB": {"U_A": 3800.0, "U_LC": 1900.0},
    }
    assert found["t_LC"] == math.sqrt(950.0**2 + 1900.0**2) / 10_000.0
    assert found["t_A_same_construction"] == math.sqrt(2850.0**2 + 3800.0**2) / 20_000.0
    assert found["t_A"] == 0.030
    assert "label" not in found


def test_r_intervals_come_from_paired_replicate_ratios() -> None:
    grid = np.arange(1.0, 2_001.0)
    replicates = hand_replicates({("LCB", "U_A", "1000"): grid, ("AB", "U_A", "1000"): 1.1 * grid})
    found = statistics(replicates, dict.fromkeys(SERIES, 1.0), registered=True)
    assert found["r_A"]["interval"] == pytest.approx([0.1, 0.1], abs=1e-12)


# The grid z puts the sorted replicate values at positions 50 and 1950 on -1 and +1, so a
# series centre + h z has the half-width h.
Z = (np.arange(2_000.0) - 1_000.0) / 950.0


def wired(lc_ab: FloatArray) -> dict[str, Any]:
    """statistics() on hand replicates in which each rule reads a different number:
    r_A = 0.1232 at beta 1000; r_LC = -0.0915 at beta 1000 and +0.1 at beta infinity;
    t_LC = sqrt(40^2 + 40^2) / 1000 = 0.0566, so |r_LC + 0.1415| = 0.05 is inside it, while the
    same construction under U_A gives 0.0141, so it would not be."""
    centres = dict.fromkeys(SERIES, 1_000.0) | {
        ("AB", "U_A", "1000"): 1_123.2,
        ("AB", "U_LC", "1000"): 908.5,
        ("AB", "U_LC", "inf"): 1_100.0,
    }
    columns = {s: c + Z for s, c in centres.items()}
    for b in ("LCB", "AB"):
        columns[(b, "U_A", "1000")] = centres[(b, "U_A", "1000")] + 10 * Z
        columns[(b, "U_LC", "1000")] = centres[(b, "U_LC", "1000")] + 40 * Z
    columns[("AB", "U_LC", "1000")] = lc_ab
    return statistics(hand_replicates(columns), centres, registered=True)


def test_the_label_reads_r_a_and_r_lc_at_beta_1000_with_t_lc_from_u_lc() -> None:
    found = wired(908.5 + 40 * Z)
    assert found["r_A"]["value"] == pytest.approx(0.1232, abs=1e-12)
    assert found["r_LC"]["value"] == pytest.approx(-0.0915, abs=1e-12)
    assert found["t_LC"] == pytest.approx(math.sqrt(2 * 40.0**2) / 1_000, rel=1e-12)
    assert all(found["rules"].values())
    assert found["label"] == "reproduced"


def test_each_interval_goes_to_its_own_rule() -> None:
    # r_LC's replicates run against LCB's, so its interval crosses 0; r_A's does not.
    found = wired(908.5 - 200 * Z)
    assert found["r_LC"]["interval"][0] < 0 < found["r_LC"]["interval"][1]
    assert found["rules"]["r_A_interval_excludes_0"] is True
    assert found["rules"]["r_LC_interval_excludes_0"] is False
    assert found["label"] == "not reproduced"


R_A, R_LC = 0.1232, -0.1415


def label(r_a: float, r_lc: float, a_int: tuple[float, float], lc_int: tuple[float, float]) -> str:
    return anchor_label(r_a, a_int, r_lc, lc_int, t_lc=0.02, t_a=0.03)


def test_a_point_value_on_its_tolerance_is_inside() -> None:
    r_a, r_lc = 0.2, -0.2
    t_a, t_lc = abs(r_a - R_A), abs(r_lc - R_LC)
    assert anchor_label(r_a, (0.1, 0.3), r_lc, (-0.3, -0.1), t_lc, t_a) == "reproduced"
    assert anchor_label(r_a, (0.1, 0.3), r_lc, (-0.3, -0.1), t_lc, t_a * (1 - 1e-12)) == (
        "direction reproduced"
    )
    assert anchor_label(r_a, (0.1, 0.3), r_lc, (-0.3, -0.1), t_lc * (1 - 1e-12), t_a) == (
        "direction reproduced"
    )


def test_an_interval_touching_0_fails_rules_1_and_2() -> None:
    assert label(R_A, R_LC, (0.05, 0.2), (-0.2, -0.05)) == "reproduced"
    assert label(R_A, R_LC, (0.0, 0.2), (-0.2, -0.05)) == "not reproduced"
    assert label(R_A, R_LC, (0.05, 0.2), (-0.2, 0.0)) == "not reproduced"
    assert label(R_A, R_LC, (-0.01, 0.2), (-0.2, -0.05)) == "not reproduced"


def test_a_wrong_sign_is_not_reproduced() -> None:
    assert label(-0.01, R_LC, (-0.05, -0.001), (-0.2, -0.05)) == "not reproduced"
    assert label(R_A, 0.01, (0.05, 0.2), (0.001, 0.05)) == "not reproduced"


def test_signs_and_intervals_with_a_point_outside_is_direction_reproduced() -> None:
    assert label(0.5, R_LC, (0.4, 0.6), (-0.2, -0.05)) == "direction reproduced"
    assert label(R_A, -0.5, (0.05, 0.2), (-0.6, -0.4)) == "direction reproduced"


# The 0.19 solver variant.


def test_solver_0_19_minimises_the_summed_loss_with_its_gradient() -> None:
    rng = np.random.default_rng(5)
    dense = (rng.random((60, 8)) < 0.3).astype(np.float64)
    x = sp.csr_matrix(dense)
    signs = np.where(rng.random(60) < 0.3, 1.0, -1.0)
    w = rng.normal(size=9) * 0.3
    loss, grad = loss_0_19(w, x, signs, 1.0)
    z = signs * (dense @ w[:-1] + w[-1])
    assert loss == pytest.approx(np.log1p(np.exp(-z)).sum() + 0.5 * w[:-1] @ w[:-1], rel=1e-12)
    step = 1e-6
    for j in range(9):
        e = np.zeros(9)
        e[j] = step
        central = (loss_0_19(w + e, x, signs, 1.0)[0] - loss_0_19(w - e, x, signs, 1.0)[0]) / (
            2 * step
        )
        assert grad[j] == pytest.approx(central, rel=1e-6, abs=1e-8)


def test_solver_0_19_makes_0_19s_call(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return fmin_l_bfgs_b(*args, **kwargs)

    monkeypatch.setattr(anchor, "fmin_l_bfgs_b", spy)
    rng = np.random.default_rng(6)
    x = sp.csr_matrix((rng.random((80, 5)) < 0.4).astype(np.float64))
    anchor.fit_0_19(x, (rng.random(80) < 0.3).astype(np.int8))
    (kwargs,) = calls
    assert {k: kwargs[k] for k in ("m", "factr", "pgtol", "maxls", "maxiter")} == {
        "m": 10,
        "factr": 1e7,
        "pgtol": 1e-4,
        "maxls": 20,
        "maxiter": 100,
    }
    assert kwargs["args"][2] == 1.0


# A run.


def test_a_run_reports_every_sum_and_labels_only_the_registered_run(
    run: dict[str, Any], synthetic: dict[str, Any]
) -> None:
    c = synthetic["columns"]
    test_rows = int(np.isin(c["timestamp"] // DAY, (22, 23)).sum())
    assert run["totals"]["LCB"]["auctions"] == test_rows
    assert sum(r["test_rows"] for r in run["days"]) == test_rows
    assert run["statistics"]["label"] in ("reproduced", "direction reproduced", "not reproduced")
    unregistered = run_anchor(job(synthetic, registered=False, variants=False), Stage())
    assert "label" not in unregistered["statistics"]
    assert unregistered["variants"] == {}
    assert unregistered["totals"] == run["totals"]


def test_variants_are_declared_computed_beside_and_never_labelled(run: dict[str, Any]) -> None:
    assert set(anchor.VARIANTS) == {"solver_0_19", "lambda_mle"}
    assert set(run["variants"]) == set(anchor.VARIANTS)
    for variant in run["variants"].values():
        assert "label" not in json.dumps(variant)
        assert variant["totals"]["LCB"]["auctions"] == run["totals"]["LCB"]["auctions"]
    # lambda_mle keeps the registered fits: LCB's U_LC does not use lambda, while its U_A and
    # U_A* weights and AB's bids do.
    mle = run["variants"]["lambda_mle"]["totals"]
    registered = run["totals"]
    assert mle["LCB"]["utilities"]["U_LC"] == registered["LCB"]["utilities"]["U_LC"]
    assert mle["AB"]["utilities"]["U_LC"] != registered["AB"]["utilities"]["U_LC"]
    for utility in ("U_A", "U_A*"):
        assert mle["LCB"]["utilities"][utility] != registered["LCB"]["utilities"][utility]
    for record in run["days"]:
        assert set(record["variants"]["solver_0_19"]["fits"]) == {"LCB", "AB"}


def test_a_days_sums_are_the_row_order_sums_of_its_utilities(
    run: dict[str, Any], synthetic: dict[str, Any]
) -> None:
    # Day 22 rebuilt from its parts: the window's matrix and labels, both fits, the bids, the
    # three attributions and both betas.
    days, d, lam = Days(files(synthetic)), 22, 1e-5
    n = days.count(1, 21)
    x = hash_fields(lambda name: days.column(name, 1, 21), n, 2**10)
    attribution = days.column("attribution", 1, 21)
    lc = last_click(attribution, days.column("click_pos", 1, 21), days.column("click_nb", 1, 21))
    x_test = hash_fields(lambda name: days.column(name, d, d), days.count(d, d), 2**10)
    raw = {
        b: registered_model().fit(x, y.astype(np.int8)).predict_proba(x_test)[:, 1]
        for b, y in (("LCB", lc), ("AB", attribution))
    }
    t = days.column("time_since_last_click", d, d)
    bids = calibrated_bids(raw, t, lam, int(lc.sum()) / n)
    att = days.column("attribution", d, d)
    attributed = anchor.attributed_rows(days)
    a = {
        "U_A": day_weights(attributed, attributed.weights(lam), d, att),
        "U_A*": np.where(att == 1, bid_factor(t, lam), 0.0),
        "U_LC": last_click(
            att, days.column("click_pos", d, d), days.column("click_nb", d, d)
        ).astype(np.float64),
    }
    v, c = days.column("cpo", d, d), days.column("cost", d, d)
    day = run["days"][0]
    for b in ("LCB", "AB"):
        for (u, k), values in anchor.bidder_utilities(bids[b], a, v, c).items():
            assert day["bidders"][b]["utilities"][u][k] == row_order_sum(values)
        assert day["bidders"][b]["won"] == int((bids[b] * v > c).sum())
    assert run["totals"]["AB"]["won"] == sum(r["bidders"]["AB"]["won"] for r in run["days"])


def test_results_hold_aggregates_only(run: dict[str, Any]) -> None:
    longest = max(len(x) for x in all_lists(run))
    assert longest < 50 < run["totals"]["LCB"]["auctions"]


# The memory guard.


def test_the_guard_ends_a_run_above_its_limit_and_records_the_peak(
    synthetic: dict[str, Any],
) -> None:
    record = anchor.run_guarded(job(synthetic, memory_limit=64 << 20), spawn=True)
    assert record["status"] == "over memory limit"
    assert record["memory"]["vm_hwm_bytes"] > 64 << 20
    assert record["memory"]["over_limit"] is True
    assert "statistics" not in record and "totals" not in record


def fake_status(hwm: int, rss: int) -> Any:
    return lambda field: {"VmHWM": hwm, "VmRSS": rss}[field]


def test_the_guard_reads_the_kernels_peak_not_the_current_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A peak between two readings has passed: VmRSS is back under the limit, VmHWM is not.
    monkeypatch.setattr(anchor, "proc_status", fake_status(hwm=200 << 20, rss=50 << 20))
    seen: list[tuple[int, int]] = []
    ended: list[int] = []
    guard = anchor.MemoryGuard(
        100 << 20, lambda rss, hwm: seen.append((rss, hwm)), 0.01, ended.append
    )
    guard.start()
    guard.join(5)
    assert seen == [(50 << 20, 200 << 20)]
    assert ended == [anchor.EXIT_OVER_MEMORY]


class NoGuard:
    """A guard whose readings all missed the peak."""

    def __init__(self, *args: Any) -> None:
        pass

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


@pytest.fixture
def peak_missed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(anchor, "MemoryGuard", NoGuard)
    monkeypatch.setattr(anchor, "proc_status", fake_status(hwm=17 * GIB, rss=1 * GIB))


@pytest.mark.usefixtures("peak_missed")
def test_a_peak_over_the_limit_after_the_last_reading_gives_no_result_or_label(
    synthetic: dict[str, Any],
) -> None:
    record = anchor.run_guarded(job(synthetic, variants=False, replicates=5), spawn=False)
    assert record["status"] == "over memory limit"
    assert record["memory"] == {
        "limit_bytes": 16 * GIB,
        "vm_rss_bytes": 1 * GIB,
        "vm_hwm_bytes": 17 * GIB,
        "over_limit": True,
    }
    assert "statistics" not in record and "totals" not in record
    dev_path, test_path = files(synthetic)
    limits = {10: 16 * GIB, 11: 16 * GIB}
    (results,) = list(
        anchor.read_runs(dev_path, test_path, 2, False, 5, bits=(10,), memory_limits=limits)
    )
    assert results["registered_status"] == "over memory limit"
    assert results["label"] is None


@pytest.mark.usefixtures("peak_missed", "same_versions")
def test_dev_exits_3_when_the_peak_passed_the_limit(
    synthetic: dict[str, Any], tmp_path: Path
) -> None:
    assert dev_record(synthetic, tmp_path / "dev.json") == anchor.EXIT_OVER_MEMORY
    record = json.loads((tmp_path / "dev.json").read_text(encoding="utf-8"))
    assert record["runs"]["2^10"]["status"] == "over memory limit"


def test_a_run_within_its_limit_completes_and_records_the_peak(synthetic: dict[str, Any]) -> None:
    record = anchor.run_guarded(job(synthetic, variants=False, replicates=10), spawn=True)
    assert record["status"] == "complete"
    assert 0 < record["memory"]["vm_hwm_bytes"] < 16 * GIB
    assert record["memory"]["over_limit"] is False


# Step R3.


def dev_record(synthetic: dict[str, Any], out: Path, **changes: Any) -> int:
    values: dict[str, Any] = {
        "data_dir": synthetic["data"],
        "checks": synthetic["checks"],
        "out": out,
        "commit": COMMIT,
        "bits": 10,
        "threads": 2,
        "spawn": False,
        "replicates": 20,
        "memory_limit": 16 * GIB,
    }
    return anchor.dev(**(values | changes))


@pytest.fixture
def same_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(anchor, "check_versions", lambda: {"python": "test"})


@pytest.mark.usefixtures("same_versions")
def test_dev_never_opens_the_test_file(
    synthetic: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[Path] = []
    parquet_file = pq.ParquetFile

    def open_parquet(path: Any, *args: Any, **kwargs: Any) -> Any:
        opened.append(Path(path))
        return parquet_file(path, *args, **kwargs)

    def hash_file(path: Path) -> str:
        opened.append(path)
        return sha256_file(path)

    monkeypatch.setattr(pq, "ParquetFile", open_parquet)
    monkeypatch.setattr(anchor, "sha256_file", hash_file)
    assert (synthetic["data"] / "test").is_dir()
    assert dev_record(synthetic, tmp_path / "dev.json") == 0
    assert opened and all(p == synthetic["data"] / DEV_FILE for p in opened)


@pytest.mark.usefixtures("same_versions")
def test_dev_tests_day_21_on_days_0_to_20(synthetic: dict[str, Any], tmp_path: Path) -> None:
    dev_record(synthetic, tmp_path / "dev.json")
    record = json.loads((tmp_path / "dev.json").read_text(encoding="utf-8"))
    (day,) = record["runs"]["2^10"]["days"]
    c = synthetic["columns"]
    assert day["training_days"] == [0, 20]
    assert day["test_rows"] == int((c["timestamp"] // DAY == 21).sum())
    assert record["runs"]["2^10"]["normaliser"]["days"] == [0, 21]
    assert record["runs"]["2^10"]["commit"] == COMMIT
    assert "label" not in record["runs"]["2^10"]["statistics"]
    assert record["lambda"]["registered"]["lambda"] > 0


@pytest.mark.usefixtures("same_versions")
def test_dev_refuses_a_dev_file_other_than_r2s_before_reading(
    synthetic: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checks = json.loads(json.dumps(synthetic["checks"]))
    checks["files"][DEV_FILE]["sha256"] = "0" * 64
    monkeypatch.setattr(anchor, "Days", None)
    with pytest.raises(ChecksumMismatch):
        dev_record(synthetic, tmp_path / "dev.json", checks=checks)
    assert not (tmp_path / "dev.json").exists()


def test_dev_checks_versions_before_reading(
    synthetic: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    found = versions.installed_versions() | {"numpy": "0"}
    monkeypatch.setattr(versions, "installed_versions", lambda: found)
    monkeypatch.setattr(anchor, "checked_file", None)
    with pytest.raises(versions.VersionMismatch):
        dev_record(synthetic, tmp_path / "dev.json")


@pytest.mark.usefixtures("same_versions")
def test_dev_refuses_a_lambda_other_than_the_recorded_one(
    synthetic: dict[str, Any], tmp_path: Path
) -> None:
    out = tmp_path / "dev.json"
    dev_record(synthetic, out, bits=None)
    record = json.loads(out.read_text(encoding="utf-8"))
    record["lambda"]["registered"]["lambda"] *= 1 + 1e-15
    out.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(RuntimeError, match="differs from the recorded"):
        dev_record(synthetic, out)


def test_anchor_command_writes_the_dev_record(
    synthetic: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(anchor, "check_versions", lambda: {"python": "test"})
    checks = tmp_path / "checks.json"
    checks.write_text(json.dumps(synthetic["checks"]), encoding="utf-8")
    out = tmp_path / "anchor-dev.json"
    args = ["anchor", "--dev", "--data", str(synthetic["data"]), "--checks", str(checks)]
    args += ["--out", str(out), "--commit", COMMIT, "--threads", "2"]
    assert cli.main([*args, "--lambda-only"]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["runs"] == {}
    with pytest.raises(SystemExit):
        cli.main(["anchor", "--data", str(synthetic["data"]), "--commit", COMMIT, "--bits", "18"])
    with pytest.raises(SystemExit):
        cli.main([*args, "--bits", "20"])


def test_registered_constants() -> None:
    assert anchor.TEST_DAYS == (22, 23, 24, 25, 26, 27, 28)
    assert anchor.MEMORY_LIMITS == {18: 3 * GIB, 24: 6 * GIB}
    assert (anchor.SEED, anchor.ROW_PURPOSE, anchor.CAMPAIGN_PURPOSE) == (20261203, 8, 7)
    assert anchor.REPLICATES == 2_000
    assert (anchor.R_A_PAPER, anchor.R_LC_PAPER, anchor.T_A) == (0.1232, -0.1415, 0.030)
    assert {"1000": 1000.0, "inf": math.inf} == anchor.BETAS


def test_lc_of_the_window_is_the_notebooks_last_click(synthetic: dict[str, Any]) -> None:
    c = synthetic["columns"]
    in_window = (c["timestamp"] // DAY >= 1) & (c["timestamp"] // DAY <= 21)
    lc = last_click(c["attribution"], c["click_pos"], c["click_nb"])[in_window]
    run = run_anchor(job(synthetic, test_days=(22,), variants=False, replicates=5), Stage())
    assert run["days"][0]["calibration_target"] == int(lc.sum()) / int(in_window.sum())
