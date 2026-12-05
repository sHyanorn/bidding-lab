"""The statistics of PREREGISTRATION 8 and 9 (D075 to D078, D081 to D083): the results file's
keys, known answers and the broken variants they catch."""

import copy
import dataclasses
import json
from collections.abc import Iterator
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from sklearn.metrics import roc_auc_score

from bidding_lab import anchor, pacing, stats, utility
from bidding_lab import hypotheses as hy
from bidding_lab.hypotheses import Graphs, ResultsRefused, Rows, Spec, check_results
from bidding_lab.utility import FloatArray, row_order_sum

F32 = npt.NDArray[np.float32]

GRAPHS = Graphs(lr=1, ctr=37, cvr=64, esmm=38)


# A results file built from D075's description, value by value.


def contrast(spec: Spec, family: str | None, utility: bool) -> dict[str, Any]:
    relative = utility
    record: dict[str, Any] = spec.identity() | {
        "value": 0.01,
        "relative": relative,
        "interval_95": [0.001, 0.02],
        "p": 0.01,
    }
    if family == "holm":
        record["p_holm"] = 0.03
    record |= {"mdd": 0.005, "seed_rule": True if family and spec.seeded else None}
    if relative:
        record |= {"interval_90": [0.002, 0.018], "within_3_percent": True}
    if utility:
        record["replicates_second_not_positive"] = 0
    record["label"] = "higher" if family else None
    seeded = spec.seeded and (family is not None or spec.statistic is not None)
    record["seeds"] = [0.01, 0.02, 0.01, 0.03, 0.01] if seeded else None
    return record


def level() -> dict[str, Any]:
    return {"value": 0.7, "interval_95": [0.69, 0.71]}


def h1() -> dict[str, Any]:
    names = [s.name for s in hy.auc_specs()]
    return {
        "family": [contrast(s, "holm", False) for s in hy.auc_specs()],
        "models": {
            m: {"auc": level(), "log_loss": level(), "mean_ratio": level(), "ece": 0.01}
            for m in hy.MODELS
        },
        "log_loss_contrasts": [contrast(s, None, False) for s in hy.auc_specs()],
        "ctr_auc": {"esmm": level(), "ctr_deepfm": level()},
        "cvr_auc": {"esmm": level(), "cvr_deepfm": level()},
        "esmm_pub": {
            "auc": level(),
            "contrast": contrast(hy.esmm_pub_spec(), None, False),
            "paper_gain": 0.0325,
        },
        "per_day": [
            {"day": d, "auc": dict.fromkeys(hy.MODELS, 0.7), "contrasts": dict.fromkeys(names, 0.0)}
            for d in (22, 23)
        ],
    }


def int8() -> dict[str, Any]:
    return {
        m: {s: contrast(hy.int8_spec(m, s), None, False) for s in ("auc", "log_loss")}
        for m in hy.MODELS
    }


def h3(go: bool) -> dict[str, Any]:
    names = [s.name for s in hy.utility_specs()]
    by_beta = {
        beta: {
            "utilities": {m: level() for m in hy.MODELS},
            "contrasts": [contrast(s, None, True) for s in hy.utility_specs(beta)],
        }
        for beta in hy.BETAS
    }
    agreement = dict.fromkeys(names, "agree")
    found = {
        "family": [contrast(s, "holm", True) for s in hy.utility_specs("1000")],
        "beta_inf": [contrast(s, "unadjusted", True) for s in hy.utility_specs("inf")],
        "utilities": {m: {b: level() for b in hy.BETAS} for m in hy.MODELS},
        "raw": by_beta,
        "u_a": copy.deepcopy(by_beta),
        "win_rates": dict.fromkeys(hy.MODELS, 0.9),
        "per_day": [
            {
                "day": 22,
                "utilities": dict.fromkeys(hy.MODELS, 5.0),
                "contrasts": dict.fromkeys(names, 0.01),
            }
        ],
        "agreement": agreement,
    }
    if go:
        found["go_scores"] = {
            "beta_inf": [contrast(s, "unadjusted", True) for s in hy.utility_specs("inf")],
            "agreement": {str(r): dict.fromkeys(names, "neither") for r in hy.R_VALUES},
        }
    return found


def pacer_item(m: str, r: float, pacer: str, slices: int) -> dict[str, Any]:
    return {
        "model": m,
        "seed": None if m == hy.LR else 0,
        "r": r,
        "pacer": pacer,
        "slices": slices,
        "campaign_days": 600,
        "binding": 400,
        "utility": 100.0,
        "value": 300.0,
        "spend": 200.0,
        "median_spend_ratio": 0.9,
        "share_binding_spend_ratio_at_least_0_95": 0.5,
        "mean_tau": 0.8,
    }


def h4() -> dict[str, Any]:
    return {
        "family": [contrast(s, "holm", True) for s in hy.pacer_specs()],
        "pacers": [
            pacer_item(m, r, pacer, s)
            for m in hy.MODELS
            for r in hy.R_VALUES
            for pacer in hy.PACERS
            for s in hy.SLICES
        ],
        "slices_96": [contrast(s, None, True) for s in hy.slices_96_specs()],
    }


def h5() -> dict[str, Any]:
    names = [s.name for s in hy.utility_specs()]
    return {
        "family": [
            contrast(s, "holm", True)
            for r in hy.R_VALUES
            for s in hy.utility_specs(r=r, pacer="dual")
        ],
        "pid": [
            contrast(s, None, True) for r in hy.R_VALUES for s in hy.utility_specs(r=r, pacer="pid")
        ],
        "agreement": {str(r): dict.fromkeys(names, "budgeted only") for r in hy.R_VALUES},
    }


def results(dry_run: bool, go: bool = False) -> dict[str, Any]:
    record: dict[str, Any] = {
        "format": "bidding-lab results 1",
        "role": "validation" if dry_run else "test",
        "dry_run": dry_run,
        "read": None if dry_run else {"read": "R6"},
        "entry_commit": None if dry_run else "e" * 40,
        "manifest_sha256": None if dry_run else "m" * 64,
        "commit": "c" * 40,
        "versions": {"python": "3.14.10"},
        "cpu": "Intel(R) Core(TM) Ultra 7 256V",
        "rows": {"rows_sha256": "r" * 64},
        "conditions": {"s3": "passes"},
        "scores_comparison": [],
        "h1": h1(),
        "h2": {
            "ratio": level() | {"label": "above observed"},
            "cvr_deepfm_ratio": level(),
            "pctr_mean_ratios": {"esmm": level(), "ctr_deepfm": level()},
            "validation_ratio": None if dry_run else level() | {"dry_run_sha256": "d" * 64},
        },
        "h3": h3(go),
        "h4": h4(),
        "h5": h5(),
        "int8": int8(),
        "stages": [],
        "inputs": {"records/pacing.json": "p" * 64},
    }
    if dry_run:
        record["labels"] = "dry run, no label (PREREGISTRATION 4)"
    return record


def key_paths(value: Any, path: tuple[Any, ...] = ()) -> Iterator[tuple[Any, ...]]:
    """Every key of every object, lists entered."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield (*path, k)
            yield from key_paths(v, (*path, k))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from key_paths(v, (*path, i))


def at(record: dict[str, Any], path: tuple[Any, ...]) -> Any:
    for k in path:
        record = record[k]
    return record


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize("go", [True, False])
def test_a_results_file_with_every_key_of_d075_passes(dry_run: bool, go: bool) -> None:
    check_results(results(dry_run, go))


def test_each_missing_key_is_refused() -> None:
    record = results(dry_run=False, go=True)
    # Keys inside the pipeline's own objects are the pipeline's (D074, D075).
    pipeline = {"read", "versions", "rows", "conditions", "scores_comparison", "stages", "inputs"}
    paths = [
        p for p in key_paths(record) if p[-1] != "go_scores" and not (p[0] in pipeline and p[1:])
    ]
    assert len(paths) > 2_000
    for path in paths:
        broken = copy.deepcopy(record)
        del at(broken, path[:-1])[path[-1]]
        with pytest.raises(ResultsRefused):
            check_results(broken)


def test_a_key_d075_does_not_name_is_refused() -> None:
    record = results(dry_run=True)
    for path in [("h1",), ("h3", "family", 0), ("h4", "pacers", 3), ("int8", "lr")]:
        broken = copy.deepcopy(record)
        at(broken, path)["extra"] = 1
        with pytest.raises(ResultsRefused, match="not in D075"):
            check_results(broken)


def test_the_dry_run_says_it_enters_no_label() -> None:
    record = results(dry_run=True)
    record["labels"] = "labels"
    with pytest.raises(ResultsRefused, match="labels"):
        check_results(record)
    record = results(dry_run=True)
    record["read"] = {"read": "R6"}
    with pytest.raises(ResultsRefused, match="null in the dry run only"):
        check_results(record)
    record = results(dry_run=False)
    record["h2"]["validation_ratio"] = None
    with pytest.raises(ResultsRefused, match="validation_ratio"):
        check_results(record)


def test_contrasts_in_another_order_are_refused() -> None:
    record = results(dry_run=True)
    family = record["h4"]["family"]
    family[0], family[1] = family[1], family[0]
    with pytest.raises(ResultsRefused, match="name"):
        check_results(record)


def test_seed_values_and_labels_where_d075_puts_them() -> None:
    cases = [
        (("h1", "family", 0, "seeds"), None, "seeds"),
        (("h1", "log_loss_contrasts", 0, "label"), "higher", "label"),
        (("h4", "family", 0, "seeds"), [0.1] * 5, "seeds"),  # LR's pacer contrasts: no seed rule
        (("h4", "family", 6, "seed_rule"), None, "seed_rule"),
        (("int8", "lr", "auc", "seeds"), [0.1] * 5, "seeds"),
        (("int8", "esmm", "auc", "seeds"), None, "seeds"),
        (("h3", "beta_inf", 0, "label"), None, "label"),
        (("h2", "ratio", "label"), "higher", "label"),
    ]
    for path, value, match in cases:
        record = results(dry_run=True)
        at(record, path[:-1])[path[-1]] = value
        with pytest.raises(ResultsRefused, match=match):
            check_results(record)


def test_a_relative_contrast_has_the_band_and_an_absolute_one_does_not() -> None:
    record = results(dry_run=True)
    del record["h3"]["family"][0]["interval_90"]
    with pytest.raises(ResultsRefused, match="iff relative"):
        check_results(record)
    record = results(dry_run=True)
    record["h1"]["family"][0]["relative"] = True
    with pytest.raises(ResultsRefused, match="only a utility contrast"):
        check_results(record)
    # An absolute utility contrast (U(second) <= 0, D041) has no band.
    record = results(dry_run=True)
    c = record["h3"]["family"][1]
    c["relative"] = False
    del c["interval_90"], c["within_3_percent"]
    check_results(record)


def test_a_statistic_s8_leaves_not_computed() -> None:
    record = results(dry_run=False)
    spec = hy.auc_specs()[0]
    record["h1"]["family"][0] = spec.identity() | {
        k: "not computed"
        for k in ("value", "relative", "interval_95", "p", "p_holm", "mdd", "seed_rule")
        + ("label", "seeds")
    }
    record["h1"]["models"]["prod"] = dict.fromkeys(
        ("auc", "log_loss", "mean_ratio", "ece"), "not computed"
    )
    record["h3"]["agreement"]["ESMM over PROD"] = "not computed"
    check_results(record)
    record["h1"]["family"][0]["label"] = "higher"
    with pytest.raises(ResultsRefused, match="label"):
        check_results(record)


# The inputs each statistics stage reads.


def test_score_keys_name_d075s_graph_files() -> None:
    h3_keys = hy.score_keys("stats-h3", GRAPHS)
    assert len(h3_keys) == 16
    assert ("trial-lr-1.onnx", "p") in h3_keys
    assert ("final-esmm-38-seed4.onnx", "pctcvr") in h3_keys
    assert ("final-cvr-deepfm-64-seed2.onnx", "p") in h3_keys
    h1_keys = hy.score_keys("stats-h1", GRAPHS)
    assert len(h1_keys) == len(set(h1_keys)) == 16 + 2 + 16
    assert ("final-ctr-deepfm-37-seed3.int8.onnx", "p") in h1_keys
    assert ("trial-lr-1.int8.onnx", "p") in h1_keys
    assert len(hy.score_keys("stats-h2", GRAPHS)) == 4
    with pytest.raises(ValueError, match="not a statistics stage"):
        hy.score_keys("stats-pacing", GRAPHS)


def test_graphs_from_the_selection_record() -> None:
    selection = {
        "esmm": {"index": 38},
        "prod": {"ctr_index": 37, "cvr_index": 64},
        "lr": {"index": 1, "c": 0.1},
    }
    assert Graphs.from_selection(selection) == GRAPHS


def test_the_132_replays() -> None:
    keys = hy.replay_keys()
    assert len(keys) == len(set(keys)) == 132
    assert ("lr", None, 0.25, "pid", 96) in keys and ("esmm", 4, 0.5, "dual", 24) in keys


# Synthetic rows of three days and eight campaigns, one without a clicked row.

DAY = 86_400
CAMPAIGNS = (3, 7, 11, 19, 23, 42, 57, 64)
NO_CLICKS = 64
Y_BAR = 0.0133


def synthetic_rows(n: int = 3_000, seed: int = 0) -> Rows:
    rng = np.random.default_rng(seed)
    timestamp = np.sort(rng.integers(22 * DAY, 25 * DAY, n)).astype(np.int64)
    campaign = rng.choice(np.array(CAMPAIGNS, dtype=np.int64), n)
    click = ((rng.random(n) < 0.3) & (campaign != NO_CLICKS)).astype(np.int8)
    y = (click & (rng.random(n) < 0.25)).astype(np.int8)
    return Rows(
        timestamp=timestamp,
        campaign=campaign,
        cost=rng.gamma(2.0, 0.004, n),
        cpo=rng.gamma(2.0, 0.8, n),
        y=y,
        click=click,
        ua_weight=np.where(y == 1, rng.random(n), 0.0),
    )


def synthetic_scores(rows: Rows, seed: int = 1) -> dict[str, dict[str, F32]]:
    """Every graph of stats-h1, each output a float32 probability that ranks `y` with its own
    noise; each day's scores have their own scale, so calibration changes a pooled AUC."""
    rng = np.random.default_rng(seed)
    n = rows.y.size
    day_scale = np.array([0.4, 1.0, 2.5])[rows.timestamp // DAY - 22]
    found: dict[str, dict[str, F32]] = {}
    keys = hy.score_keys("stats-h1", GRAPHS)
    for i, (file, output) in enumerate(keys):
        signal = 1.0 + 0.1 * (i % 5)
        z = signal * rows.y + 0.5 * rows.click + rng.normal(0.0, 1.0, n) - 3.0
        p = day_scale / (1.0 + np.exp(-z))
        found.setdefault(file, {})[output] = np.clip(p, 1e-4, 0.999).astype(np.float32)
    return found


def synthetic_replays(rows: Rows, seed: int = 2) -> dict[hy.ReplayKey, hy.Replay]:
    """Every replay of the stage `replay` over the campaign-days of `rows`, as if all were in
    scope: shared budgets per r, shared binding per model, seed and r."""
    rng = np.random.default_rng(seed)
    days = rows.timestamp // DAY
    pairs = sorted({(int(d), int(c)) for d, c in zip(days, rows.campaign, strict=True)})
    day = np.array([d for d, _ in pairs], dtype=np.int64)
    campaign = np.array([c for _, c in pairs], dtype=np.int64)
    m = len(pairs)
    spend_logged = rng.gamma(2.0, 3.0, m)
    shift = {"lr": 0.0, "prod": 0.4, "esmm": 0.8}
    lift = {"none": 0.0, "pid": 0.5, "dual": 0.7}
    replays = {}
    binding: dict[tuple[str, int | None, float], npt.NDArray[np.uint8]] = {}
    for key in hy.replay_keys():
        model, s, r, pacer, _ = key
        budget = r * spend_logged
        utility = rng.normal(1.0 + shift[model] + lift[pacer], 1.5, m)
        bound = binding.setdefault((model, s, r), (rng.random(m) < 0.6).astype(np.uint8))
        spend = budget * rng.uniform(0.5, 1.0, m)
        replays[key] = hy.Replay(
            day=day,
            campaign=campaign,
            budget=budget,
            utility=utility,
            value=spend + utility,
            spend=spend,
            tau=rng.uniform(0.3, 1.0, m),
            binding=bound,
            totals={"utility": row_order_sum(utility)},
        )
    return replays


REPLICATES = 40


def run_stages(
    rows: Rows,
    scores: dict[str, dict[str, F32]],
    replays: dict[hy.ReplayKey, hy.Replay],
    go: dict[str, dict[str, F32]] | None = None,
) -> dict[str, dict[str, Any]]:
    return {
        "stats-h1": hy.stats_h1(rows, scores, GRAPHS, REPLICATES),
        "stats-h2": hy.stats_h2(rows, scores, GRAPHS, REPLICATES),
        "stats-h3": hy.stats_h3(rows, scores, GRAPHS, Y_BAR, REPLICATES, go_scores=go),
        "stats-pacing": hy.stats_pacing(rows, replays, REPLICATES),
    }


@pytest.fixture(scope="module")
def synthetic() -> tuple[Rows, dict[str, dict[str, F32]], dict[hy.ReplayKey, hy.Replay]]:
    rows = synthetic_rows()
    return rows, synthetic_scores(rows), synthetic_replays(rows)


def assembled(parts: dict[str, dict[str, Any]], dry_run: bool) -> dict[str, Any]:
    record = results(dry_run)
    validation = (
        None if dry_run else {"value": 1.1, "interval_95": [1.0, 1.2], "dry_run_sha256": "d" * 64}
    )
    return record | hy.hypotheses(parts, validation)


def test_every_stage_on_synthetic_rows_gives_d075s_keys(synthetic: Any) -> None:
    rows, scores, replays = synthetic
    go = copy.deepcopy(scores)
    go[GRAPHS.file("esmm", 0)]["pctcvr"][0] = np.float32(0.5)
    parts = run_stages(rows, scores, replays, go)
    for dry_run in (True, False):
        record = assembled(parts, dry_run)
        check_results(record)
        json.dumps(record, allow_nan=False)
    assert "go_scores" in record["h3"] and "agreement" in record["h3"]["go_scores"]
    # The same inputs give the same file.
    assert run_stages(rows, scores, replays, go) == parts


# Known answers, each a check that a broken variant below fails (SPEC 5).

ROWS = synthetic_rows()
SCORES = synthetic_scores(ROWS)
REPLAYS = synthetic_replays(ROWS)


def raw(model: str, seed: int, int8: bool = False) -> F32:
    """Scores by hand: PROD's the float32 product of CTR-DeepFM's and CVR-DeepFM's at `seed`."""
    if model == "lr":
        return SCORES[GRAPHS.file("lr", None, int8)]["p"]
    if model == "esmm":
        return SCORES[GRAPHS.file("esmm", seed, int8)]["pctcvr"]
    ctr = SCORES[GRAPHS.file("ctr-deepfm", seed, int8)]["p"]
    cvr = SCORES[GRAPHS.file("cvr-deepfm", seed, int8)]["p"]
    return (ctr * cvr).astype(np.float32)


def check_auc_on_raw_scores() -> None:
    models = hy.stats_h1(ROWS, SCORES, GRAPHS, 2)["h1"]["models"]
    for m in hy.MODELS:
        expected = roc_auc_score(ROWS.y, raw(m, 0))
        assert models[m]["auc"]["value"] == pytest.approx(expected, rel=0, abs=1e-12)


def check_prod_seeds_paired() -> None:
    out = hy.stats_h1(ROWS, SCORES, GRAPHS, 2)
    seeds = out["h1"]["family"][0]["seeds"]
    for s in hy.SEEDS:
        expected = roc_auc_score(ROWS.y, raw("esmm", s)) - roc_auc_score(ROWS.y, raw("prod", s))
        assert seeds[s] == pytest.approx(expected, rel=0, abs=1e-12)
    int8 = out["int8"]["prod"]["auc"]["seeds"]
    for s in hy.SEEDS:
        expected = roc_auc_score(ROWS.y, raw("prod", s, int8=True)) - roc_auc_score(
            ROWS.y, raw("prod", s)
        )
        assert int8[s] == pytest.approx(expected, rel=0, abs=1e-12)


def reference_draw(q: int) -> FloatArray:
    """D076 by hand: D044's call over the campaigns of all rows, as the anchor draws them."""
    weights: FloatArray = anchor.campaign_draws(ROWS.campaign)(q)
    return weights


def check_one_draw_over_the_rows_campaigns() -> None:
    h1 = hy.stats_h1(ROWS, SCORES, GRAPHS, REPLICATES)["h1"]
    clicked = ROWS.click == 1
    pcvr = SCORES[GRAPHS.file("esmm", 0)]["pcvr"]
    cvr = [
        stats.auc(ROWS.y[clicked], pcvr[clicked], reference_draw(q)[clicked])
        for q in range(REPLICATES)
    ]
    assert h1["cvr_auc"]["esmm"]["interval_95"] == list(stats.percentile_interval(np.array(cvr)))
    # Campaign-days take their campaign's count of the same draw.
    first = REPLAYS["lr", None, 0.25, "pid", 24]
    second = REPLAYS["lr", None, 0.25, "none", 24]
    campaigns = np.unique(ROWS.campaign)
    relative = []
    for q in range(REPLICATES):
        counts = np.bincount(
            np.random.default_rng([20261203, 7, q]).integers(0, campaigns.size, campaigns.size),
            minlength=campaigns.size,
        ).astype(np.float64)
        w = counts[np.searchsorted(campaigns, first.campaign)]
        relative.append(row_order_sum(w * first.utility) / row_order_sum(w * second.utility) - 1)
    f3 = hy.stats_pacing(ROWS, REPLAYS, REPLICATES)["h4"]["family"]
    assert f3[0]["interval_95"] == list(stats.percentile_interval(np.array(relative)))


# Calibration rows: two days of 2,400 rows, campaign 5 in scope, campaign 6 under 200 rows.
CAL_ROWS = 2_400


def calibration_rows() -> tuple[Rows, F32]:
    rng = np.random.default_rng(3)
    n = 2 * CAL_ROWS
    timestamp = np.repeat(np.array([19, 20]), CAL_ROWS) * DAY + rng.integers(0, DAY, n)
    campaign = np.where(np.arange(n) % CAL_ROWS < 150, 6, 5).astype(np.int64)
    rows = Rows(
        timestamp=timestamp.astype(np.int64),
        campaign=campaign,
        cost=rng.gamma(2.0, 0.004, n),
        cpo=rng.gamma(2.0, 0.8, n),
        y=(rng.random(n) < 0.05).astype(np.int8),
        click=np.ones(n, dtype=np.int8),
        ua_weight=np.zeros(n),
    )
    # Scores over seven orders of magnitude, so that a day's sum rounds and its order matters.
    return rows, (10.0 ** rng.uniform(-7.0, 0.0, n)).astype(np.float32)


def bits(x: FloatArray) -> npt.NDArray[np.int64]:
    return x.view(np.int64)


def test_the_calibration_rows_tell_the_sum_orders_apart() -> None:
    rows, p = calibration_rows()
    q = p.astype(np.float64)
    assert any(float(np.sum(d)) != row_order_sum(d) for d in (q[:CAL_ROWS], q[CAL_ROWS:]))
    assert np.count_nonzero(rows.campaign == 6) == 2 * 150


def check_calibration_is_d051s_loop() -> None:
    rows, p = calibration_rows()
    reference = pacing.Rows(
        rows.timestamp.tolist(),
        rows.campaign.tolist(),
        rows.cost.tolist(),
        rows.cpo.tolist(),
        rows.y.tolist(),
    )
    means = pacing.day_means(reference, p.astype(np.float64).tolist())
    expected = np.array(
        [(float(q) * Y_BAR) / means[t // DAY] for q, t in zip(p, rows.timestamp, strict=True)]
    )
    days, day = np.unique(rows.timestamp // DAY, return_inverse=True)
    assert np.array_equal(bits(hy.calibrated(p, day, days.size, Y_BAR)), bits(expected))


def check_families_adjusted_apart() -> None:
    out = hy.stats_pacing(ROWS, REPLAYS, REPLICATES)
    for family in (out["h4"]["family"], out["h5"]["family"]):
        assert [c["p_holm"] for c in family] == stats.holm([c["p"] for c in family])


def check_beta_inf_unadjusted() -> None:
    h3 = hy.stats_h3(ROWS, SCORES, GRAPHS, Y_BAR, REPLICATES)["h3"]
    for c in h3["beta_inf"]:
        assert "p_holm" not in c
        band = c["within_3_percent"] if c["relative"] else None
        assert c["label"] == stats.label(c["value"], c["p"], c["seed_rule"] is not False, band)


def check_no_seed_rule_for_lr_pacers() -> None:
    f3 = hy.stats_pacing(ROWS, REPLAYS, REPLICATES)["h4"]["family"]
    assert [c["model"] for c in f3[:6]] == ["lr"] * 6
    assert all(c["seeds"] is None and c["seed_rule"] is None for c in f3[:6])
    assert all(len(c["seeds"]) == 5 and isinstance(c["seed_rule"], bool) for c in f3[6:])


def hand_pacing() -> tuple[Rows, dict[hy.ReplayKey, hy.Replay]]:
    """Three campaign-days of day 22, campaigns 1 to 3. LR's `none` sums to 1 and goes below 0
    when campaign 3 is drawn more; PROD's `none` sums to -3."""
    n = 3
    rows = Rows(
        timestamp=np.full(n, 22 * DAY, dtype=np.int64),
        campaign=np.array([1, 2, 3], dtype=np.int64),
        cost=np.ones(n),
        cpo=np.ones(n),
        y=np.zeros(n, dtype=np.int8),
        click=np.zeros(n, dtype=np.int8),
        ua_weight=np.zeros(n),
    )
    utility = {
        "lr": {"none": [5.0, 5.0, -9.0], "pid": [6.0, 6.0, -8.0], "dual": [7.0, 7.0, -6.0]},
        "prod": {"none": [-5.0, 1.0, 1.0], "pid": [1.0, 1.0, 1.0], "dual": [2.0, 2.0, 2.0]},
        "esmm": {"none": [6.0, 6.0, -9.0], "pid": [8.0, 6.0, -8.0], "dual": [9.0, 8.0, -6.0]},
    }
    replays = {}
    for key in hy.replay_keys():
        u = np.array(utility[key[0]][key[3]])
        replays[key] = hy.Replay(
            day=np.full(n, 22, dtype=np.int64),
            campaign=np.array([1, 2, 3], dtype=np.int64),
            budget=np.array([10.0, 20.0, 40.0]),
            utility=u,
            value=np.array([12.0, 30.0, 10.0]),
            spend=np.array([9.5, 20.0, 30.0]),
            tau=np.array([0.5, 0.25, 1.0]),
            binding=np.array([1, 0, 1], dtype=np.uint8),
            totals={"utility": row_order_sum(u)},
        )
    return rows, replays


def check_one_form_for_every_replicate() -> None:
    rows, replays = hand_pacing()
    f3 = hy.stats_pacing(rows, replays, REPLICATES)["h4"]["family"]
    lr = f3[0]  # LR, r = 0.25, pid over none: U(none) = 1 > 0, relative
    assert lr["name"] == "pid over none" and lr["relative"] and lr["value"] == 3.0
    first, second = [], []
    for q in range(REPLICATES):
        counts = np.bincount(
            np.random.default_rng([20261203, 7, q]).integers(0, 3, 3), minlength=3
        ).astype(np.float64)
        first.append(row_order_sum(counts * np.array([6.0, 6.0, -8.0])))
        second.append(row_order_sum(counts * np.array([5.0, 5.0, -9.0])))
    relative = np.array(first) / np.array(second) - 1
    assert lr["replicates_second_not_positive"] == int(np.count_nonzero(np.array(second) <= 0)) > 0
    assert lr["interval_95"] == list(stats.percentile_interval(relative))
    assert lr["mdd"] == stats.mdd(relative)


def check_h2_denominator() -> None:
    h2 = hy.stats_h2(ROWS, SCORES, GRAPHS, 2)["h2"]
    pcvr = SCORES[GRAPHS.file("esmm", 0)]["pcvr"].astype(np.float64)
    y, click = ROWS.y.astype(np.float64), ROWS.click.astype(np.float64)
    expected = (row_order_sum(pcvr) / pcvr.size) / (row_order_sum(y) / row_order_sum(click))
    assert h2["ratio"]["value"] == expected


def check_h5_with_dual() -> None:
    f4 = hy.stats_pacing(ROWS, REPLAYS, REPLICATES)["h5"]["family"]
    for c in f4:
        a = REPLAYS[c["first"], 0, c["r"], "dual", 24]
        b = REPLAYS[c["second"], None if c["second"] == "lr" else 0, c["r"], "dual", 24]
        assert c["pacer"] == "dual"
        assert c["value"] == a.totals["utility"] / b.totals["utility"] - 1


# Reported items by hand (fix round of the M5 review: each check fails under the one-line
# variants listed beside it in the delivery).


def approx(x: float) -> Any:
    return pytest.approx(x, rel=1e-12, abs=1e-12)


def check_h1_reported_items() -> None:
    """CTR AUC against `click`, CVR AUC on clicked rows, ESMM-pub with CTR-DeepFM's `p`, log loss
    contrasts, ECE on raw scores, per-day AUCs and contrasts."""
    h1 = hy.stats_h1(ROWS, SCORES, GRAPHS, 2)["h1"]
    y, click = ROWS.y, ROWS.click
    clicked = click == 1
    esmm0, ctr0, cvr0 = (GRAPHS.file(k, 0) for k in ("esmm", "ctr-deepfm", "cvr-deepfm"))
    pctr, pcvr = SCORES[esmm0]["pctr"], SCORES[esmm0]["pcvr"]
    ctr_p, cvr_p = SCORES[ctr0]["p"], SCORES[cvr0]["p"]
    assert h1["ctr_auc"]["esmm"]["value"] == approx(roc_auc_score(click, pctr))
    assert h1["ctr_auc"]["ctr_deepfm"]["value"] == approx(roc_auc_score(click, ctr_p))
    assert h1["cvr_auc"]["esmm"]["value"] == approx(roc_auc_score(y[clicked], pcvr[clicked]))
    expected = roc_auc_score(y[clicked], cvr_p[clicked])
    assert h1["cvr_auc"]["cvr_deepfm"]["value"] == approx(expected)
    pub = (pcvr * ctr_p).astype(np.float32)
    assert h1["esmm_pub"]["auc"]["value"] == approx(roc_auc_score(y, pub))

    def loss(p: F32) -> float:
        q = p.astype(np.float64)
        return float(-np.mean(np.where(y == 1, np.log(q), np.log1p(-q))))

    for c, (a, b) in zip(h1["log_loss_contrasts"], hy.PAIRS, strict=True):
        assert c["value"] == approx(loss(raw(a, 0)) - loss(raw(b, 0)))
    for m in hy.MODELS:
        assert h1["models"][m]["ece"] == stats.ece(y, raw(m, 0))
    day = ROWS.timestamp // DAY
    for entry in h1["per_day"]:
        mask = day == entry["day"]
        auc = {m: roc_auc_score(y[mask], raw(m, 0)[mask]) for m in hy.MODELS}
        assert entry["auc"] == {m: approx(auc[m]) for m in hy.MODELS}
        for c, (a, b) in zip(hy.auc_specs(), hy.PAIRS, strict=True):
            assert entry["contrasts"][c.name] == approx(auc[a] - auc[b])


def check_h2_pctr_against_click() -> None:
    h2 = hy.stats_h2(ROWS, SCORES, GRAPHS, 2)["h2"]
    click = ROWS.click.astype(np.float64)
    for key, graph, output in (("esmm", "esmm", "pctr"), ("ctr_deepfm", "ctr-deepfm", "p")):
        p = SCORES[GRAPHS.file(graph, 0)][output].astype(np.float64)
        expected = (row_order_sum(p) / p.size) / (row_order_sum(click) / click.size)
        assert h2["pctr_mean_ratios"][key]["value"] == approx(expected)


def hand_calibrated(p: F32) -> FloatArray:
    """D051's `(p * ybar) / m_d`, `m_d` the row-order mean of the day's scores, by a loop."""
    day = (ROWS.timestamp // DAY).tolist()
    q = p.astype(np.float64).tolist()
    sums: dict[int, float] = {}
    counts: dict[int, int] = {}
    for d, x in zip(day, q, strict=True):
        sums[d] = sums.get(d, 0.0) + x
        counts[d] = counts.get(d, 0) + 1
    return np.array([(x * Y_BAR) / (sums[d] / counts[d]) for d, x in zip(day, q, strict=True)])


def hand_utility(beta: str, a: FloatArray, p: FloatArray, mask: Any = slice(None)) -> float:
    r = ROWS
    if beta == "inf":
        u = utility.empirical_utility(a[mask], r.cpo[mask], r.cost[mask], p[mask])
    else:
        u = utility.expected_utility(a[mask], r.cpo[mask], r.cost[mask], p[mask], anchor.BETA)
    return row_order_sum(u)


def check_h3_by_hand(scores: Any = SCORES, go: Any = None) -> None:
    """`U_LC` of calibrated bids at both beta, F2 at beta = 1000 and the beta = infinity
    contrasts with their seed values, raw bids, `U_A` with `ua_weight`, win rates of calibrated
    bids, and per-day `U_LC` at beta = 1000 with each day's contrast form."""
    h3 = hy.stats_h3(ROWS, scores, GRAPHS, Y_BAR, 2, go_scores=go)["h3"]
    a_lc = ROWS.y.astype(np.float64)

    def score(source: Any, m: str, s: int) -> F32:
        found: F32
        if m == "lr":
            found = source[GRAPHS.file("lr", None)]["p"]
        elif m == "esmm":
            found = source[GRAPHS.file("esmm", s)]["pctcvr"]
        else:
            ctr = source[GRAPHS.file("ctr-deepfm", s)]["p"]
            found = (ctr * source[GRAPHS.file("cvr-deepfm", s)]["p"]).astype(np.float32)
        return found

    cal = {m: hand_calibrated(score(scores, m, 0)) for m in hy.MODELS}
    for m in hy.MODELS:
        raw_p = score(scores, m, 0).astype(np.float64)
        n_won = np.count_nonzero(ROWS.cpo * cal[m] > ROWS.cost)
        assert h3["win_rates"][m] == n_won / ROWS.y.size
        for beta in hy.BETAS:
            u = h3["utilities"][m][beta]["value"]
            assert u == approx(hand_utility(beta, a_lc, cal[m]))
            assert h3["raw"][beta]["utilities"][m]["value"] == approx(
                hand_utility(beta, a_lc, raw_p)
            )
            assert h3["u_a"][beta]["utilities"][m]["value"] == approx(
                hand_utility(beta, ROWS.ua_weight, cal[m])
            )

    def seeds(source: Any, m: str, beta: str) -> list[float]:
        return [
            hand_utility(beta, a_lc, hand_calibrated(score(source, m, 0 if m == "lr" else s)))
            for s in hy.SEEDS
        ]

    for key, beta, source in (("family", "1000", scores), ("beta_inf", "inf", scores)):
        for c, (a, b) in zip(h3[key], hy.PAIRS, strict=True):
            ua, ub = seeds(source, a, beta), seeds(source, b, beta)
            assert c["value"] == approx(hy.contrast_value(ua[0], ub[0]))
            assert c["seeds"] == [
                approx(hy.contrast_value(x, z)) for x, z in zip(ua, ub, strict=True)
            ]
    if go is not None:
        for c, (a, b) in zip(h3["go_scores"]["beta_inf"], hy.PAIRS, strict=True):
            ua, ub = seeds(go, a, "inf"), seeds(go, b, "inf")
            assert c["seeds"] == [
                approx(hy.contrast_value(x, z)) for x, z in zip(ua, ub, strict=True)
            ]
    day = ROWS.timestamp // DAY
    relative = 0
    for entry in h3["per_day"]:
        mask = day == entry["day"]
        u = {m: hand_utility("1000", a_lc, cal[m], mask) for m in hy.MODELS}
        assert entry["utilities"] == {m: approx(u[m]) for m in hy.MODELS}
        for c, (a, b) in zip(hy.utility_specs(), hy.PAIRS, strict=True):
            assert entry["contrasts"][c.name] == approx(hy.contrast_value(u[a], u[b]))
            relative += u[b] > 0
    assert relative > 0  # some day's contrast is relative, so the form is tested


def check_h3_go_scores_seeds() -> None:
    """Go's scores, differing from Python's at seed 2, give `go_scores`' seed values."""
    go = copy.deepcopy(SCORES)
    for kind, output in (("esmm", "pctcvr"), ("ctr-deepfm", "p")):
        column = go[GRAPHS.file(kind, 2)][output]
        go[GRAPHS.file(kind, 2)][output] = (column[::-1] * np.float32(0.5)).copy()
    check_h3_by_hand(go=go)


def check_pacing_by_hand() -> None:
    """F3's and F4's seed values from each seed's own replay, the 96-slice contrasts from the
    96-slice replays, H5's `pid` contrasts from the `pid` replays."""
    out = hy.stats_pacing(ROWS, REPLAYS, REPLICATES)

    def total(m: str, s: int, r: float, pacer: str, slices: int) -> float:
        replay = REPLAYS[m, None if m == "lr" else s, r, pacer, slices]
        return float(replay.totals["utility"])

    for c in out["h4"]["family"]:
        if c["model"] == "lr":
            continue
        expected = [
            hy.contrast_value(
                total(c["model"], s, c["r"], c["first"], 24),
                total(c["model"], s, c["r"], c["second"], 24),
            )
            for s in hy.SEEDS
        ]
        assert c["seeds"] == [approx(x) for x in expected]
    for c in out["h5"]["family"]:
        expected = [
            hy.contrast_value(
                total(c["first"], s, c["r"], "dual", 24), total(c["second"], s, c["r"], "dual", 24)
            )
            for s in hy.SEEDS
        ]
        assert c["seeds"] == [approx(x) for x in expected]
    for c in out["h4"]["slices_96"]:
        assert c["slices"] == 96
        if "model" in c:
            first = total(c["model"], 0, c["r"], c["first"], 96)
            second = total(c["model"], 0, c["r"], c["second"], 96)
        else:
            first = total(c["first"], 0, c["r"], c["pacer"], 96)
            second = total(c["second"], 0, c["r"], c["pacer"], 96)
        assert c["value"] == approx(hy.contrast_value(first, second))
    for c in out["h5"]["pid"]:
        first = total(c["first"], 0, c["r"], "pid", 24)
        second = total(c["second"], 0, c["r"], "pid", 24)
        assert c["pacer"] == "pid" and c["value"] == approx(hy.contrast_value(first, second))


CHECKS = {
    "auc on raw scores": check_auc_on_raw_scores,
    "prod seeds paired": check_prod_seeds_paired,
    "one draw": check_one_draw_over_the_rows_campaigns,
    "calibration": check_calibration_is_d051s_loop,
    "families apart": check_families_adjusted_apart,
    "beta inf unadjusted": check_beta_inf_unadjusted,
    "no seed rule for lr pacers": check_no_seed_rule_for_lr_pacers,
    "one form": check_one_form_for_every_replicate,
    "h2 denominator": check_h2_denominator,
    "h5 with dual": check_h5_with_dual,
    "h1 reported items": check_h1_reported_items,
    "h2 pctr against click": check_h2_pctr_against_click,
    "h3 by hand": check_h3_by_hand,
    "h3 go scores seeds": check_h3_go_scores_seeds,
    "pacing by hand": check_pacing_by_hand,
}


def failing() -> set[str]:
    found = set()
    for name, check in CHECKS.items():
        try:
            check()
        except AssertionError, ValueError:
            found.add(name)
    return found


# Broken variants: each replaces one part of hypotheses.py (or stats.py) by a version with one
# defect.

original_model_score = hy.model_score
original_labelled = hy.labelled
original_pacer_specs = hy.pacer_specs
original_utility_contrast = stats.utility_contrast


def calibrated_scores(
    scores: hy.Scores, graphs: Graphs, model: str, seed: int, n: int, int8: bool = False
) -> F32:
    p = original_model_score(scores, graphs, model, seed, n, int8)
    days, day = np.unique(ROWS.timestamp // DAY, return_inverse=True)
    return hy.calibrated(p, day, days.size, Y_BAR).astype(np.float32)


def unpaired_prod(
    scores: hy.Scores, graphs: Graphs, model: str, seed: int, n: int, int8: bool = False
) -> F32:
    if model != "prod":
        return original_model_score(scores, graphs, model, seed, n, int8)
    ctr = hy.column(scores, graphs.file("ctr-deepfm", 0, int8), "p", n)
    cvr = hy.column(scores, graphs.file("cvr-deepfm", seed, int8), "p", n)
    return np.multiply(ctr, cvr, dtype=np.float32)


def int8_prod_with_float32_cvr(
    scores: hy.Scores, graphs: Graphs, model: str, seed: int, n: int, int8: bool = False
) -> F32:
    if model != "prod" or not int8:
        return original_model_score(scores, graphs, model, seed, n, int8)
    ctr = hy.column(scores, graphs.file("ctr-deepfm", seed, True), "p", n)
    cvr = hy.column(scores, graphs.file("cvr-deepfm", seed), "p", n)
    return np.multiply(ctr, cvr, dtype=np.float32)


def means_in_scope(p: FloatArray, day: npt.NDArray[np.int64], days: int) -> FloatArray:
    rows, _ = calibration_rows()
    kept = rows.campaign == 5
    return np.array(
        [
            row_order_sum(p[(day == d) & kept]) / np.count_nonzero((day == d) & kept)
            for d in range(days)
        ]
    )


def means_pairwise(p: FloatArray, day: npt.NDArray[np.int64], days: int) -> FloatArray:
    return np.array([float(np.sum(p[day == d])) / np.count_nonzero(day == d) for d in range(days)])


def holm_jointly(families: Any) -> list[list[dict[str, Any]]]:
    specs = [s for f in families for s in f[0]]
    contrasts = [c for f in families for c in f[1]]
    seeds = [s for f in families for s in f[2]]
    records = hy.labelled(specs, contrasts, seeds)
    out, start = [], 0
    for f in families:
        out.append(records[start : start + len(f[0])])
        start += len(f[0])
    return out


def always_holm(
    specs: Any, contrasts: Any, seeds: Any, holm_adjusted: bool = True
) -> list[dict[str, Any]]:
    return original_labelled(specs, contrasts, seeds, True)


def seeded_lr_pacers(slices: int = 24) -> list[Spec]:
    return [dataclasses.replace(s, seeded=True) for s in original_pacer_specs(slices)]


class FileDraws(hy.Draws):
    """Draws over the rows' campaigns and two more of the file, which have no row here."""

    def __init__(self, campaign: npt.NDArray[np.int64]) -> None:
        super().__init__(campaign)
        self.campaigns = np.concatenate([self.campaigns, np.array([10**6, 10**6 + 1])])


def draws_per_set(
    draws: hy.Draws, samples: Any, statistics: Any, replicates: int
) -> dict[Any, tuple[float, FloatArray]]:
    """D044 before its update: each set draws over its own campaigns."""
    keys = list(statistics)
    out = {}
    for k in keys:
        sample, f = statistics[k].sample, statistics[k].weighted
        campaign = draws.campaigns[samples[sample]]
        weights = anchor.campaign_draws(campaign)
        values = np.array([f(weights(q)) for q in range(replicates)])
        out[k] = (f(np.ones(campaign.size)), values)
    return out


def relative_per_replicate(
    first: float, second: float, fr: FloatArray, sr: FloatArray
) -> stats.Contrast:
    c = original_utility_contrast(first, second, fr, sr)
    with np.errstate(divide="ignore", invalid="ignore"):
        replicates = np.where(sr > 0, fr / sr - 1, fr - sr)
    return stats.Contrast(c.value, replicates, c.relative, c.second_not_positive)


BROKEN: dict[str, tuple[Any, str, Any, set[str]]] = {
    "AUC on calibrated scores": (hy, "model_score", calibrated_scores, {"auc on raw scores"}),
    "PROD's seeds unpaired (CTR 0 x CVR s)": (
        hy,
        "model_score",
        unpaired_prod,
        {"prod seeds paired"},
    ),
    "int8 PROD from the float32 CVR-DeepFM": (
        hy,
        "model_score",
        int8_prod_with_float32_cvr,
        {"prod seeds paired"},
    ),
    "calibration over in-scope rows": (hy, "day_means", means_in_scope, {"calibration"}),
    "numpy's pairwise sum for m_d": (hy, "day_means", means_pairwise, {"calibration"}),
    "Holm over F3 and F4 together": (hy, "holm_families", holm_jointly, {"families apart"}),
    "H3 beta = infinity Holm-adjusted": (hy, "labelled", always_holm, {"beta inf unadjusted"}),
    "the seed rule applied to LR's pacer contrasts": (
        hy,
        "pacer_specs",
        seeded_lr_pacers,
        {"no seed rule for lr pacers"},
    ),
    "draws over every campaign of the file": (hy, "Draws", FileDraws, {"one draw"}),
    "a draw per set over its own campaigns": (hy, "evaluate", draws_per_set, {"one draw"}),
    "the relative form chosen per replicate": (
        stats,
        "utility_contrast",
        relative_per_replicate,
        {"one form"},
    ),
    "H2's denominator as the mean of y": (
        hy,
        "cvr_ratio_function",
        lambda y, click, p: stats.mean_ratio_function(y, p),
        {"h2 denominator"},
    ),
    "H5 with pid": (hy, "H5_PACER", "pid", {"h5 with dual"}),
}


def test_the_checks_pass_before_any_change() -> None:
    assert failing() == set()


@pytest.mark.parametrize("variant", sorted(BROKEN))
def test_a_broken_variant_fails_its_checks(variant: str, monkeypatch: pytest.MonkeyPatch) -> None:
    module, name, replacement, checks = BROKEN[variant]
    monkeypatch.setattr(module, name, replacement)
    assert checks <= failing()


# Known answers beside the broken variants.


def test_h2_labels_at_the_interval_ends() -> None:
    above, below = float(np.nextafter(1.0, 2.0)), float(np.nextafter(1.0, 0.0))
    assert hy.h2_label([above, 1.2]) == "above observed"
    assert hy.h2_label([1.0, 1.2]) == "not distinguishable"
    assert hy.h2_label([0.8, below]) == "below observed"
    assert hy.h2_label([0.8, 1.0]) == "not distinguishable"
    assert hy.h2_label([0.9, 1.1]) == "not distinguishable"


def test_every_agreement_category() -> None:
    cats = hy.AGREEMENT
    cases = [
        ("higher", "higher", "agree"),
        ("lower", "lower", "agree"),
        ("higher", "undecided", "AUC only"),
        ("lower", "within 3%", "AUC only"),
        ("undecided", "lower", "utility only"),
        ("higher", "lower", "opposite"),
        ("lower", "higher", "opposite"),
        ("undecided", "within 3%", "neither"),
        ("not computed", "higher", "not computed"),
    ]
    for first, second, expected in cases:
        assert hy.agreement(first, second, cats) == expected
    assert hy.agreement("higher", "undecided", hy.BUDGET_AGREEMENT) == "unbudgeted only"
    assert hy.agreement("within 3%", "lower", hy.BUDGET_AGREEMENT) == "budgeted only"


def test_the_agreement_tables_pair_h1_with_h3_and_h3_with_h5(synthetic: Any) -> None:
    rows, scores, replays = synthetic
    parts = run_stages(rows, scores, replays)
    for c, label in zip(
        parts["stats-h1"]["h1"]["family"], ["higher", "lower", "undecided"], strict=True
    ):
        c["label"] = label
    for c, label in zip(
        parts["stats-h3"]["h3"]["family"], ["higher", "higher", "lower"], strict=True
    ):
        c["label"] = label
    for c, label in zip(
        parts["stats-h3"]["h3"]["beta_inf"], ["lower", "within 3%", "higher"], strict=True
    ):
        c["label"] = label
    f4 = ["lower", "higher", "undecided", "higher", "undecided", "higher"]
    for c, label in zip(parts["stats-pacing"]["h5"]["family"], f4, strict=True):
        c["label"] = label
    found = hy.hypotheses(parts)
    assert found["h3"]["agreement"] == {
        "ESMM over PROD": "agree",
        "ESMM over LR": "opposite",
        "PROD over LR": "utility only",
    }
    assert found["h5"]["agreement"] == {
        "0.25": {
            "ESMM over PROD": "agree",
            "ESMM over LR": "budgeted only",
            "PROD over LR": "unbudgeted only",
        },
        "0.5": {
            "ESMM over PROD": "opposite",
            "ESMM over LR": "neither",
            "PROD over LR": "agree",
        },
    }


def shifted(value: float, below_zero: int) -> FloatArray:
    values = value + 0.1 * np.linspace(-1, 1, 2_000)
    values[:below_zero] = -0.1
    return values


def test_h3_at_beta_infinity_reads_unadjusted_p() -> None:
    # p = 0.01, 0.04, 0.03; Holm gives 0.03, 0.06, 0.06.
    contrasts: list[stats.Contrast | None] = [
        stats.Contrast(0.5, shifted(0.5, k), relative=True, second_not_positive=0)
        for k in (10, 40, 30)
    ]
    seeds = [[0.5, 0.4, 0.6, 0.5, 0.5]] * 3
    specs = hy.utility_specs("inf")
    unadjusted = hy.labelled(specs, contrasts, seeds, holm_adjusted=False)
    assert [c["label"] for c in unadjusted] == ["higher"] * 3
    adjusted = hy.labelled(hy.utility_specs("1000"), contrasts, seeds)
    assert [c["label"] for c in adjusted] == ["higher", "undecided", "undecided"]


def test_a_contrast_s8_leaves_not_computed_counts_in_holm_with_p_1() -> None:
    contrasts: list[stats.Contrast | None] = [
        stats.Contrast(0.5, shifted(0.5, 10)),
        None,
        stats.Contrast(0.5, shifted(0.5, 30)),
    ]
    seeds = [[0.5] * 5, [], [0.5] * 5]
    records = hy.labelled(hy.auc_specs(), contrasts, seeds)
    assert records[1]["value"] == records[1]["p_holm"] == "not computed"
    assert [records[0]["p_holm"], records[2]["p_holm"]] == stats.holm([0.01, 1.0, 0.03])[::2]
    assert records[0]["p_holm"] == pytest.approx(0.03)


def test_a_reference_at_or_below_0_gives_the_absolute_form_in_every_replicate() -> None:
    rows, replays = hand_pacing()
    f3 = hy.stats_pacing(rows, replays, REPLICATES)["h4"]["family"]
    prod = f3[6]  # PROD, r = 0.25, pid over none: U(none) = -3
    assert (prod["model"], prod["r"], prod["name"]) == ("prod", 0.25, "pid over none")
    assert prod["relative"] is False and prod["value"] == 6.0
    assert "interval_90" not in prod and "within_3_percent" not in prod
    differences = []
    for q in range(REPLICATES):
        counts = np.bincount(
            np.random.default_rng([20261203, 7, q]).integers(0, 3, 3), minlength=3
        ).astype(np.float64)
        differences.append(
            row_order_sum(counts * np.ones(3)) - row_order_sum(counts * np.array([-5.0, 1, 1]))
        )
    assert prod["interval_95"] == list(stats.percentile_interval(np.array(differences)))
    assert prod["seeds"] == [6.0] * 5


def test_pacing_items_on_three_campaign_days() -> None:
    # spend / B: 0.95, 1.0, 0.75; binding: the first and the third.
    rows, replays = hand_pacing()
    pacers = hy.stats_pacing(rows, replays, 2)["h4"]["pacers"]
    item = next(p for p in pacers if (p["model"], p["r"], p["pacer"]) == ("esmm", 0.25, "none"))
    assert item["campaign_days"] == 3 and item["binding"] == 2
    assert item["median_spend_ratio"] == 0.95
    assert item["share_binding_spend_ratio_at_least_0_95"] == 0.5
    assert item["mean_tau"] == 1.75 / 3
    assert (item["value"], item["spend"], item["utility"]) == (52.0, 59.5, 3.0)
    assert item["seed"] == 0 and pacers[0]["seed"] is None


def test_the_campaign_sets_take_counts_from_one_draw() -> None:
    draws = hy.Draws(ROWS.campaign)
    clicked = ROWS.click == 1
    assert NO_CLICKS not in ROWS.campaign[clicked]
    for q in range(5):
        counts = draws.counts(q)
        everyone = counts[draws.index]
        np.testing.assert_array_equal(everyone, anchor.campaign_draws(ROWS.campaign)(q))
        np.testing.assert_array_equal(counts[draws.index[clicked]], everyone[clicked])
    np.testing.assert_array_equal(draws.positions(np.array([64, 3, 19], dtype=np.int64)), [7, 0, 3])
    with pytest.raises(ValueError, match="have no rows"):
        draws.positions(np.array([3, 5], dtype=np.int64))


def test_each_seed_calibrates_with_its_own_day_means() -> None:
    h3 = hy.stats_h3(ROWS, SCORES, GRAPHS, Y_BAR, 2)["h3"]
    days, day = np.unique(ROWS.timestamp // DAY, return_inverse=True)
    y = ROWS.y.astype(np.float64)

    def u(model: str, s: int) -> float:
        p = hy.calibrated(raw(model, s), day, days.size, Y_BAR)
        return row_order_sum(utility.empirical_utility(y, ROWS.cpo, ROWS.cost, p))

    for s in hy.SEEDS:
        assert h3["beta_inf"][0]["seeds"][s] == u("esmm", s) / u("prod", s) - 1
        assert h3["beta_inf"][1]["seeds"][s] == u("esmm", s) / u("lr", 0) - 1


def test_go_scores_give_their_own_beta_infinity_contrasts(synthetic: Any) -> None:
    rows, scores, _ = synthetic
    go = copy.deepcopy(scores)
    for s in hy.SEEDS:
        column = go[GRAPHS.file("esmm", s)]["pctcvr"]
        column[:] = np.float32(1.0) - column
    h3 = hy.stats_h3(rows, scores, GRAPHS, Y_BAR, 4, go_scores=go)["h3"]
    assert h3["go_scores"]["beta_inf"][2] == h3["beta_inf"][2]  # PROD over LR: same scores
    assert h3["go_scores"]["beta_inf"][0]["value"] != h3["beta_inf"][0]["value"]
    assert "go_scores" not in hy.stats_h3(rows, scores, GRAPHS, Y_BAR, 4)["h3"]
    only_go = hy.stats_h3(rows, scores, GRAPHS, Y_BAR, 4, go_scores=go, go_not_computed=["esmm"])
    assert only_go["h3"]["go_scores"]["beta_inf"][0]["value"] == "not computed"


def test_s8s_not_computed_models_pass_the_results_check(synthetic: Any) -> None:
    rows, scores, replays = synthetic
    without_prod = {k: v for k, v in scores.items() if "deepfm" not in k}
    without_esmm = {k: v for k, v in replays.items() if k[0] != "esmm"}
    parts = {
        "stats-h1": hy.stats_h1(rows, without_prod, GRAPHS, 4, ["prod"], ["lr"]),
        "stats-h2": hy.stats_h2(rows, without_prod, GRAPHS, 4, ["prod"]),
        "stats-h3": hy.stats_h3(rows, without_prod, GRAPHS, Y_BAR, 4, ["prod"]),
        "stats-pacing": hy.stats_pacing(rows, without_esmm, 4, ["esmm"]),
    }
    record = assembled(parts, dry_run=True)
    check_results(record)
    h1 = record["h1"]
    assert h1["family"][0]["value"] == "not computed" and h1["family"][1]["value"] != "not computed"
    assert h1["models"]["prod"]["auc"] == "not computed"
    assert h1["esmm_pub"]["auc"] == "not computed"
    assert h1["per_day"][0]["auc"]["prod"] == "not computed"
    assert record["int8"]["lr"]["auc"]["value"] == "not computed"
    assert record["int8"]["prod"]["auc"]["value"] == "not computed"
    assert record["int8"]["esmm"]["auc"]["seeds"] is not None
    assert record["h2"]["cvr_deepfm_ratio"] == "not computed"
    assert record["h3"]["agreement"]["ESMM over PROD"] == "not computed"
    assert record["h4"]["family"][12]["value"] == "not computed"  # ESMM's first
    assert record["h5"]["family"][2]["value"] != "not computed"  # PROD over LR at r = 0.25
    assert record["h5"]["agreement"]["0.25"]["PROD over LR"] == "not computed"  # H3 without PROD
    with pytest.raises(ValueError, match="missing"):
        hy.stats_pacing(rows, without_esmm, 4)
    with pytest.raises(ValueError, match="no scores"):
        hy.stats_h1(rows, without_prod, GRAPHS, 4)
    with pytest.raises(ValueError, match="are not models"):
        hy.stats_h2(rows, scores, GRAPHS, 4, ["ctr-deepfm"])


def test_replays_that_disagree_on_scope_budget_binding_or_totals_are_refused() -> None:
    rows, replays = hand_pacing()
    key = ("prod", 3, 0.5, "dual", 96)
    edits: list[tuple[str, Any, str]] = [
        ("campaign", np.array([1, 3, 2], dtype=np.int64), "campaign-days"),
        ("budget", np.array([10.0, 20.0, 41.0]), "budgets"),
        ("binding", np.array([1, 1, 1], dtype=np.uint8), "binding"),
        ("totals", {"utility": 7.0}, "sums to"),
    ]
    for field, value, match in edits:
        broken = dict(replays)
        broken[key] = dataclasses.replace(replays[key], **{field: value})
        with pytest.raises(ValueError, match=match):
            hy.stats_pacing(rows, broken, 2)


def test_a_saturated_score_records_an_infinite_log_loss_and_the_rest() -> None:
    """D032: a score of 0 with label 1 gives an infinite log loss on every replicate that draws
    its row; the level, the contrasts and the int8 change are recorded as D084 says and every
    other statistic is computed. Known answer: the interval at D040's positions with an infinite
    end, the p-value of METHODS 12, from the replicate values by hand."""
    scores = copy.deepcopy(SCORES)
    one, zero = int(np.flatnonzero(ROWS.y == 1)[0]), int(np.flatnonzero(ROWS.y == 0)[0])
    scores[GRAPHS.file("lr", None)]["p"][one] = np.float32(0.0)
    scores[GRAPHS.file("lr", None, int8=True)]["p"][zero] = np.float32(1.0)
    parts = run_stages(ROWS, scores, REPLAYS)
    h1, int8 = parts["stats-h1"]["h1"], parts["stats-h1"]["int8"]
    lr_p = scores[GRAPHS.file("lr", None)]["p"]
    weights = [reference_draw(q) for q in range(REPLICATES)]
    with np.errstate(divide="ignore"):
        lr = np.array([stats.log_loss(ROWS.y, lr_p, w) for w in weights])
        esmm = np.array([stats.log_loss(ROWS.y, raw("esmm", 0), w) for w in weights])
    assert 0 < np.isinf(lr).sum() < REPLICATES - 2  # some replicates draw the row, some do not

    def ends(values: FloatArray) -> list[Any]:
        v = np.sort(values)
        found = [v[int(0.025 * REPLICATES)], v[int(0.975 * REPLICATES)]]
        return [hy.recorded(float(x)) for x in found]

    level = h1["models"]["lr"]["log_loss"]
    assert level == {"value": "infinity", "interval_95": ends(lr)}
    assert level["interval_95"][1] == "infinity" and isinstance(level["interval_95"][0], float)
    assert isinstance(h1["models"]["lr"]["auc"]["interval_95"], list)
    by_name = {c["name"]: c for c in h1["log_loss_contrasts"]}
    contrast = by_name["ESMM - LR"]
    d = esmm - lr
    expected_p = min(1.0, 2 * min(int((d <= 0).sum()), int((d >= 0).sum())) / d.size)
    assert contrast["value"] == "-infinity" and contrast["interval_95"] == ends(d)
    assert contrast["interval_95"][0] == "-infinity"
    assert contrast["p"] == expected_p and contrast["mdd"] == "not finite"
    assert isinstance(by_name["ESMM - PROD"]["mdd"], float)
    change = int8["lr"]["log_loss"]
    assert change["value"] == "undefined" and change["mdd"] == "not finite"  # infinity - infinity
    assert isinstance(int8["lr"]["auc"]["interval_95"], list)
    for dry_run in (True, False):
        record = assembled(parts, dry_run)
        check_results(record)
        json.dumps(record, allow_nan=False)


def test_every_model_without_replays_leaves_h4_and_h5_not_computed() -> None:
    out = hy.stats_pacing(ROWS, {}, REPLICATES, hy.MODELS)
    for family in (out["h4"]["family"], out["h5"]["family"], out["h5"]["pid"]):
        assert {c["value"] for c in family} == {hy.NOT_COMPUTED}
    assert {c["value"] for c in out["h4"]["slices_96"]} == {hy.NOT_COMPUTED}
    assert {item["utility"] for item in out["h4"]["pacers"]} == {hy.NOT_COMPUTED}
