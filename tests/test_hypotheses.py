"""The statistics of PREREGISTRATION 8 and 9 (D075 to D078): the results file's keys."""

import copy
from collections.abc import Iterator
from typing import Any

import pytest

from bidding_lab import hypotheses as hy
from bidding_lab.hypotheses import Graphs, ResultsRefused, Spec, check_results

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
    pipeline = {"read", "versions", "rows", "conditions", "scores_comparison", "stages"}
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
