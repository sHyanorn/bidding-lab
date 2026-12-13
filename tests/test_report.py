"""The `report` command (D093 to D098): formats, placeholders, tables and the checks before it
writes. Known answers come from a hand-made fixture: the committed results with one contrast of
each kind put in by hand. Standard library and pytest only, as `report.py`."""

import copy
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from bidding_lab import report
from bidding_lab.report import NOT_COMPUTED, ReportError, Spot, StepError

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = Path(__file__).resolve().parent / "report"
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def committed() -> dict[str, Any]:
    """The committed sources of this checkout, with a stand-in commit for each."""
    sources = {n: report.read_source(ROOT / p) for n, p in report.SOURCES.items()}
    sources[report.COMMITS] = {n: COMMIT for n in report.SOURCES}
    return sources


def stats(**values: Any) -> dict[str, Any]:
    return values


# One contrast of each kind, by hand (plan M6.1): absolute; relative with the band; "not
# computed"; reported, with null label and seeds; p = 0; a 90% end against the band.
ABSOLUTE = stats(
    name="ESMM - PROD",
    first="esmm",
    second="prod",
    value=-0.00003,
    relative=False,
    interval_95=[-0.0019, 0.0007],
    p=0.366,
    mdd=0.0018,
    seed_rule=False,
    p_holm=0.4,
    label="undecided",
    seeds=[-0.00003, 0.0007, -0.0002, 0.0013, 0.0005],
)
RELATIVE = stats(
    name="ESMM over PROD",
    first="esmm",
    second="prod",
    beta="1000",
    value=-0.0108,
    relative=True,
    interval_95=[-0.0221, -0.0003],
    p=0.043,
    mdd=0.016,
    seed_rule=False,
    p_holm=0.086,
    interval_90=[-0.0208, -0.0018],
    within_3_percent=True,
    replicates_second_not_positive=0,
    label="within 3%",
    seeds=[-0.0108, 0.0025, -0.0108, 0.0147, 0.0108],
)
NOT_COMPUTED_CONTRAST = {
    "name": "ESMM over LR",
    "first": "esmm",
    "second": "lr",
    "beta": "1000",
    **{
        k: NOT_COMPUTED
        for k in ("value", "relative", "interval_95", "p", "mdd", "seed_rule", "p_holm")
    },
    "label": NOT_COMPUTED,
    "seeds": NOT_COMPUTED,
}
REPORTED = stats(
    name="ESMM - PROD",
    first="esmm",
    second="prod",
    value=6.2e-05,
    relative=False,
    interval_95=[-3.8e-05, 0.000178],
    p=0.257,
    mdd=0.000154,
    seed_rule=None,
    label=None,
    seeds=None,
)
P_ZERO = stats(
    name="ESMM over PROD",
    first="esmm",
    second="prod",
    r=0.5,
    pacer="dual",
    slices=24,
    value=0.0213,
    relative=True,
    interval_95=[0.0121, 0.0329],
    p=0.0,
    mdd=0.0086,
    seed_rule=True,
    p_holm=0.002,
    interval_90=[0.0135, 0.0312],
    within_3_percent=False,
    replicates_second_not_positive=0,
    label="higher",
    seeds=[0.0213, 0.01, 0.02, 0.015, 0.018],
)
BAND_END = stats(
    name="PROD over LR",
    first="prod",
    second="lr",
    beta="inf",
    value=0.012,
    relative=True,
    interval_95=[0.002, 0.031],
    p=0.011,
    mdd=0.012,
    seed_rule=False,
    interval_90=[0.004, 0.02996],
    within_3_percent=True,
    replicates_second_not_positive=0,
    label="within 3%",
    seeds=[0.012, 0.01, -0.002, 0.015, 0.018],
)
INSIDE = stats(
    name="dual over pid",
    first="dual",
    second="pid",
    model="lr",
    r=0.25,
    slices=24,
    value=0.012,
    relative=True,
    interval_95=[0.002, 0.022],
    p=0.02,
    mdd=0.012,
    seed_rule=None,
    p_holm=0.04,
    interval_90=[0.004, 0.02],
    within_3_percent=True,
    replicates_second_not_positive=0,
    label="higher",
    seeds=None,
)


def fixture() -> dict[str, Any]:
    sources = copy.deepcopy(committed())
    main = sources["main"]
    main["h1"]["family"][0] = copy.deepcopy(ABSOLUTE)
    main["h1"]["log_loss_contrasts"][0] = copy.deepcopy(REPORTED)
    main["h3"]["family"][0] = copy.deepcopy(RELATIVE)
    main["h3"]["family"][1] = copy.deepcopy(NOT_COMPUTED_CONTRAST)
    main["h3"]["agreement"]["ESMM over LR"] = NOT_COMPUTED
    main["h3"]["beta_inf"][2] = copy.deepcopy(BAND_END)
    main["h4"]["family"][2] = copy.deepcopy(INSIDE)
    main["h5"]["family"][3] = copy.deepcopy(P_ZERO)
    # Values at the boundaries the tables read against (D095), and outcomes that differ between
    # neighbouring columns, so that a dropped boundary or a swapped column changes a row.
    main["conditions"]["s3"]["design_mdd"] = 0.03249
    main["conditions"]["s4"]["ratios"]["25"] = 0.50004
    day = main["h3"]["per_day"][0]
    day["utilities"]["prod"] = -5.0
    day["contrasts"]["ESMM over PROD"] = -12.34
    rules = sources["anchor"]["runs"]["2^18"]["statistics"]["rules"]
    rules.update(r_A_interval_excludes_0=False, r_LC_within_t_LC=False)
    sources["finals"]["seed_0"][0]["same_predictions"] = False
    return sources


def table(name: str, sources: dict[str, Any]) -> list[str]:
    return report.build_table(name, sources, "test")


UTILITY = {"replicates_second_not_positive": 0, "relative": True, "mdd": 0.016}


@pytest.mark.parametrize(
    ("form", "value", "plus", "spot", "expected"),
    [
        ("auc", -0.0006037878, False, Spot(), "-0.0006"),
        ("auc", [-0.0019822, 0.0006459], True, Spot(), "[-0.0020, +0.0006]"),
        # A small negative value keeps its sign and a value; never "-0.0000" or "0.0000".
        ("auc", -0.00003, False, Spot(), "-0.000030"),
        ("auc", 0.00000999, True, Spot(), "+0.000010"),
        ("auc", 0.0, True, Spot(), "0.0000"),
        ("auc", -0.0, False, Spot(), "0.0000"),
        ("auc", 0.0325, False, Spot(boundaries=(0.0325,)), "0.0325"),
        ("auc", 0.03249, False, Spot(boundaries=(0.0325,)), "0.03249"),
        ("log_loss", 6.211e-05, True, Spot(), "+0.00006"),
        ("ece", 0.000468729, False, Spot(), "0.00047"),
        ("ratio", 1.00848, False, Spot(), "1.008"),
        ("ratio", 0.99996, False, Spot(), "0.99996"),
        ("ratio", 1.0, False, Spot(), "1.000"),
        ("ratio", 0.50004, False, Spot(boundaries=(0.5,)), "0.50004"),
        ("ratio", 0.50004, False, Spot(), "0.500"),
        ("utility", 1143.36299, False, Spot(), "1,143.4"),
        ("utility", -0.04, True, Spot(), "-0.040"),
        ("rel", -0.0107604, True, Spot(UTILITY, "value"), "-1.1%"),
        ("rel", -0.0003457, True, Spot(UTILITY, "interval_95"), "-0.035%"),
        ("rel", 0.02996, True, Spot(UTILITY, "interval_90"), "+2.996%"),
        ("rel", 0.02996, True, Spot(UTILITY, "interval_95"), "+3.0%"),
        ("rel", -0.03, True, Spot(UTILITY, "interval_90"), "-3.0%"),
        ("rel", 0.005977, True, Spot({**UTILITY, "mdd": 0.0086}, "value"), "+0.60%"),
        ("rel", 0.0086, False, Spot({**UTILITY, "mdd": 0.0086}, "mdd"), "0.86%"),
        ("rel", 12.34, True, Spot({**UTILITY, "relative": False}, "value"), "+12.3"),
        ("rel_day", -0.006969, True, Spot(per_day=True, day_utility=208.5), "-0.7%"),
        ("rel_day", -12.34, True, Spot(per_day=True, day_utility=0.0), "-12.3"),
        ("pct2", 0.1034397, True, Spot(), "+10.34%"),
        ("pct2", 3.3e-10, False, Spot(), "0.000000033%"),
        ("p", 0.0, False, Spot({}, "p_holm"), "< 0.001"),
        ("p", 0.366, False, Spot({}, "p"), "0.366"),
        ("gib", 1990332416, False, Spot(), "1.854"),
        ("seconds", 1342.4, False, Spot(), "1,342"),
        ("count", 3537873, False, Spot(), "3,537,873"),
        ("gain", 4.0, False, Spot(), "4"),
        ("gain", 0.5, False, Spot(), "0.5"),
        ("gain", 0.0, False, Spot(), "0"),
        ("epsilon", 54.844165761210206, False, Spot({}, "epsilon"), "54.8"),
        ("epsilon", 12.216773489967919, False, Spot({}, "epsilon"), "12.2"),
        ("epsilon", 0.1, False, Spot({}, "epsilon"), "0.100"),
        ("int8", -2.1959e-05, True, Spot(), "-2.2e-5"),
        ("int8", 0.0, True, Spot(), "0"),
        ("sci", 6.249999997923132e-06, False, Spot(), "6.25e-6"),
        ("sci", 0.033521, False, Spot(), "3.35e-2"),
        ("ms", 3.4029112, False, Spot(), "3.40"),
        ("ms", 0.08299, False, Spot(), "0.0830"),
        ("ms", 36.529272, False, Spot(), "36.5"),
        ("auc", NOT_COMPUTED, True, Spot(), NOT_COMPUTED),
        ("ratio", "not finite", False, Spot(), "not finite"),
        ("text", "records/counts.json", False, Spot(), "`records/counts.json`"),
        ("commit", COMMIT, False, Spot(), "0123456"),
        ("commit_full", COMMIT, False, Spot(), COMMIT),
        ("sha256", "ab" * 32, False, Spot(), "ab" * 32),
        ("label", "within 3%", False, Spot(), "within 3%"),
        ("label", "budgeted only", False, Spot(), "budgeted only"),
        ("yes_no", False, False, Spot(), "no"),
        ("holds", True, False, Spot(), "holds"),
        ("list", [], False, Spot(), "none"),
        ("list", [22, "x"], False, Spot(), "22, `x`"),
        ("signs", [-0.1, 0.2, 0, -0.3, 0.4], False, Spot(), "- + 0 - +"),
    ],
)
def test_formats_print_known_answers(
    form: str, value: Any, plus: bool, spot: Spot, expected: str
) -> None:
    assert report.format_value(form, value, plus, spot) == expected


@pytest.mark.parametrize(
    ("form", "value", "spot", "match"),
    [
        ("auc", 0.01, Spot(UTILITY, "value"), "key of a utility contrast"),
        ("log_loss", 0.01, Spot(UTILITY, "mdd"), "key of a utility contrast"),
        ("rel", 0.01, Spot({"relative": True, "mdd": 0.1}, "value"), "within a utility contrast"),
        ("rel", 0.01, Spot(UTILITY, "p"), "takes value, interval_95"),
        ("p", 0.01, Spot({}, "value"), "takes p and p_holm"),
        ("epsilon", 4.0, Spot({}, "k_p"), "takes epsilon, not k_p"),
        ("rel_day", 0.01, Spot(), "takes only"),
        ("auc", "0.5", Spot(), "takes a number"),
        ("ratio", True, Spot(), "takes a number"),
        ("utility", None, Spot(), "takes a number"),
        ("auc", [0.1, 0.2, 0.3], Spot(), "a list of two"),
        ("count", 4.0, Spot(), "takes an integer"),
        ("text", "a`b", Spot(), "backtick or a line break"),
        ("text", "a\nb", Spot(), "backtick or a line break"),
        ("list", ["a`b"], Spot(), "backtick or a line break"),
        ("list", [0.5], Spot(), "backtick|takes a string"),
        ("commit", "0123456", Spot(), "40 hexadecimal"),
        ("sha256", "AB" * 32, Spot(), "64 hexadecimal"),
        ("label", "large", Spot(), "not a label"),
        ("yes_no", "yes", Spot(), "true or false"),
        ("signs", [0.1, None], Spot(), "list of numbers"),
        ("percent", 0.1, Spot(), "unknown format"),
    ],
)
def test_formats_refuse_what_they_do_not_take(
    form: str, value: Any, spot: Spot, match: str
) -> None:
    with pytest.raises(StepError, match=match):
        report.format_value(form, value, False, spot)


def render_line(line: str, sources: dict[str, Any] | None = None) -> str:
    return report.render("t.md.in", line, sources or committed(), ())


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (
            '{{main:.h4.family[name="dual over pid",model=esmm,r=0.5,slices=24].value|+rel}}',
            "+4.5%",
        ),
        ('{{main:.h1.family[name="ESMM - PROD"].interval_95[0]|+auc}}', "-0.0020"),
        ('{{main:.h1.family[name="ESMM - PROD"].interval_95|+auc}}', "[-0.0020, +0.0006]"),
        ('{{main:.h3.family[name="ESMM over PROD",beta=1000].interval_90|+rel}}', "[-2.1%, -0.2%]"),
        ('{{main:.h5.agreement."0.25"."PROD over LR"|label}}', "budgeted only"),
        ('{{main:.conditions.s4.ratios."25"|ratio}}', "0.921"),
        ('{{main:.h3.per_day[day=22].contrasts."ESMM over PROD"|+rel_day}}', "-0.7%"),
        ("{{reads:[read=R6].utc|text}}", "`2026-12-06T11:40:59Z`"),
        ("{{commits:.main|commit}}", "0123456"),
        ("{{timing:.cells[model=lr,kind=int8,batch=256].ms_per_1000_rows|ms}}", "0.0916"),
        ('{{anchor:.runs."2^24".status|text}}', "`over memory limit`"),
        ('{{pacing:.selected.prod."0.5".pid.k_d|gain}}', "0"),
        ('{{pacing:.selected.esmm."0.5".dual.epsilon|epsilon}}', "16.5"),
        ("Lee et al. (2013), Xu et al. (2015) and Su et al. (2024), page 6", None),
        ("in Sections 7, 8 and 14 to 16 of PREREGISTRATION 1", None),
        ("`seed 2026` in a code span and [a link](https://arxiv.org/abs/1707.06409)", None),
        ("the 3% band at 0.95 and -3%, 2^18 columns, 2,000 replicates", None),
        ("Balseiro and Gur, pages 3952 to 3968", None),
    ],
)
def test_placeholders_print_their_values(line: str, expected: str | None) -> None:
    assert render_line(line) == (line if expected is None else expected)


@pytest.mark.parametrize(
    "line",
    [
        '{{main:.h2.ratio.label|expect="not distinguishable"}}',
        '{{pacing:.selected.lr."0.25".pid.k_p|expect=4}}',
        '{{pacing:.selected.lr."0.25".pid.k_p|expect=4.0}}',
        '{{main:.h3.family[name="ESMM over PROD",beta=1000].within_3_percent|expect=true}}',
        '{{main:.h3.family[name="ESMM over PROD",beta=1000].seed_rule|expect=false}}',
        '{{main:.h1.log_loss_contrasts[name="ESMM - PROD"].label|expect=null}}',
        '{{main:.h1.family[name="ESMM - LR"].label|expect=higher}}',
    ],
)
def test_assertions_that_hold_print_nothing(line: str) -> None:
    assert render_line(f"{line}{line}") == ""
    assert render_line(f"a {line}b") == "a b"


def test_a_line_of_assertions_only_is_left_out() -> None:
    text = 'one\n{{main:.h2.ratio.label|expect="not distinguishable"}}\ntwo\n\nthree'
    assert report.render("t", text, committed(), ()) == "one\ntwo\n\nthree"


@pytest.mark.parametrize(
    ("line", "match"),
    [
        (
            "{{main:.h9.family|label}}",
            r"t\.md\.in:1: \{\{main:\.h9\.family\|label\}\}: \.h9: no such key",
        ),
        ('{{main:.h3.family[name="ESMM over PROD",beta=inf].label|label}}', "matches 0 elements"),
        ("{{main:.h3.family[beta=1000].label|label}}", "matches 3 elements"),
        (
            '{{main:.h4.family[name="dual over pid",model=esmm,r=0.5].label|label}}',
            r"leaves out the identity keys \['slices'\]",
        ),
        ('{{main:.h3.family[name="ESMM over PROD"].label|label}}', r"leaves out .*'beta'"),
        ('{{main:.h1.family[name="ESMM - PROD"].interval_95[2]|auc}}', "out of range of 2"),
        ("{{main:.h1.family[0].value|auc}}", "an index on a list of objects"),
        ("{{main:.h1.family.value|auc}}", "no such key"),
        ("{{results:.h1|label}}", "results: unknown source"),
        ('{{main:.h1.family[name="ESMM - PROD"].value|percent}}', r"\|percent: unknown format"),
        ('{{main:.h1.family[name="ESMM - PROD"].label|auc}}', "takes a number"),
        ('{{main:.h3.family[name="ESMM over PROD",beta=1000].value|auc}}', "utility contrast"),
        ('{{main:.h1.family[name="ESMM - PROD"].mdd|p}}', "takes p and p_holm"),
        ("{{main:.h3.per_day[day=22].utilities.lr|rel_day}}", "takes only"),
        (
            '{{main:.h1.family[name="ESMM - PROD"].label|expect=higher}}',
            r"expect=higher: the value is 'undecided'",
        ),
        ('{{pacing:.selected.lr."0.25".pid.k_p|expect=4.5}}', "the value is 4.0"),
        ("{{main:.h2.ratio.label|expect=not distinguishable}}", "outside a placeholder"),
        ("{{main:.h1|}}", "unknown format"),
        ("{{main:|label}}", "no path"),
        ("{{main:.h1 label}}", "outside a placeholder"),
        ("a {{ b", r"\{\{ or \}\} outside a placeholder"),
        ("a }} b", r"\{\{ or \}\} outside a placeholder"),
        ('{{main:.h1.family[name="ESMM - PROD"].label|label}} {{table:labels}}', "stands alone"),
        ("ESMM gains 0.0006 here", r"0\.0006: a number in the prose that is not registered"),
        ("with 3.14.10", r"3\.14: a number in the prose"),
        ("rows 3,537,873", "3,537,873: a number"),
        ("Table 2 has 3537873", "3537873: a number"),
        ("in -0.5%", r"-0\.5%: a number"),
    ],
)
def test_placeholders_and_prose_stop_with_the_template_line_and_step(line: str, match: str) -> None:
    with pytest.raises(ReportError, match=match) as e:
        render_line(line)
    assert str(e.value).startswith("t.md.in:1: ")


def test_a_number_in_a_code_block_is_not_prose() -> None:
    text = "```\nuv run bidding-lab report 3.14.10\n```\nafter"
    assert report.render("t", text, committed(), ()) == text


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("{{table:anchor}}\n{{table:labels}}\n{{table:serving}}", "expected .* once each in order"),
        ("{{table:labels}}\n{{table:anchor}}\n{{table:pacers}}\n{{table:serving}}", "in order"),
        (
            "{{table:anchor}}\n{{table:labels}}\n{{table:pacers}}\n{{table:serving}}\n"
            "{{table:serving}}",
            "once each",
        ),
        ("{{table:anchor}}\n{{table:h2}}", r"t:2: \{\{table:h2\}\}: not a table of this template"),
        ("{{table:figure}}", "not a table of this template"),
        ("{{table:anchor}} and text", "stands alone on its line"),
    ],
)
def test_a_template_holds_its_own_tables_once_each_in_order(text: str, match: str) -> None:
    with pytest.raises(ReportError, match=match):
        report.render("t", text, committed(), report.README_TABLES)


def test_the_test_templates_render_with_every_table() -> None:
    sources = committed()
    for name, tables in (
        ("README.md.in", report.README_TABLES),
        ("RESULTS.md.in", report.RESULTS_TABLES),
    ):
        text = (TEMPLATES / name).read_text(encoding="utf-8")
        rendered = report.render(name, text, sources, tables)
        separators = [line for line in rendered.split("\n") if line.startswith("|---|")]
        assert "{{" not in rendered and len(separators) == len(tables)


# Known answers in the tables, from the hand-made contrasts. Each row's interval ends in order,
# its 95% interval apart from its 90% interval, its own label, and its signs.


def test_the_labels_table_prints_each_kind_of_contrast() -> None:
    rows = table("labels", fixture())
    expected = [
        "| H1, F1 | ESMM - PROD | -0.000030 | [-0.0019, +0.0007] | 0.400 | 0.0018 | fails | n/a "
        "| n/a | undecided |",
        "| H1, F1 | ESMM - LR | +0.0096 | [+0.0068, +0.0130] | < 0.001 | 0.0045 | holds | n/a "
        "| n/a | higher |",
        "| H2 | `R` | 1.008 | [0.954, 1.076] | n/a | n/a | n/a | n/a | n/a | not distinguishable |",
        "| H3, F2 | ESMM over PROD, β = 1000 | -1.1% | [-2.2%, -0.030%] | 0.086 | 1.6% | fails "
        "| [-2.1%, -0.2%] | yes | within 3% |",
        "| H3, F2 | ESMM over LR, β = 1000 | " + " | ".join([NOT_COMPUTED] * 8) + " |",
        "| H3, β = ∞ | PROD over LR, β = ∞ | +1.2% | [+0.2%, +3.1%] | 0.011 | 1.2% | fails "
        "| [+0.4%, +2.996%] | yes | within 3% |",
        "| H5, F4 | ESMM over PROD, `r` = 0.5 | +2.13% | [+1.21%, +3.29%] | 0.002 | 0.86% "
        "| holds | [+1.35%, +3.12%] | no | higher |",
    ]
    for row in expected:
        assert row in rows, row
    assert len(rows) == 2 + 16


def test_the_family_tables_print_p_holm_seeds_and_labels_beside_their_own_values() -> None:
    sources = fixture()
    assert table("h1-family", sources)[2] == (
        "| ESMM - PROD | -0.000030 | [-0.0019, +0.0007] | 0.366 | 0.400 | 0.0018 | fails "
        "| - + - + + | undecided |"
    )
    h3 = table("h3-family", sources)
    assert h3[2] == (
        "| ESMM over PROD | -1.1% | [-2.2%, -0.030%] | 0.043 | 0.086 | 1.6% | [-2.1%, -0.2%] "
        "| yes | fails | - + - + + | within 3% |"
    )
    assert h3[3] == "| ESMM over LR | " + " | ".join([NOT_COMPUTED] * 10) + " |"
    assert table("h3-beta-inf", sources)[4] == (
        "| PROD over LR | +1.2% | [+0.2%, +3.1%] | 0.011 | 1.2% | [+0.4%, +2.996%] | yes "
        "| fails | + + - + + | within 3% |"
    )
    assert table("h5-family", sources)[5] == (
        "| 0.5 | ESMM over PROD | +2.13% | [+1.21%, +3.29%] | < 0.001 | 0.002 | 0.86% "
        "| [+1.35%, +3.12%] | no | holds | + + + + + | higher |"
    )
    assert table("h1-log-loss", sources)[2] == (
        "| ESMM - PROD | +0.00006 | [-0.00004, +0.00018] | 0.257 | 0.00015 |"
    )
    assert table("h4-family", sources)[4] == (
        "| LR | 0.25 | dual over pid | +1.2% | [+0.2%, +2.2%] | 0.020 | 0.040 | 1.2% "
        "| [+0.4%, +2.0%] | yes | n/a | n/a | higher |"
    )


def test_agreement_and_pacer_tables_read_each_pair_from_its_own_contrasts() -> None:
    sources = fixture()
    assert table("h3-agreement", sources)[2:] == [
        "| ESMM over PROD | undecided | within 3% | neither |",
        f"| ESMM over LR | higher | {NOT_COMPUTED} | {NOT_COMPUTED} |",
        "| PROD over LR | higher | higher | agree |",
    ]
    assert table("h5-agreement", sources)[5] == (
        "| 0.5 | ESMM over PROD | within 3% | higher | neither |"
    )
    assert table("pacers", sources)[2] == (
        "| LR | 0.25 | +38.6%, higher | +48.7%, higher | +1.2%, higher, inside (-3%, 3%) |"
    )


def test_the_anchor_and_serving_tables() -> None:
    sources = committed()
    assert table("anchor", fixture())[2:] == [
        "| `r_A` (`U_A`, β = 1000) | +10.34% | [+9.81%, +10.86%] | +12.32% "
        "| 3.00% (same construction: 2.99%) | yes | yes | no |",
        "| `r_LC` (`U_LC`, β = 1000) | -12.14% | [-13.30%, -11.01%] | -14.15% | 4.37% | no | yes "
        "| yes |",
    ]
    assert table("serving", sources)[2:] == [
        "| LR | 3.40 | 0.0830 | 3.05 | 0.0916 |",
        "| PROD | 36.5 | 6.64 | 24.3 | 2.72 |",
        "| ESMM | 51.2 | 11.4 | 25.2 | 4.34 |",
    ]


def test_the_conditions_and_checks_tables() -> None:
    sources = fixture()
    # S3's design MDD and S4's ratio next to their boundaries print the side they lie on.
    assert table("conditions", sources)[2] == (
        "| S3 | design MDD 0.03249 against 0.0325; triggered: no | `records/counts.json` |"
    )
    days = table("test-days", sources)
    assert days[2] == "| 22 | 528,347 | 195,055 | 6,979 | 1.027 |"
    assert days[5] == "| 25 | 507,128 | 188,189 | 6,542 | 0.50004 |"
    assert table("s5", sources)[2:6] == [
        "| S5a: rows with a missing value in a used column, removed | all days | 0 | n/a | n/a "
        "| n/a |",
        "| S5b: λ fit rows whose delay is not positive, left out | days 1 to 20 | 0 | 267,497 "
        "| n/a | n/a |",
        "| S5c: rows with `cpo <= 0` | all days | 0 | 16,468,027 | 0.00% | 6% |",
        "| S5c: rows with `cpo <= 0` | days 0 to 28 | 0 | 15,505,749 | 0.00% | 6% |",
    ]
    assert table("s5", sources)[6] == (
        "| S5c: rows with `cpo <= 0` | days 22 to 28 | 0 | 3,537,873 | 0.00% | 6% |"
    )
    assert (
        table("s5", sources)[-1]
        == "| rows of day 30, not copied | day 30 | 468,451 | n/a | n/a | n/a |"
    )
    assert table("finals", sources)[2:4] == [
        "| CTR-DeepFM | 37 | 0.00000 | yes | no | none | none |",
        "| CVR-DeepFM | 64 | 0.00000 | yes | yes | none | none |",
    ]


def test_the_anchor_detail_tables() -> None:
    sources = committed()
    assert table("anchor-lambda", sources)[2:] == [
        "| λ as registered, the notebook's gradient | 6.25e-6 | 1 | 13 "
        "| `CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL` |",
        "| λ of the paper | 6.25e-6 | n/a | n/a | n/a |",
        "| Relative difference, registered against the paper | 0.000000033% | n/a | n/a "
        "| flagged: no |",
        "| λ with the exact derivative, the same call | 7.59e-6 | 3 | 8 "
        "| `CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL` |",
        "| λ with the exact derivative, its root | 3.98e-6 | 21 | 22 | `converged` |",
    ]
    bidders = table("anchor-bidders", sources)
    assert (
        "| LCB | `U_A` | 1000 | 1,853.4 | [1,817.0, 1,891.7] | 37.4 | [1,438.9, 2,296.5] | 428.8 "
        "| 1,679.0 ± 31.0 |"
    ) in bidders
    assert "| AB | win rate | n/a | 0.879 | n/a | n/a | n/a | n/a | 0.890 |" in bidders


def test_the_model_tables_name_each_row_by_its_own_key() -> None:
    sources = fixture()
    assert table("h1-ctr-cvr", sources)[2:] == [
        "| CTR AUC, test rows | ESMM | 0.6927 | [0.6842, 0.7011] |",
        "| CTR AUC, test rows | CTR-DeepFM | 0.6924 | [0.6838, 0.7009] |",
        "| CVR AUC, clicked test rows | ESMM | 0.8566 | [0.8323, 0.8748] |",
        "| CVR AUC, clicked test rows | CVR-DeepFM | 0.8572 | [0.8327, 0.8756] |",
    ]
    assert table("h3-utilities", sources)[2:] == [
        "| LR | 1,143.4 | [859.3, 1,460.8] | 2,731.6 | [2,229.3, 3,299.7] | 0.955 |",
        "| PROD | 1,314.8 | [1,016.7, 1,646.8] | 2,759.6 | [2,260.7, 3,328.7] | 0.934 |",
        "| ESMM | 1,300.6 | [1,001.8, 1,631.1] | 2,776.1 | [2,274.2, 3,346.3] | 0.944 |",
    ]
    raw = table("h3-raw", sources)
    assert raw[2:6] == [
        "| 1000 | LR | 1,151.3 | [870.4, 1,465.7] | n/a | n/a | n/a | n/a |",
        "| 1000 | PROD | 1,310.7 | [1,015.5, 1,638.4] | n/a | n/a | n/a | n/a |",
        "| 1000 | ESMM | 1,304.6 | [1,007.3, 1,630.9] | n/a | n/a | n/a | n/a |",
        "| 1000 | ESMM over PROD | -0.5% | [-1.6%, +0.5%] | 0.375 | 1.5% | [-1.4%, +0.4%] | yes |",
    ]
    assert raw[11] == (
        "| ∞ | ESMM over PROD | +0.88% | [+0.24%, +1.56%] | 0.010 | 0.93% | [+0.34%, +1.45%] "
        "| yes |"
    )
    # Day 22's PROD utility is negative by hand: ESMM over PROD prints as a difference, the
    # other two, whose second model is LR, as percentages (D081).
    assert table("h3-per-day", sources)[2] == (
        "| 22 | 179.0 | -5.0 | 207.1 | -12.3 | +15.7% | +16.5% |"
    )
    f4 = [row for row in table("slices-96", sources) if row.startswith("| F4 ")]
    assert len(f4) == 6 and all(" | `dual` | " in row for row in f4)
    assert f4[0].startswith("| F4 | n/a | 0.25 | `dual` | ESMM over PROD | ")


def test_the_pacer_serving_and_provenance_tables() -> None:
    sources = fixture()
    assert table("h4-pacers", sources)[2] == (
        "| LR | n/a | 0.25 | `none` | 24 | 2,977 | 2,954 | 1,000.6 | 1,253.3 | 252.7 | 0.9999 "
        "| 1.000 | 0.496 |"
    )
    exports = table("exports", sources)
    assert exports[2] == "| `final-ctr-deepfm-37-seed0.pt` | `p` | 1.79e-7 | 0 | 3.35e-2 | yes |"
    assert exports[-1] == "| `trial-lr-1.pt` | `p` | 0 | 0 | 0 | no |"
    assert table("reads", sources)[2] == (
        "| R4 | `2026-12-05T02:07:31Z` | c3175f6c2a3cfd368a32ad54baa3d63595cbf37b | n/a "
        "| 340be63c7750e821e16d72eb1a3a8b9b0f4166df7e46afb802b116ec93bdfbdc "
        "| 028afd404a62cece426e8151ff66a8e276b9638d82320dc4edae3435f23d3293 |"
    )
    assert table("provenance", sources)[3:5] == [
        "| Code commit | c3175f6c2a3cfd368a32ad54baa3d63595cbf37b "
        "| da5b609c7a51808851c1e2c50879a710363d5c90 |",
        "| Entry commit | ee11cc6fb75e1df4c71544960f5cdf2bdc3a2f83 "
        "| 46955a623f4eb01e52c70ad43683c36445beda49 |",
    ]


def test_the_post_hoc_table_divides_the_h4_totals_and_matches_h5() -> None:
    sources = committed()
    assert table("h5-post-hoc", sources)[2:] == [
        "| 0.25 | `none` | +0.39% | -3.86% |",
        "| 0.25 | `pid` | -0.04% | -2.21% |",
        "| 0.25 | `dual` | +0.94% | -1.25% |",
        "| 0.5 | `none` | +1.53% | -2.93% |",
        "| 0.5 | `pid` | +1.34% | -1.27% |",
        "| 0.5 | `dual` | +1.01% | +0.37% |",
    ]
    # The fixture's F4 ESMM over PROD at r = 0.5 is not the ratio of the h4 totals.
    with pytest.raises(ReportError, match=r"dual, 0\.5: ESMM over PROD is .* in h5"):
        table("h5-post-hoc", fixture())
    sources["main"]["h4"]["pacers"][14]["utility"] += 1.0
    with pytest.raises(ReportError, match=r"pid, 0\.25: ESMM over PROD"):
        table("h5-post-hoc", sources)
    sources = committed()
    sources["main"]["h4"]["pacers"][12]["spend"] = 0.0
    with pytest.raises(ReportError, match="PROD, 0.25, none: spend or utility not positive"):
        table("h5-post-hoc", sources)


@pytest.mark.parametrize(
    ("name", "change", "match"),
    [
        ("h3-family", lambda m: m["h3"]["family"][2].update(seed_rule=None), "true or false"),
        ("h3-family", lambda m: m["h3"]["family"][2].pop("interval_90"), "'interval_90'"),
        ("labels", lambda m: m["h3"]["beta_inf"][0].update(within_3_percent=None), "true or false"),
        ("labels", lambda m: m["h1"]["family"][0].update(interval_90=[0.1, 0.2]), "not relative"),
        ("h4-family", lambda m: m["h4"]["family"][0].update(seed_rule=True), "null seed rule"),
        ("h4-pacers", lambda m: m["h4"]["pacers"][12].update(seed=None), "takes a number"),
        (
            "h4-pacers",
            lambda m: m["h4"]["pacers"][0].update(share_binding_spend_ratio_at_least_0_95=None),
            "null share",
        ),
    ],
)
def test_a_null_or_missing_key_prints_n_a_only_where_allowed(
    name: str, change: Any, match: str
) -> None:
    sources = committed()
    change(sources["main"])
    with pytest.raises(ReportError, match=match):
        table(name, sources)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda m: m["h1"]["family"].pop(), r"main:\.h1\.family: expected 3 elements, got 2"),
        (
            lambda m: m["h3"]["family"].reverse(),
            r"main:\.h3\.family\[0\]: expected .*'ESMM over PROD'",
        ),
        (lambda m: m["h4"]["family"][0].update(slices=96), r"main:\.h4\.family\[0\]"),
        (lambda m: m["h5"]["family"][0].update(beta="inf"), r"other \['beta'\]"),
        (lambda m: m["h4"]["pacers"].pop(0), "expected 36 elements"),
        (lambda m: m["h3"]["per_day"].pop(), "expected 7 elements"),
        (lambda m: m["stages"].reverse(), r"main:\.stages\[0\]"),
        (lambda m: m["scores_comparison"]["graphs"].pop(), "expected 16 elements"),
        (lambda m: m["h1"]["models"]["lr"].pop("ece"), "KeyError 'ece'"),
        (lambda m: m["h3"]["family"][0].update(label="large"), "not a label"),
    ],
)
def test_tables_check_the_lists_they_read(change: Any, match: str) -> None:
    sources = committed()
    change(sources["main"])
    text = (TEMPLATES / "RESULTS.md.in").read_text(encoding="utf-8")
    with pytest.raises(ReportError, match=match):
        report.render("RESULTS.md.in", text, sources, report.RESULTS_TABLES)


def results_text(sources: dict[str, Any]) -> str:
    text = (TEMPLATES / "RESULTS.md.in").read_text(encoding="utf-8")
    return report.render("RESULTS.md.in", text, sources, report.RESULTS_TABLES)


def cells(*values: str) -> str:
    return "| " + " | ".join(values) + " |"


def contrast_form(path: tuple[str, ...], c: dict[str, Any]) -> str:
    if path[0] == "int8":
        return "int8"
    if "replicates_second_not_positive" in c or path[0] in ("h3", "h4", "h5"):
        return "rel"
    return "log_loss" if "log_loss_contrasts" in path else "auc"


def level_form(path: tuple[str, ...]) -> str:
    if "log_loss" in path:
        return "log_loss"
    if "mean_ratio" in path or path[0] == "h2":
        return "ratio"
    return "utility" if path[0] == "h3" else "auc"


def missing(main: dict[str, Any], text: str) -> list[str]:
    """Every contrast and level of D075 whose value and 95% interval are not side by side in
    `text`, and every per-day row, pacer row, agreement and point value that is not there."""
    lost: list[str] = []

    def walk(x: Any, path: tuple[str, ...]) -> None:
        if path[:2] == ("h3", "go_scores"):
            return
        if isinstance(x, dict) and "name" in x and "first" in x:
            form = contrast_form(path, x)
            value = [report.at(x, k, form, True) for k in ("value", "interval_95")]
            if path[0] == "int8":
                name = [report.NAMES[path[1]], "AUC" if path[2] == "auc" else "log loss"]
            else:
                name = [x["name"]]
            needle = cells(*name, *value)
        elif isinstance(x, dict) and {"value", "interval_95"} <= set(x):
            needle = cells(*report.level(x, level_form(path)))
        elif isinstance(x, dict | list):
            items = x.items() if isinstance(x, dict) else enumerate(x)
            for k, v in items:
                walk(v, (*path, str(k)))
            return
        else:
            return
        if needle not in text:
            lost.append(f"{'.'.join(path)}: {needle}")

    for key in ("h1", "h2", "h3", "h4", "h5", "int8"):
        walk(main[key], (key,))
    f = report.format_value
    needles = []
    for day in main["h1"]["per_day"]:
        levels = [f("auc", v) for v in day["auc"].values()]
        contrasts = [f("auc", v, True) for v in day["contrasts"].values()]
        needles.append(cells(str(day["day"]), *levels, *contrasts))
    for day in main["h3"]["per_day"]:
        levels = [f("utility", v) for v in day["utilities"].values()]
        contrasts = [
            f("rel_day", v, True, Spot(per_day=True, day_utility=report.day_utility(main, day, n)))
            for n, v in day["contrasts"].items()
        ]
        needles.append(cells(str(day["day"]), *levels, *contrasts))
    for x in main["h4"]["pacers"]:
        values = [f("count", x["campaign_days"]), f("count", x["binding"])]
        values += [f("utility", x[k]) for k in ("utility", "value", "spend")]
        needles.append(cells(*values))
    h1 = {(c["first"], c["second"]): c for c in main["h1"]["family"]}
    for c in main["h3"]["family"]:
        auc = h1[(c["first"], c["second"])]
        category = main["h3"]["agreement"][c["name"]]
        needles.append(
            cells(c["name"], f("label", auc["label"]), f("label", c["label"]), f("label", category))
        )
    beta_inf = {c["name"]: c for c in main["h3"]["beta_inf"]}
    for c in main["h5"]["family"]:
        r = json.dumps(c["r"])
        category = main["h5"]["agreement"][r][c["name"]]
        unbudgeted = f("label", beta_inf[c["name"]]["label"])
        needles.append(
            cells(r, c["name"], unbudgeted, f("label", c["label"]), f("label", category))
        )
    needles += [f("ece", x["ece"]) for x in main["h1"]["models"].values()]
    needles += [f("ratio", rate) for rate in main["h3"]["win_rates"].values()]
    needles.append(f("auc", main["h1"]["esmm_pub"]["paper_gain"]))
    for by_statistic in main["int8"].values():
        for c in by_statistic.values():
            if isinstance(c["seeds"], list):
                needles.append(", ".join(f("int8", v, True) for v in c["seeds"][1:]))
    lost += [n for n in needles if n not in text]
    return lost


def test_every_contrast_and_level_of_the_committed_results_is_rendered() -> None:
    sources = committed()
    assert missing(sources["main"], results_text(sources)) == []


def test_the_completeness_check_finds_a_left_out_row() -> None:
    sources = committed()
    text = results_text(sources)
    row = table("h1-ctr-cvr", sources)[-1]
    assert row in text
    needle = cells(*report.level(sources["main"]["h1"]["cvr_auc"]["cvr_deepfm"], "auc"))
    lost = missing(sources["main"], text.replace(row + "\n", ""))
    assert lost == [f"h1.cvr_auc.cvr_deepfm: {needle}"]


# The checks before rendering (D093) and the files written (D098), in a repository of the
# committed sources and the test templates.


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


def commit_all(repo: Path, message: str) -> None:
    git(repo, "add", "--all")
    git(repo, "-c", "user.name=t", "-c", "user.email=t", "commit", "--quiet", "-m", message)


def make_repo(root: Path, ignored: str | None = None) -> Path:
    """A repository of the committed sources and the test templates; `ignored` is left out of
    the commit by `.git/info/exclude`."""
    repo = root / "repo"
    for path in report.SOURCES.values():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, repo / path)
    for template, _, _ in report.TEMPLATES:
        (repo / template).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(TEMPLATES / template.name, repo / template)
    git(root, "init", "--quiet", str(repo))
    if ignored is not None:
        (repo / ".git" / "info" / "exclude").write_text(ignored + "\n", encoding="utf-8")
    commit_all(repo, "sources")
    return repo


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return make_repo(tmp_path)


def test_report_writes_both_files_and_check_passes(repo: Path) -> None:
    assert report.report_command(repo, check=True) == 1
    assert report.report_command(repo, check=False) == 0
    readme = (repo / report.README).read_bytes()
    assert readme.startswith(
        b"<!-- Generated by bidding-lab report from docs/report/README.md.in. Edit the template, "
        b"not this file. -->\n# A test template\n"
    )
    assert b"\r" not in readme
    results = (repo / report.RESULTS).read_text(encoding="utf-8")
    assert f"| Results commit | {git(repo, 'rev-parse', 'HEAD')} |" in results
    assert report.report_command(repo, check=True) == 0


def test_check_names_the_file_and_its_first_line_that_differs(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert report.report_command(repo, check=False) == 0
    path = repo / report.RESULTS
    lines = path.read_text(encoding="utf-8").split("\n")
    lines[4] += " "
    path.write_bytes("\n".join(lines).encode("utf-8"))
    capsys.readouterr()
    assert report.report_command(repo, check=True) == 1
    assert "docs/RESULTS.md differs from the rendered file at line 5" in capsys.readouterr().err
    (repo / report.README).unlink()
    assert report.report_command(repo, check=True) == 1
    assert "README.md is missing" in capsys.readouterr().err


def test_a_failure_writes_neither_file(repo: Path) -> None:
    (repo / report.RESULTS_TEMPLATE).write_text("{{table:h2}}\n", encoding="utf-8")
    assert report.report_command(repo, check=False) == 1
    assert not (repo / report.README).exists() and not (repo / report.RESULTS).exists()


def edit_json(repo: Path, name: str, change: Any) -> None:
    path = repo / report.SOURCES[name]
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda m: m.update(role="validation"), "expected role test and dry_run false"),
        (lambda m: m.update(dry_run=True), "expected role test and dry_run false"),
        (lambda m: m["h3"].update(go_scores={}), "h3.go_scores is present"),
        (lambda m: m.pop("inputs"), "results/main.json: no inputs"),
    ],
)
def test_the_main_results_must_be_the_main_reads(repo: Path, change: Any, match: str) -> None:
    edit_json(repo, "main", change)
    commit_all(repo, "changed")
    with pytest.raises(ReportError, match=match):
        report.load_sources(repo)


def test_a_record_committed_again_after_r6_is_refused(repo: Path) -> None:
    edit_json(repo, "exports", lambda e: e.update(utc="2026-12-07T00:00:00Z"))
    commit_all(repo, "exports again")
    with pytest.raises(ReportError, match="records/exports.json: SHA-256 .* the main read used"):
        report.load_sources(repo)


def test_a_changed_untracked_or_missing_source_is_refused(repo: Path) -> None:
    path = repo / report.SOURCES["pacing"]
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ReportError, match="records/pacing.json: untracked or changed from HEAD"):
        report.load_sources(repo)
    git(repo, "checkout", "--", "records/pacing.json")
    git(repo, "rm", "--quiet", "--cached", "records/timing.json")
    git(repo, "-c", "user.name=t", "-c", "user.email=t", "commit", "--quiet", "-m", "untrack")
    with pytest.raises(ReportError, match="records/timing.json: untracked or changed"):
        report.load_sources(repo)
    (repo / "records" / "timing.json").unlink()
    with pytest.raises(ReportError, match="records/timing.json: missing, last changed in"):
        report.load_sources(repo)


def test_an_ignored_or_never_committed_source_is_refused(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, ignored="records/timing.json")
    with pytest.raises(ReportError, match="records/timing.json: untracked or changed"):
        report.load_sources(repo)
    (repo / "records" / "timing.json").unlink()
    with pytest.raises(ReportError, match="records/timing.json: no commit"):
        report.load_sources(repo)


def test_a_shallow_clone_is_refused(repo: Path, tmp_path: Path) -> None:
    commit_all_empty = ["-c", "user.name=t", "-c", "user.email=t", "commit", "--quiet"]
    git(repo, *commit_all_empty, "--allow-empty", "-m", "later")
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "--quiet", "--depth", "1", repo.as_uri(), str(clone))
    with pytest.raises(ReportError, match="shallow clone"):
        report.load_sources(clone)


def test_the_sources_carry_each_files_commit(repo: Path) -> None:
    first = git(repo, "rev-parse", "HEAD")
    edit_json(repo, "timing", lambda t: t.update(load_after=0.91))
    commit_all(repo, "timing again")
    commits = report.load_sources(repo)[report.COMMITS]
    assert commits["timing"] == git(repo, "rev-parse", "HEAD") != first
    assert commits["main"] == first
