import math
from pathlib import Path

import pytest

from bidding_lab.cli import main
from bidding_lab.counts import write_counts
from bidding_lab.data import SHA256
from bidding_lab.design import (
    S3_MDD,
    design,
    design_mdd,
    hanley_mcneil_se,
    report,
    s1_passes,
    s2_failures,
    s3_triggered,
    s4_flagged,
)
from bidding_lab.synthetic import random_rows, write_tsv_gz


def test_hanley_mcneil_se_on_a_hand_worked_case() -> None:
    # A = 0.8, n_A = 10, n_N = 20: Q1 = 2/3, Q2 = 32/45, so
    # SE^2 = [4/25 + 9 (2/3 - 16/25) + 19 (32/45 - 16/25)] / 200 = (394/225) / 200.
    assert hanley_mcneil_se(0.8, 10, 20) == pytest.approx(0.0935711257, rel=1e-9)
    assert hanley_mcneil_se(0.8, 10, 20) == pytest.approx(math.sqrt(394 / 45_000), rel=1e-12)


def test_design_mdd_on_a_hand_worked_case() -> None:
    # 2.80 x sqrt(2 (1 - 0.8)) x SE of the case above.
    assert design_mdd(0.8, 10, 20, 0.8) == pytest.approx(0.1657028130, rel=1e-9)


@pytest.mark.parametrize(
    ("a", "n_0325", "n_010"),
    [(0.65, 267, 2_812), (0.70, 257, 2_713), (0.80, 212, 2_231)],
)
def test_design_mdd_matches_section_10(a: float, n_0325: int, n_010: int) -> None:
    # PREREGISTRATION 10: with 3,850,000 negatives and rho = 0.8, the design MDD reaches
    # 0.0325 and 0.010 first at these n_A.
    def mdd(n_pos: int) -> float:
        return design_mdd(a, n_pos, 3_850_000, 0.8)

    assert mdd(n_0325 - 1) > 0.0325 >= mdd(n_0325)
    assert mdd(n_010 - 1) > 0.010 >= mdd(n_010)


def test_se_without_positives_is_infinite() -> None:
    assert hanley_mcneil_se(0.65, 0, 100) == math.inf


def days_with(rows: int, conversions: int, n_days: int = 30) -> list[dict[str, int]]:
    return [
        {
            "day": d,
            "rows": rows,
            "clicks": 100 + d,
            "conversion_rows": conversions,
            "lc": 10 + d,
            "click_lc": 5 + d,
        }
        for d in range(n_days)
    ]


def test_design_sums_the_registered_days() -> None:
    v = design(days_with(rows=1_024, conversions=32))
    assert v.test_rows == 7 * 1_024  # days 22 to 28; day 29 is left out
    assert v.n_pos == sum(5 + d for d in range(22, 29))
    assert v.lc_without_click == 7 * 5
    assert v.ctcvr_train == sum(5 + d for d in range(19))
    assert v.ctcvr_validation == sum(5 + d for d in range(19, 22))
    assert v.clicks_train == sum(100 + d for d in range(19))
    assert v.se[0.65] == hanley_mcneil_se(0.65, v.n_pos, 7 * 1_024 - v.n_pos)
    assert len(v.mdd) == 12
    assert v.conversion_rate_ratio == dict.fromkeys(range(22, 29), 1.0)


def test_s1() -> None:
    assert s1_passes(SHA256)
    assert not s1_passes("0" * 64)


@pytest.mark.parametrize(
    ("total", "passes"),
    [(16_449_999, False), (16_450_000, True), (16_549_999, True), (16_550_000, False)],
)
def test_s2_total_rows_boundaries(total: int, passes: bool) -> None:
    # 30 days; the remainder goes to day 29, which still counts toward the total.
    days = days_with(rows=total // 30, conversions=0)
    days[29]["rows"] += total - 30 * (total // 30)
    assert (s2_failures(days) == []) is passes


def test_s2_a_study_day_without_rows() -> None:
    # Day 29 keeps the total inside the range, so only the empty day fails.
    days = days_with(rows=550_000, conversions=0)
    days[5]["rows"] = 0
    days[29]["rows"] += 550_000
    assert s2_failures(days) == ["days without rows: 5"]
    without_28 = [d for d in days_with(rows=570_000, conversions=0) if d["day"] != 28]
    assert s2_failures(without_28) == ["days without rows: 28"]


def test_s2_checks_days_0_to_28_only() -> None:
    # Day 0 is a study day; day 29 is not, so an empty day 29 ends nothing.
    days = days_with(rows=550_000, conversions=0)
    days[0]["rows"] = 0
    days[1]["rows"] += 550_000
    assert s2_failures(days) == ["days without rows: 0"]

    days = days_with(rows=550_000, conversions=0)
    days[29]["rows"] = 0
    days[1]["rows"] += 550_000
    assert s2_failures(days) == []


def test_s3_boundary() -> None:
    assert not s3_triggered(S3_MDD)
    assert s3_triggered(math.nextafter(S3_MDD, 1.0))


@pytest.mark.parametrize(
    ("n_pos", "line"),
    [(266, "S3: design MDD 0.032506 above 0.0325"), (267, "S3: pass, design MDD 0.032445")],
)
def test_s3_uses_a_065_rho_08_and_0325(n_pos: int, line: str) -> None:
    # 3,850,000 negatives: at A = 0.65 and rho = 0.8 the MDD crosses 0.0325 between n_A = 266
    # and 267 (PREREGISTRATION 10); another A, rho or threshold moves the crossing.
    days = days_with(rows=550_000, conversions=1_000)
    for d in range(22, 29):
        days[d]["click_lc"] = 0
    days[22]["click_lc"] = n_pos
    days[28]["rows"] += n_pos
    lines, _ = report({"sha256": SHA256, "days": days})
    assert lines[-2].startswith(line)


def test_s4_flags_days_below_half_the_mean_rate() -> None:
    # Rates are powers of two, so the ratios below are exact: 1/64 over 1/32 is 0.5.
    days = days_with(rows=1_024, conversions=32)
    days[27]["conversion_rows"] = 16
    days[28]["conversion_rows"] = 15
    ratios = design(days).conversion_rate_ratio
    assert ratios[27] == 0.5
    assert s4_flagged(ratios) == [28]


def s4_days() -> list[dict[str, int]]:
    # Days 0 to 18 at 1/32 on 1,024 rows, days 19 to 21 at 1/64 on 2,048 rows: the unweighted
    # mean of the 22 rates is 41/1408; a mean over days 0 to 18 (1/32) or a rate pooled over
    # rows (704/25,600) would differ.
    days = days_with(rows=1_024, conversions=32)
    for d in range(19, 22):
        days[d]["rows"] = 2_048
    days[22]["conversion_rows"] = 15  # 15/1024 / (41/1408) = 0.50305
    days[23] |= {"rows": 2_048, "conversion_rows": 29}  # 29/2048 / (41/1408) = 0.48628
    return days


def test_s4_uses_the_unweighted_mean_of_days_0_to_21_and_half() -> None:
    ratios = design(s4_days()).conversion_rate_ratio
    assert ratios[22] == pytest.approx(15 * 1_408 / (1_024 * 41), rel=1e-12)
    assert ratios[23] == pytest.approx(29 * 1_408 / (2_048 * 41), rel=1e-12)
    assert s4_flagged(ratios) == [23]


def test_ratios_are_printed_with_their_flag() -> None:
    lines, _ = report({"sha256": SHA256, "days": s4_days()})
    assert "day 22: 0.503049" in lines[22]
    assert lines[22].endswith("0.503049")
    assert lines[23].endswith("day 23: 0.486280 (below 0.5)")
    assert lines[-1].startswith("S4: flagged test days 23;")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"day": 3, "rows": 0}, "days without rows: 3"),
        ({"day": 25, "rows": 0}, "days without rows: 25"),
        ({"conversions": 0}, "no conversion rows on days 0 to 21"),
    ],
)
def test_s4_without_a_value_stops(change: dict[str, int], reason: str) -> None:
    days = days_with(rows=550_000, conversions=change.get("conversions", 1_000))
    if "day" in change:
        days[change["day"]]["rows"] = change["rows"]
    lines, stop = report({"sha256": SHA256, "days": days})
    assert f"Conversion-row rate ratios: not computable, {reason}" in lines
    assert lines[-1] == f"S4: not computable, {reason}; stop"
    assert not any(line.startswith("S4: pass") for line in lines)
    assert stop


def test_report_order_and_outcomes() -> None:
    days = days_with(rows=550_000, conversions=1_000)
    lines, study_ends = report({"sha256": SHA256, "days": days})
    assert len(lines) == 6 + 4 + 12 + 7 + 4
    assert lines[0].startswith("Test rows, days 22 to 28: 3,850,000")
    assert lines[2].startswith("Rows with lc = 1 and click = 0, days 22 to 28")
    assert lines[6].startswith("SE(A = 0.65)")
    assert lines[10].startswith("Design MDD (A = 0.65, rho = 0.5)")
    assert lines[22].startswith("Conversion-row rate over the mean of days 0 to 21, day 22")
    assert [line[:3] for line in lines[-4:]] == ["S1:", "S2:", "S3:", "S4:"]
    assert lines[-4] == "S1: pass"
    assert lines[-3] == "S2: pass"
    assert lines[-2].startswith("S3: design MDD")  # n_A = 210 is below 267
    assert not study_ends

    lines, study_ends = report({"sha256": "0" * 64, "days": days})
    assert lines[-4].endswith("download once more, and if it still differs the study ends")
    assert study_ends


def test_commands_from_a_synthetic_file_to_the_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = tmp_path / "synthetic.tsv.gz"
    out = tmp_path / "records" / "counts.json"
    write_tsv_gz(archive, random_rows(2_000, n_days=30, seed=3))
    write_counts(archive, out, sha256=SHA256, versions={})
    assert main(["design", "--counts", str(out)]) == 1  # 2,000 rows fail S2
    printed = capsys.readouterr().out.splitlines()
    assert printed[-3].startswith("S2: total rows 2,000 outside")
