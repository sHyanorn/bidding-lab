import json
from pathlib import Path

import numpy as np
import pytest

from bidding_lab.counts import COUNT_COLUMNS, count_days, last_click, write_counts
from bidding_lab.synthetic import random_rows, write_tsv_gz


def test_last_click_is_attribution_on_the_last_click_only() -> None:
    attribution = np.array([1, 1, 1, 0, 1, 1])
    click_pos = np.array([0, 1, 2, 1, -1, 3])
    click_nb = np.array([1, 3, 3, 2, -1, 3])
    # Row 1 is an earlier click, row 3 is not attributed, row 4 has no conversion,
    # row 5 has click_pos = click_nb, which an off-by-one definition would count.
    assert last_click(attribution, click_pos, click_nb).tolist() == [1, 0, 1, 0, 0, 0]


def test_counts_on_hand_worked_rows(tmp_path: Path) -> None:
    def row(t: int, click: int, conv: int, attr: int, pos: int, nb: int) -> dict[str, int]:
        keys = ("timestamp", "click", "conversion", "attribution", "click_pos", "click_nb")
        return dict(zip(keys, (t, click, conv, attr, pos, nb), strict=True))

    rows = [
        row(0, 1, 0, 0, -1, -1),
        # Clicked last-click attributed conversion: lc and click x lc.
        row(86_399, 1, 1, 1, 1, 2),
        # lc = 1 without a click: counted in lc, not in click x lc.
        row(86_400, 0, 1, 1, 0, 1),
        # Conversion attributed to an earlier click: not lc.
        row(90_000, 1, 1, 1, 0, 2),
        # Conversion not attributed: a conversion row, not lc.
        row(3 * 86_400, 0, 1, 0, 0, 1),
    ]
    path = tmp_path / "hand.tsv.gz"
    write_tsv_gz(path, rows)

    def day(d: int, rows: int, clicks: int, conv: int, lc: int, click_lc: int) -> dict[str, int]:
        return {
            "day": d,
            "rows": rows,
            "clicks": clicks,
            "conversion_rows": conv,
            "lc": lc,
            "click_lc": click_lc,
        }

    assert count_days(path) == [
        day(0, 2, 2, 1, 1, 1),
        day(1, 2, 1, 2, 1, 0),
        day(2, 0, 0, 0, 0, 0),
        day(3, 1, 0, 1, 0, 0),
    ]


def expected_by_loop(rows: list[dict[str, int | float]]) -> list[dict[str, int]]:
    n_days = max(int(r["timestamp"]) // 86_400 for r in rows) + 1
    out = [
        {"day": d, "rows": 0, "clicks": 0, "conversion_rows": 0, "lc": 0, "click_lc": 0}
        for d in range(n_days)
    ]
    for r in rows:
        counts = out[int(r["timestamp"]) // 86_400]
        is_last = r.get("click_pos", -1) == r.get("click_nb", -1) - 1
        lc = int(r.get("attribution", 0) == 1 and is_last)
        counts["rows"] += 1
        counts["clicks"] += int(r["click"] == 1)
        counts["conversion_rows"] += int(r["conversion"] == 1)
        counts["lc"] += lc
        counts["click_lc"] += int(r["click"] == 1) * lc
    return out


@pytest.mark.parametrize("block_size", [1 << 12, 1 << 24])
def test_counts_match_a_row_by_row_count(tmp_path: Path, block_size: int) -> None:
    # 4 KiB blocks split the file into many batches; counts must not depend on the split.
    rows = random_rows(3_000, n_days=30, seed=1)
    path = tmp_path / "random.tsv.gz"
    write_tsv_gz(path, rows)
    counts = count_days(path, block_size=block_size)
    assert counts == expected_by_loop(rows)
    assert sum(d["click_lc"] for d in counts) > 0
    assert sum(d["lc"] for d in counts) > sum(d["click_lc"] for d in counts)


def test_only_the_six_columns_are_parsed(tmp_path: Path) -> None:
    path = tmp_path / "text.tsv.gz"
    write_tsv_gz(path, [{"timestamp": 5, "cost": "not a number", "cat1": "x"}])
    assert count_days(path)[0]["rows"] == 1

    bad = tmp_path / "bad.tsv.gz"
    write_tsv_gz(bad, [{"timestamp": 5, "click": "x"}])
    with pytest.raises(ValueError):
        count_days(bad)


def test_missing_and_non_binary_values_stop_the_count(tmp_path: Path) -> None:
    missing = tmp_path / "missing.tsv.gz"
    write_tsv_gz(missing, [{"timestamp": 5, "click": ""}])
    with pytest.raises(ValueError, match="missing values"):
        count_days(missing)

    two = tmp_path / "two.tsv.gz"
    write_tsv_gz(two, [{"timestamp": 5, "click": 2}])
    with pytest.raises(ValueError, match="other than 0 and 1"):
        count_days(two)


def test_counts_record(tmp_path: Path) -> None:
    path = tmp_path / "random.tsv.gz"
    write_tsv_gz(path, random_rows(100, n_days=3, seed=2))
    out = tmp_path / "records" / "counts.json"
    write_counts(path, out, sha256="ab" * 32, versions={"python": "3.14.10"})
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["sha256"] == "ab" * 32
    assert record["columns_read"] == list(COUNT_COLUMNS)
    assert record["days"] == count_days(path)
