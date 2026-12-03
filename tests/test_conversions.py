import gzip
from pathlib import Path

import pytest

from bidding_lab.conversions import CONVERSION_COLUMNS, conversion_counts
from bidding_lab.counts import MalformedFile, open_reader
from bidding_lab.data import COLUMNS
from bidding_lab.synthetic import write_tsv_gz

DAY = 86_400
KEYS = ("conversion_id", "timestamp", "conversion", "attribution", "click", "click_pos", "click_nb")


def row(*values: int) -> dict[str, int]:
    return dict(zip(KEYS, values, strict=True))


# conversion_id, timestamp, conversion, attribution, click, click_pos, click_nb
ROWS = [
    row(7, 100, 1, 1, 1, 1, 2),  # lc, shares id and timestamp with the next row
    row(7, 100, 1, 1, 1, 1, 2),  # lc
    row(7, 200, 1, 1, 1, 1, 2),  # lc
    row(7, 50, 1, 1, 1, 0, 2),  # earlier click: not lc
    row(8, 22 * DAY + 5, 1, 1, 1, 0, 1),  # lc on a test day
    row(8, 22 * DAY + 1, 1, 1, 1, 1, 3),  # test day, not lc
    row(9, 300, 1, 0, 1, 0, 1),  # not attributed: not lc
    row(-1, 400, 0, 0, 0, -1, -1),  # no conversion
    row(-1, 23 * DAY, 0, 0, 0, -1, -1),  # no conversion, test day
    row(-1, 500, 1, 1, 1, 0, 1),  # lc without a conversion id: counted apart
    *(row(10, 1_000 + i, 1, 1, 1, 0, 1) for i in range(12)),  # 12 lc rows of one id
    row(11, 29 * DAY, 1, 1, 1, 0, 1),  # lc on day 29: all rows only
]


def no_bins(**counts: int) -> dict[str, int]:
    return {**{str(k): 0 for k in range(1, 10)}, "10 or more": 0, **counts}


def test_conversion_counts_on_hand_worked_rows(tmp_path: Path) -> None:
    path = tmp_path / "hand.tsv.gz"
    write_tsv_gz(path, ROWS)
    assert conversion_counts(path, block_size=1 << 10) == {
        "all_rows": {
            "conversion_rows": 21,
            "distinct_conversion_ids_on_conversion_rows": 5,  # 7, 8, 9, 10, 11
            "lc_rows": 18,
            "conversion_ids_with_an_lc_row": 4,  # 7, 8, 10, 11
            "lc_rows_per_conversion_id": no_bins(**{"1": 2, "3": 1, "10 or more": 1}),
            "lc_rows_sharing_conversion_id_and_timestamp": 2,
            "conversion_id_minus_1": {"conversion_rows": 1, "lc_rows": 1, "rows": 3},
        },
        "test_days_22_to_28": {
            "conversion_rows": 2,
            "distinct_conversion_ids_on_conversion_rows": 1,
            "lc_rows": 1,
            "conversion_ids_with_an_lc_row": 1,
            "lc_rows_per_conversion_id": no_bins(**{"1": 1}),
            "lc_rows_sharing_conversion_id_and_timestamp": 0,
            "conversion_id_minus_1": {"conversion_rows": 0, "lc_rows": 0, "rows": 1},
        },
    }


def test_only_the_seven_columns_are_parsed(tmp_path: Path) -> None:
    path = tmp_path / "hand.tsv.gz"
    write_tsv_gz(path, ROWS)
    names = open_reader(path, 1 << 12, [], CONVERSION_COLUMNS).schema.names
    assert names == list(CONVERSION_COLUMNS)


def test_a_malformed_row_stops_without_showing_its_content(tmp_path: Path) -> None:
    marker = "ROWCONTENTMARKER"
    path = tmp_path / "short.tsv.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        f.write("\t".join(COLUMNS) + "\n")
        f.write("\t".join(["0"] * len(COLUMNS)) + "\n")
        f.write("\t".join([marker] * (len(COLUMNS) - 1)) + "\n")
    with pytest.raises(MalformedFile, match=r"row 3 \(header is row 1\)") as error:
        conversion_counts(path)
    assert marker not in str(error.value)
