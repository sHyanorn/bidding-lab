"""How lc rows map to conversion ids: a count made before the registration.

The README states about 45K conversions; these counts show how many conversion ids the lc
rows belong to and how often several lc rows share one.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np

from bidding_lab.counts import SECONDS_PER_DAY, IntArray, last_click, read_columns

CONVERSION_COLUMNS = (
    "timestamp",
    "click",
    "conversion",
    "attribution",
    "click_pos",
    "click_nb",
    "conversion_id",
)
NO_CONVERSION_ID = -1
TEST_DAYS = range(22, 29)
PER_ID_BINS = 10  # 1 to 9 lc rows, then 10 or more


def _join(parts: list[IntArray]) -> IntArray:
    joined: IntArray = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
    return joined


def summarise(conversion_ids: IntArray, lc_ids: IntArray, lc_times: IntArray) -> dict[str, Any]:
    """Counts over conversion rows' ids and lc rows' ids and timestamps of one set of days.

    Rows with conversion id -1 are counted apart and left out of every other count.
    """
    with_id = lc_ids != NO_CONVERSION_ID
    ids, per_id = np.unique(lc_ids[with_id], return_counts=True)
    histogram = {str(k): int((per_id == k).sum()) for k in range(1, PER_ID_BINS)}
    histogram[f"{PER_ID_BINS} or more"] = int((per_id >= PER_ID_BINS).sum())
    pairs = np.stack([lc_ids[with_id], lc_times[with_id]], axis=1)
    _, inverse, group_size = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
    shared = int((group_size[inverse.reshape(-1)] >= 2).sum())
    distinct = np.unique(conversion_ids[conversion_ids != NO_CONVERSION_ID])
    return {
        "conversion_rows": int(conversion_ids.size),
        "distinct_conversion_ids_on_conversion_rows": int(distinct.size),
        "lc_rows": int(lc_ids.size),
        "conversion_ids_with_an_lc_row": int(ids.size),
        "lc_rows_per_conversion_id": histogram,
        "lc_rows_sharing_conversion_id_and_timestamp": shared,
        "conversion_id_minus_1": {
            "conversion_rows": int((conversion_ids == NO_CONVERSION_ID).sum()),
            "lc_rows": int((~with_id).sum()),
        },
    }


def conversion_counts(path: Path, block_size: int = 1 << 24) -> dict[str, dict[str, Any]]:
    """Stream the seven columns and summarise all rows and the rows of test days 22 to 28."""
    conv_ids: list[IntArray] = []
    conv_days: list[IntArray] = []
    lc_ids: list[IntArray] = []
    lc_times: list[IntArray] = []
    rows_without_id = {"all": 0, "test": 0}
    for c in read_columns(path, CONVERSION_COLUMNS, block_size):
        day = c["timestamp"] // SECONDS_PER_DAY
        is_conversion = c["conversion"] == 1
        is_lc = last_click(c["attribution"], c["click_pos"], c["click_nb"]) == 1
        no_id = c["conversion_id"] == NO_CONVERSION_ID
        rows_without_id["all"] += int(no_id.sum())
        rows_without_id["test"] += int((no_id & np.isin(day, TEST_DAYS)).sum())
        conv_ids.append(c["conversion_id"][is_conversion])
        conv_days.append(day[is_conversion])
        lc_ids.append(c["conversion_id"][is_lc])
        lc_times.append(c["timestamp"][is_lc])

    ids, days, lc_id, lc_time = _join(conv_ids), _join(conv_days), _join(lc_ids), _join(lc_times)
    conv_test = np.isin(days, TEST_DAYS)
    lc_test = np.isin(lc_time // SECONDS_PER_DAY, TEST_DAYS)
    all_rows = summarise(ids, lc_id, lc_time)
    test_rows = summarise(ids[conv_test], lc_id[lc_test], lc_time[lc_test])
    all_rows["conversion_id_minus_1"]["rows"] = rows_without_id["all"]
    test_rows["conversion_id_minus_1"]["rows"] = rows_without_id["test"]
    return {"all_rows": all_rows, "test_days_22_to_28": test_rows}


def write_conversion_counts(
    path: Path, out: Path, sha256: str, versions: dict[str, str], block_size: int = 1 << 24
) -> dict[str, Any]:
    record = {
        "file": path.name,
        "sha256": sha256,
        "columns_read": list(CONVERSION_COLUMNS),
        "versions": versions,
        **conversion_counts(path, block_size),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record
