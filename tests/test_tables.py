import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from bidding_lab.tables import (
    FORMAT,
    HEADER,
    ROWS,
    Schema,
    TableRefused,
    read_header,
    read_table,
    write_table,
)

SCHEMA: Schema = (
    ("x", "int64", ("n", 3)),
    ("cost", "float64", ("n",)),
    ("y", "int8", ("n",)),
    ("seen", "uint8", ("m", 32)),
)


def columns() -> list[tuple[str, npt.NDArray[Any]]]:
    return [
        ("x", np.arange(12, dtype=np.int64).reshape(4, 3) - 5),
        ("cost", np.array([0.0, -1.5, 1e-300, np.nextafter(1.0, 2.0)])),
        ("y", np.array([0, 1, 1, 0], dtype=np.int8)),
        ("seen", np.arange(64, dtype=np.uint8).reshape(2, 32)),
    ]


def header(directory: Path) -> dict[str, Any]:
    found: dict[str, Any] = json.loads((directory / HEADER).read_text(encoding="utf-8"))
    return found


def rewrite(directory: Path, edit: dict[str, Any]) -> None:
    (directory / HEADER).write_text(json.dumps(edit, indent=2) + "\n", encoding="utf-8")


def test_a_table_reads_back_bit_for_bit_and_is_named_by_its_header(tmp_path: Path) -> None:
    sha256 = write_table(tmp_path / "t", "test", columns(), {"days": [19, 20]})
    table = read_table(tmp_path / "t", "test", SCHEMA)
    digest = hashlib.sha256((tmp_path / "t" / HEADER).read_bytes()).hexdigest()
    assert table.sha256 == sha256 == digest
    assert table.meta == {"days": [19, 20]}
    for name, array in columns():
        assert table.columns[name].dtype == array.dtype
        assert table.columns[name].tobytes() == array.tobytes()
    found = header(tmp_path / "t")
    assert found["format"] == FORMAT and found["kind"] == "test"
    assert [c["name"] for c in found["columns"]] == ["x", "cost", "y", "seen"]
    assert found["columns"][0] | {"sha256": ""} == {
        "name": "x",
        "dtype": "int64",
        "shape": [4, 3],
        "file": "x.bin",
        "bytes": 96,
        "sha256": "",
    }
    assert sorted(p.name for p in (tmp_path / "t").iterdir()) == sorted(
        [HEADER, "x.bin", "cost.bin", "y.bin", "seen.bin"]
    )


def test_files_are_little_endian_row_major(tmp_path: Path) -> None:
    write_table(tmp_path / "t", "test", columns(), {})
    data = (tmp_path / "t" / "x.bin").read_bytes()
    assert data[:8] == (-5).to_bytes(8, "little", signed=True)
    assert data[8:16] == (-4).to_bytes(8, "little", signed=True)  # row 0, column 1
    big = [(n, a.astype(a.dtype.newbyteorder(">"))) for n, a in columns()]
    write_table(tmp_path / "b", "test", big, {})
    assert (tmp_path / "b" / "x.bin").read_bytes() == data


def test_the_same_columns_and_meta_give_the_same_header(tmp_path: Path) -> None:
    first = write_table(tmp_path / "a", "test", columns(), {"k": 1.5})
    assert write_table(tmp_path / "b" / "c", "test", columns(), {"k": 1.5}) == first
    assert write_table(tmp_path / "d", "test", columns(), {"k": 2.5}) != first


def test_an_existing_table_is_not_overwritten_and_a_partial_one_is_replaced(tmp_path: Path) -> None:
    write_table(tmp_path / "t", "test", columns(), {})
    with pytest.raises(FileExistsError):
        write_table(tmp_path / "t", "test", columns(), {})
    (tmp_path / "u.part").mkdir()
    (tmp_path / "u.part" / "x.bin").write_bytes(b"left over")
    write_table(tmp_path / "u", "test", columns(), {})
    assert not (tmp_path / "u.part").exists()
    read_table(tmp_path / "u", "test", SCHEMA)


def test_a_dtype_outside_the_format_is_refused(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="int32"):
        write_table(tmp_path / "t", "test", [("x", np.zeros(3, dtype=np.int32))], {})


def changed_kind(h: dict[str, Any]) -> None:
    h["kind"] = "plan"


def changed_format(h: dict[str, Any]) -> None:
    h["format"] = "bidding-lab table 2"


def swapped_columns(h: dict[str, Any]) -> None:
    h["columns"][1], h["columns"][2] = h["columns"][2], h["columns"][1]


def changed_dtype(h: dict[str, Any]) -> None:
    h["columns"][1]["dtype"] = "float32"


def changed_shape(h: dict[str, Any]) -> None:
    h["columns"][0]["shape"] = [6, 2]


def changed_bytes(h: dict[str, Any]) -> None:
    h["columns"][2]["bytes"] = 5


def escaping_file(h: dict[str, Any]) -> None:
    h["columns"][2]["file"] = "../y.bin"


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (changed_kind, "kind 'plan'"),
        (changed_format, "format"),
        (swapped_columns, "columns"),
        (changed_dtype, "columns"),
        (changed_shape, "column x: shape"),
        (changed_bytes, "column y: 5 bytes"),
        (escaping_file, "not a name"),
    ],
)
def test_a_header_that_differs_from_the_schema_is_refused(
    tmp_path: Path, edit: Any, message: str
) -> None:
    write_table(tmp_path / "t", "test", columns(), {})
    h = header(tmp_path / "t")
    edit(h)
    rewrite(tmp_path / "t", h)
    with pytest.raises(TableRefused, match=message):
        read_table(tmp_path / "t", "test", SCHEMA)


def test_columns_must_share_their_named_dimensions(tmp_path: Path) -> None:
    short = [(n, a[:3] if n == "y" else a) for n, a in columns()]
    write_table(tmp_path / "t", "test", short, {})
    with pytest.raises(TableRefused, match="column y: shape"):
        read_table(tmp_path / "t", "test", SCHEMA)


@pytest.mark.parametrize("change", ["byte", "truncate"])
def test_a_column_file_that_differs_from_its_header_is_refused(tmp_path: Path, change: str) -> None:
    write_table(tmp_path / "t", "test", columns(), {})
    path = tmp_path / "t" / "cost.bin"
    data = bytearray(path.read_bytes())
    if change == "byte":
        data[3] ^= 1
    else:
        del data[-1]
    path.write_bytes(bytes(data))
    with pytest.raises(TableRefused, match="cost.bin"):
        read_table(tmp_path / "t", "test", SCHEMA)


def test_read_header_names_the_table(tmp_path: Path) -> None:
    sha256 = write_table(tmp_path / "t", "test", columns(), {"a": 1})
    found, digest = read_header(tmp_path / "t")
    assert digest == sha256 and found["meta"] == {"a": 1}


def test_the_rows_schema_is_d057s() -> None:
    assert [(n, d, s) for n, d, s in ROWS] == [
        ("x", "int64", ("n", 11)),
        ("timestamp", "int64", ("n",)),
        ("campaign", "int64", ("n",)),
        ("cost", "float64", ("n",)),
        ("cpo", "float64", ("n",)),
        ("y", "int8", ("n",)),
    ]
