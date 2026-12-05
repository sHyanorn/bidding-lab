"""Tables passed between Python and Go (D057).

A table is a directory holding `header.json` and one raw file per column, little-endian and
row-major. The reader checks the header against the schema its caller expects (kind, names, their
order, dtypes and shapes) and every column file against its bytes and SHA-256 before any value is
used. Records name a table by the SHA-256 of its `header.json`, so the writer gives the same bytes
for the same columns and meta.
"""

import hashlib
import json
import math
import shutil
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from bidding_lab.features import FIELDS

FORMAT = "bidding-lab table 1"
HEADER = "header.json"
DTYPES = ("int8", "uint8", "int64", "float32", "float64")

# A dimension is a number, or a name that must have one value across the table's columns.
Dim = int | str
Schema = Sequence[tuple[str, str, tuple[Dim, ...]]]

ROWS: Schema = (
    ("x", "int64", ("n", len(FIELDS))),
    ("timestamp", "int64", ("n",)),
    ("campaign", "int64", ("n",)),
    ("cost", "float64", ("n",)),
    ("cpo", "float64", ("n",)),
    ("y", "int8", ("n",)),
)


class TableRefused(ValueError):
    """The table does not match its header, or its header does not match the expected schema."""


@dataclass(frozen=True)
class Table:
    columns: dict[str, npt.NDArray[Any]]
    meta: dict[str, Any]
    sha256: str


def header_text(header: dict[str, Any]) -> bytes:
    return (json.dumps(header, indent=2) + "\n").encode("utf-8")


def write_table(
    directory: Path,
    kind: str,
    columns: Sequence[tuple[str, npt.NDArray[Any]]],
    meta: dict[str, Any],
) -> str:
    """Write the columns in the given order and return the SHA-256 of `header.json`.

    The files go to `<directory>.part`, renamed to `directory` once the header is written, so a
    table that exists is complete; an existing `directory` is refused.
    """
    if directory.exists():
        raise FileExistsError(f"{directory} exists; a table is written once")
    partial = directory.with_name(directory.name + ".part")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    entries = []
    for name, array in columns:
        if array.dtype.name not in DTYPES:
            raise TypeError(f"column {name}: dtype {array.dtype}; expected one of {DTYPES}")
        data = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<")).tobytes()
        file = f"{name}.bin"
        (partial / file).write_bytes(data)
        entries.append(
            {
                "name": name,
                "dtype": array.dtype.name,
                "shape": list(array.shape),
                "file": file,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    text = header_text({"format": FORMAT, "kind": kind, "columns": entries, "meta": meta})
    (partial / HEADER).write_bytes(text)
    partial.rename(directory)
    return hashlib.sha256(text).hexdigest()


def read_header(directory: Path) -> tuple[dict[str, Any], str]:
    """The parsed `header.json` and its SHA-256."""
    data = (directory / HEADER).read_bytes()
    header: dict[str, Any] = json.loads(data)
    return header, hashlib.sha256(data).hexdigest()


def checked_shape(
    name: str, shape: list[int], dims: tuple[Dim, ...], bound: dict[str, int]
) -> None:
    if len(shape) != len(dims):
        raise TableRefused(f"column {name}: shape {shape}; expected {list(dims)}")
    for size, dim in zip(shape, dims, strict=True):
        if isinstance(dim, str):
            dim = bound.setdefault(dim, size)
        if size != dim:
            raise TableRefused(f"column {name}: shape {shape}; expected {list(dims)} with {bound}")


def file_sha256(path: Path) -> tuple[int, str]:
    """Bytes and SHA-256 of a file read in chunks, none of it kept."""
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def read_table(
    directory: Path, kind: str, schema: Schema, only: Collection[str] | None = None
) -> Table:
    """The columns of the table at `directory`, after its header matches `kind` and `schema` and
    every column file matches its header's bytes and SHA-256. With `only`, every column is
    checked and only those named are returned; the others are hashed without being kept."""
    header, sha256 = read_header(directory)
    if (header.get("format"), header.get("kind")) != (FORMAT, kind):
        raise TableRefused(
            f"{directory}: format {header.get('format')!r}, kind {header.get('kind')!r}; "
            f"expected {FORMAT!r}, {kind!r}"
        )
    names = [(c["name"], c["dtype"]) for c in header["columns"]]
    expected = [(name, dtype) for name, dtype, _ in schema]
    if names != expected:
        raise TableRefused(f"{directory}: columns {names}; expected {expected}")
    unknown = set(only or ()) - {name for name, _, _ in schema}
    if unknown:
        raise ValueError(f"{sorted(unknown)}: not columns of {kind} tables")
    bound: dict[str, int] = {}
    columns: dict[str, npt.NDArray[Any]] = {}
    for column, (name, dtype, dims) in zip(header["columns"], schema, strict=True):
        shape = [int(s) for s in column["shape"]]
        checked_shape(name, shape, dims, bound)
        size = math.prod(shape) * np.dtype(dtype).itemsize
        if column["bytes"] != size:
            raise TableRefused(
                f"column {name}: {column['bytes']} bytes; shape {shape} needs {size}"
            )
        file = column["file"]
        if Path(file).name != file:
            raise TableRefused(f"column {name}: file {file!r} is not a name inside {directory}")
        kept = only is None or name in only
        data = (directory / file).read_bytes() if kept else None
        found = (
            file_sha256(directory / file)
            if data is None
            else (len(data), hashlib.sha256(data).hexdigest())
        )
        if found != (size, column["sha256"]):
            raise TableRefused(
                f"{directory / file}: {found[0]} bytes, SHA-256 {found[1]}; the header has "
                f"{size} and {column['sha256']}"
            )
        if data is not None:
            dtype_le = np.dtype(dtype).newbyteorder("<")
            columns[name] = np.frombuffer(data, dtype=dtype_le).reshape(shape)
    return Table(columns, header["meta"], sha256)
