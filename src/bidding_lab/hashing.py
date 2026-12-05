"""Hashed features of the anchor bidders, equal to the notebook's FeatureHasher (METHODS 4).

The notebook (cell 22) turns each row into `{name + str(value): 1}` over FIELDS and hashes the
list of dicts with scikit-learn 0.19's `FeatureHasher(n_features, non_negative=1)`: the token's
UTF-8 bytes go through signed 32-bit MurmurHash3 with seed 0, the column is `abs(h) % n_features`
and the value is 1 for `h >= 0`, -1 otherwise; entries sharing a column within a row are summed,
then every value is taken in absolute value. Here each distinct value of a field is hashed once
and the CSR arrays are filled one field at a time, about 108 bytes per row instead of a dict.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from sklearn.utils import murmurhash3_32

# The notebook's FEATURES (cell 8), in its order.
FIELDS = ("campaign", "cat1", "cat2", "cat3", "cat4", "cat5", "cat6", "cat7", "cat8")

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]


def token(name: str, value: int | np.integer[Any]) -> str:
    """The notebook's feature name: `name + str(value)` of an integer, so "cat1-1", never "1.0"."""
    return name + str(int(value))


def columns_and_signs(
    hashes: npt.NDArray[np.int32], n_features: int
) -> tuple[IntArray, FloatArray]:
    """Column and sign of each signed 32-bit hash.

    `abs(-2**31)` overflows in 0.19's C code and is special-cased in later releases; widening to
    int64 gives `2**31 % n_features`, the later releases' column, which is also 0.19's when
    n_features is a power of two (METHODS 4 uses 2^18 and 2^24).
    """
    wide = hashes.astype(np.int64)
    columns: IntArray = np.abs(wide) % n_features
    signs: FloatArray = np.where(wide >= 0, 1.0, -1.0)
    return columns, signs


def hash_fields(
    read: Callable[[str], npt.NDArray[np.integer[Any]]], n_rows: int, n_features: int
) -> sp.csr_matrix:
    """CSR of `n_rows` x `n_features`, read(name) called once per field so one column is held.

    Equal to `abs(FeatureHasher(n_features, input_type="dict", alternate_sign=True)
    .transform(dicts))` on the notebook's dicts, with int32 indices and float64 values.
    """
    width = len(FIELDS)
    if n_rows * width >= 2**31:
        raise ValueError(f"{n_rows} rows need int64 indices; expected under {2**31 // width}")
    indices = np.empty((n_rows, width), dtype=np.int32)
    data = np.empty((n_rows, width), dtype=np.float64)
    for j, name in enumerate(FIELDS):
        values = read(name)
        if values.shape != (n_rows,) or not np.issubdtype(values.dtype, np.integer):
            raise ValueError(
                f"{name}: expected {n_rows} integers, got shape {values.shape} of {values.dtype}"
            )
        distinct, inverse = np.unique(values, return_inverse=True)
        del values
        hashes = np.array(
            [murmurhash3_32(token(name, v), seed=0) for v in distinct.tolist()], dtype=np.int32
        )
        columns, signs = columns_and_signs(hashes, n_features)
        indices[:, j] = columns.astype(np.int32)[inverse]
        data[:, j] = signs[inverse]
        del distinct, inverse
    indptr = np.arange(0, n_rows * width + 1, width, dtype=np.int32)
    matrix = sp.csr_matrix((data.ravel(), indices.ravel(), indptr), shape=(n_rows, n_features))
    matrix.sum_duplicates()
    np.abs(matrix.data, out=matrix.data)
    return matrix
