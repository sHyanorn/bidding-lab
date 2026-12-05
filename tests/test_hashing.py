from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import scipy.sparse as sp
from sklearn.feature_extraction import FeatureHasher
from sklearn.utils import murmurhash3_32

from bidding_lab.hashing import FIELDS, columns_and_signs, hash_fields, token

IntArray = npt.NDArray[np.int64]
INT32_MIN = -(2**31)


def synthetic_columns(n_rows: int, seed: int) -> dict[str, IntArray]:
    """Repeated small values, -1, 0 and values near the int64 limits in every field."""
    rng = np.random.default_rng(seed)
    special = np.array([-1, 0, 2**31, 2**40, 2**62, np.iinfo(np.int64).max, np.iinfo(np.int64).min])
    columns = {}
    for j, name in enumerate(FIELDS):
        values = rng.integers(-3, 40 * (j + 1), n_rows)
        pick = rng.random(n_rows) < 0.1
        values[pick] = rng.choice(special, int(pick.sum()))
        columns[name] = values
    return columns


def notebook_dicts(columns: dict[str, IntArray]) -> list[dict[str, int]]:
    """Cell 22's `to_dict_values` on `df[features].values`, transcribed."""
    features = list(FIELDS)
    values = np.column_stack([columns[f] for f in features])
    return [dict([(_[0] + str(_[1]), 1) for _ in zip(features, l, strict=True)]) for l in values]  # noqa: E741


def c_abs_mod(h: int, n: int) -> int:
    """`abs(h) % n` on a C int32 with cdivision, as 0.19.2's _hashing.pyx computes it."""
    a = h if h == INT32_MIN else abs(h)  # abs(INT_MIN) overflows to INT_MIN
    return a % n if a >= 0 else -((-a) % n)


def sklearn_0_19_2(dicts: list[dict[str, int]], n_features: int) -> sp.csr_matrix:
    """0.19.2's _hashing.transform and FeatureHasher.transform with non_negative=True."""
    indices: list[int] = []
    indptr = [0]
    values: list[float] = []
    for x in dicts:
        for f, v in x.items():
            value = float(v)
            h = murmurhash3_32(f.encode("utf-8"), seed=0)
            indices.append(c_abs_mod(h, n_features))
            value *= (h >= 0) * 2 - 1
            values.append(value)
        indptr.append(len(values))
    matrix = sp.csr_matrix(
        (np.array(values), np.array(indices, dtype=np.int32), np.array(indptr, dtype=np.int32)),
        shape=(len(dicts), n_features),
    )
    matrix.sum_duplicates()
    np.abs(matrix.data, matrix.data)
    return matrix


def assert_same_csr(actual: sp.csr_matrix, expected: Any) -> None:
    expected = sp.csr_matrix(expected)
    assert actual.shape == expected.shape
    assert actual.has_canonical_format and expected.has_canonical_format
    np.testing.assert_array_equal(actual.indptr, expected.indptr, strict=True)
    np.testing.assert_array_equal(actual.indices, expected.indices, strict=True)
    np.testing.assert_array_equal(actual.data, expected.data, strict=True)


@pytest.mark.parametrize("bits", [4, 18])
def test_equals_the_pinned_feature_hasher_in_absolute_value(bits: int) -> None:
    columns = synthetic_columns(3_000, seed=bits)
    actual = hash_fields(columns.__getitem__, 3_000, 2**bits)
    hasher = FeatureHasher(2**bits, input_type="dict", alternate_sign=True)
    assert_same_csr(actual, abs(hasher.transform(notebook_dicts(columns))))


@pytest.mark.parametrize("bits", [4, 18])
def test_equals_a_transcription_of_scikit_learn_0_19_2(bits: int) -> None:
    columns = synthetic_columns(3_000, seed=100 + bits)
    actual = hash_fields(columns.__getitem__, 3_000, 2**bits)
    assert_same_csr(actual, sklearn_0_19_2(notebook_dicts(columns), 2**bits))


def test_rows_at_16_columns_collide_and_cancel() -> None:
    # Without these cases the equality tests above would not check summing or the absolute value.
    columns = synthetic_columns(3_000, seed=4)
    matrix = hash_fields(columns.__getitem__, 3_000, 16)
    assert (matrix.data == 0).any()  # +1 and -1 in one column, kept as a stored 0
    assert (matrix.data >= 2).any()
    signed = FeatureHasher(16, input_type="dict", alternate_sign=True).transform(
        notebook_dicts(columns)
    )
    assert (signed.data < 0).any()


def test_token_text() -> None:
    assert token("campaign", 123) == "campaign123"
    assert token("cat1", -1) == "cat1-1"
    assert token("cat8", np.int64(2**62)) == "cat84611686018427387904"
    row = {
        name: np.array([v])
        for name, v in zip(FIELDS, [5, -1, 0, 7, 8, 9, 10, 11, 2**40], strict=True)
    }
    assert list(notebook_dicts(row)[0]) == [token(name, int(row[name][0])) for name in FIELDS]


def test_murmurhash3_known_values() -> None:
    # Values from scikit-learn's own murmurhash tests (seed 0).
    assert murmurhash3_32("foo", seed=0) == -156908512
    assert murmurhash3_32(b"foo", seed=0) == -156908512
    assert murmurhash3_32("foo", seed=0, positive=True) == 4138058784
    assert murmurhash3_32(3, seed=0) == 847579505
    columns, signs = columns_and_signs(np.array([-156908512], dtype=np.int32), 2**18)
    assert columns.tolist() == [156908512 % 2**18]
    assert signs.tolist() == [-1.0]


@pytest.mark.parametrize("n_features", [16, 2**18, 2**24, 10])
def test_the_minimum_hash_maps_as_later_releases_do(n_features: int) -> None:
    hashes = np.array([INT32_MIN, 2**31 - 1, -1, 0], dtype=np.int32)
    columns, signs = columns_and_signs(hashes, n_features)
    # scikit-learn 1.9.1's special case for h = -2**31
    assert columns[0] == (2147483647 - (n_features - 1)) % n_features
    assert columns[1:].tolist() == [(2**31 - 1) % n_features, 1, 0]
    assert signs.tolist() == [-1.0, 1.0, -1.0, 1.0]
    if n_features & (n_features - 1) == 0:
        assert columns[0] == c_abs_mod(INT32_MIN, n_features)


def test_array_types_and_shape() -> None:
    columns = synthetic_columns(50, seed=1)
    matrix = hash_fields(columns.__getitem__, 50, 2**18)
    assert matrix.shape == (50, 2**18)
    assert matrix.indices.dtype == np.int32 and matrix.indptr.dtype == np.int32
    assert matrix.data.dtype == np.float64
    assert matrix.has_canonical_format


def test_each_field_is_read_once_in_order() -> None:
    columns = synthetic_columns(20, seed=2)
    calls: list[str] = []

    def read(name: str) -> IntArray:
        calls.append(name)
        return columns[name]

    hash_fields(read, 20, 2**18)
    assert calls == list(FIELDS)


def test_float_or_short_columns_are_refused() -> None:
    # A float column would give tokens such as "cat11.0", not the notebook's "cat11".
    columns: dict[str, Any] = synthetic_columns(20, seed=3)
    columns["cat1"] = columns["cat1"].astype(np.float64)
    with pytest.raises(ValueError, match="cat1: expected 20 integers"):
        hash_fields(columns.__getitem__, 20, 2**18)
    columns["cat1"] = np.zeros(19, dtype=np.int64)
    with pytest.raises(ValueError, match=r"got shape \(19,\)"):
        hash_fields(columns.__getitem__, 20, 2**18)


def test_fields_are_the_notebooks_features() -> None:
    # cell 8: FEATURES = ['campaign', 'cat1', ..., 'cat8']
    features = ("campaign", *(f"cat{i}" for i in range(1, 9)))
    assert features == FIELDS
