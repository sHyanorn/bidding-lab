import json
from pathlib import Path

import pytest

from bidding_lab import cli, versions
from bidding_lab.data import FILE_NAME, ChecksumMismatch, sha256_file
from bidding_lab.synthetic import random_rows, write_tsv_gz


@pytest.fixture
def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A synthetic archive whose size and SHA-256 stand in for the registered ones."""
    path = tmp_path / "data" / FILE_NAME
    path.parent.mkdir()
    write_tsv_gz(path, random_rows(200, n_days=3, seed=5))
    monkeypatch.setattr(cli, "BYTES", path.stat().st_size)
    monkeypatch.setattr(cli, "SHA256", sha256_file(path))
    return path


def run_counts(archive: Path, out: Path) -> int:
    return cli.main(["counts", "--data", str(archive.parent), "--out", str(out)])


def test_counts_command_writes_the_record(archive: Path, tmp_path: Path) -> None:
    out = tmp_path / "records" / "counts.json"
    assert run_counts(archive, out) == 0
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["sha256"] == sha256_file(archive)
    assert record["versions"] == versions.installed_versions()
    assert sum(d["rows"] for d in record["days"]) == 200


@pytest.mark.parametrize(("name", "value"), [("BYTES", 1), ("SHA256", "0" * 64)])
def test_counts_command_refuses_another_file(
    archive: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, value: object
) -> None:
    monkeypatch.setattr(cli, name, value)
    out = tmp_path / "records" / "counts.json"
    with pytest.raises(ChecksumMismatch, match="S1"):
        run_counts(archive, out)
    assert not out.exists()


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("PYTHON", "3.0.0", "python: expected 3.0.0"),
        ("PACKAGES", {**versions.PACKAGES, "pyarrow": "0.0.1"}, "pyarrow: expected 0.0.1"),
    ],
)
def test_counts_command_checks_versions_before_reading(
    archive: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    value: object,
    message: str,
) -> None:
    monkeypatch.setattr(versions, name, value)
    out = tmp_path / "records" / "counts.json"
    with pytest.raises(versions.VersionMismatch, match=message):
        run_counts(archive, out)
    assert not out.exists()
