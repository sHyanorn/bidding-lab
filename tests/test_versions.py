import pytest

from bidding_lab import versions


def test_the_locked_environment_has_the_registered_versions() -> None:
    assert versions.check_versions()["pyarrow"] == "26.0.1"


def test_another_version_stops_the_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(versions, "PACKAGES", {**versions.PACKAGES, "numpy": "0.0.1"})
    with pytest.raises(versions.VersionMismatch, match="numpy: expected 0.0.1"):
        versions.check_versions()


def test_another_python_stops_the_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(versions, "PYTHON", "3.0.0")
    with pytest.raises(versions.VersionMismatch, match="python: expected 3.0.0"):
        versions.check_versions()
