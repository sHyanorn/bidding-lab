"""Software versions of PREREGISTRATION 13, checked before any stage reads data."""

import platform
from importlib.metadata import PackageNotFoundError, version

PYTHON = "3.14.10"
PACKAGES = {
    "numpy": "2.5.5",
    "scipy": "1.18.1",
    "scikit-learn": "1.9.1",
    "pyarrow": "26.0.1",
    "torch": "2.15.0",
    "onnx": "1.23.2",
    "onnxscript": "0.7.2",
    "onnxruntime": "1.31.1",
}


class VersionMismatch(RuntimeError):
    pass


def installed_versions() -> dict[str, str]:
    found = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            # The CPU build of torch reports "2.15.0+cpu"; the local label is not the version.
            found[name] = version(name).split("+")[0]
        except PackageNotFoundError:
            found[name] = "not installed"
    return found


def check_versions() -> dict[str, str]:
    """Return the installed versions, or raise if any differs from the registration."""
    found = installed_versions()
    expected = {"python": PYTHON, **PACKAGES}
    wrong = [f"{k}: expected {v}, found {found[k]}" for k, v in expected.items() if found[k] != v]
    if wrong:
        raise VersionMismatch("; ".join(wrong))
    return found
