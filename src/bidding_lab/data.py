"""The data file of PREREGISTRATION 2 and its download (step R0, stop condition S1)."""

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO
from urllib.request import urlopen

FILE_NAME = "criteo_attribution_dataset.tsv.gz"
REVISION = "904188a63cbad78bee43cd26ff5ee4ac77903986"
URL = (
    "https://huggingface.co/datasets/criteo/criteo-attribution-dataset/resolve/"
    f"{REVISION}/{FILE_NAME}"
)
BYTES = 653_015_824
SHA256 = "94ac7a465564349bc7ba008602211d5990a3c53cc133abc0aadef61ea2391a98"
DEFAULT_DATA_DIR = Path.home() / "data" / "criteo-attribution"

# Column order of the released file (dataset README).
COLUMNS = (
    "timestamp",
    "uid",
    "campaign",
    "conversion",
    "conversion_timestamp",
    "conversion_id",
    "attribution",
    "click",
    "click_pos",
    "click_nb",
    "cost",
    "cpo",
    "time_since_last_click",
    *(f"cat{i}" for i in range(1, 10)),
)

CHUNK = 1 << 20

Opener = Callable[[str], BinaryIO]


class ChecksumMismatch(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _open_url(url: str) -> BinaryIO:
    response: BinaryIO = urlopen(url, timeout=60)
    return response


def _fetch(url: str, part: Path, opener: Opener) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    try:
        with opener(url) as source, part.open("wb") as sink:
            while chunk := source.read(CHUNK):
                digest.update(chunk)
                sink.write(chunk)
                size += len(chunk)
    except BaseException:
        # A network error or an interrupt leaves no partial file behind.
        part.unlink(missing_ok=True)
        raise
    return size, digest.hexdigest()


def download(
    dest: Path,
    url: str = URL,
    size: int = BYTES,
    sha256: str = SHA256,
    opener: Opener = _open_url,
) -> None:
    """Download `url` to `dest` and check its size and SHA-256.

    S1: on a difference the file is downloaded once more; a second difference ends the study.
    A file already at `dest` is checked, never replaced.
    """
    if dest.exists():
        found_size, found_sha = dest.stat().st_size, sha256_file(dest)
        if (found_size, found_sha) != (size, sha256):
            raise ChecksumMismatch(
                f"{dest} exists with {found_size} bytes and SHA-256 {found_sha}; "
                f"expected {size} bytes and {sha256}. Remove it to download again."
            )
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    found: list[str] = []
    for _ in range(2):
        found_size, found_sha = _fetch(url, part, opener)
        if (found_size, found_sha) == (size, sha256):
            part.replace(dest)
            return
        part.unlink()
        found.append(f"{found_size} bytes, SHA-256 {found_sha}")
    attempts = " and then ".join(found)
    raise ChecksumMismatch(
        f"S1: {url} gave {attempts}; expected {size} bytes, SHA-256 {sha256}. "
        "Two downloads differ from PREREGISTRATION 2: the study ends."
    )
