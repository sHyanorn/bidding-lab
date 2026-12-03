import hashlib
import io
from pathlib import Path
from typing import BinaryIO

import pytest

from bidding_lab.data import (
    BYTES,
    FILE_NAME,
    REVISION,
    SHA256,
    URL,
    ChecksumMismatch,
    Opener,
    download,
)

GOOD = b"synthetic archive"
BAD = b"synthetic archive, altered"
GOOD_SHA = hashlib.sha256(GOOD).hexdigest()
ROOT = Path(__file__).resolve().parents[1]


class Server:
    """Serves the given payloads in order and counts the requests."""

    def __init__(self, *payloads: bytes) -> None:
        self.payloads = list(payloads)
        self.requests = 0

    def __call__(self, url: str) -> BinaryIO:
        self.requests += 1
        return io.BytesIO(self.payloads.pop(0))


def fetch(dest: Path, opener: Opener) -> None:
    download(dest, url="test://archive", size=len(GOOD), sha256=GOOD_SHA, opener=opener)


def test_a_matching_download_is_kept(tmp_path: Path) -> None:
    dest = tmp_path / "data" / FILE_NAME
    fetch(dest, Server(GOOD))
    assert dest.read_bytes() == GOOD
    assert list(dest.parent.iterdir()) == [dest]


def test_one_retry_after_a_mismatch(tmp_path: Path) -> None:
    dest = tmp_path / FILE_NAME
    server = Server(BAD, GOOD)
    fetch(dest, server)
    assert server.requests == 2
    assert dest.read_bytes() == GOOD


def test_two_mismatches_end_the_study(tmp_path: Path) -> None:
    dest = tmp_path / FILE_NAME
    server = Server(BAD, BAD, GOOD)
    with pytest.raises(ChecksumMismatch, match="S1: .*the study ends"):
        fetch(dest, server)
    assert server.requests == 2
    assert list(tmp_path.iterdir()) == []


class Broken(io.BytesIO):
    """Delivers one chunk, then fails as a dropped connection or an interrupt would."""

    def __init__(self, error: BaseException) -> None:
        super().__init__(GOOD)
        self.error = error
        self.reads = 0

    def read(self, size: int | None = -1, /) -> bytes:
        self.reads += 1
        if self.reads > 1:
            raise self.error
        return super().read(size)


@pytest.mark.parametrize("error", [ConnectionResetError("reset"), KeyboardInterrupt()])
def test_a_failed_download_leaves_no_partial_file(tmp_path: Path, error: BaseException) -> None:
    dest = tmp_path / FILE_NAME
    with pytest.raises(type(error)):
        fetch(dest, lambda url: Broken(error))
    assert list(tmp_path.iterdir()) == []


def test_a_same_size_file_with_another_hash_is_rejected(tmp_path: Path) -> None:
    dest = tmp_path / FILE_NAME
    same_size = bytes(len(GOOD))
    with pytest.raises(ChecksumMismatch):
        fetch(dest, Server(same_size, same_size))


def test_an_existing_file_is_checked_not_replaced(tmp_path: Path) -> None:
    dest = tmp_path / FILE_NAME
    dest.write_bytes(GOOD)
    server = Server()
    fetch(dest, server)
    assert server.requests == 0

    dest.write_bytes(BAD)
    with pytest.raises(ChecksumMismatch, match="Remove it"):
        fetch(dest, server)
    assert dest.read_bytes() == BAD


def test_pinned_values_match_the_registration() -> None:
    assert REVISION == "904188a63cbad78bee43cd26ff5ee4ac77903986"
    assert BYTES == 653_015_824
    assert SHA256 == "94ac7a465564349bc7ba008602211d5990a3c53cc133abc0aadef61ea2391a98"
    assert URL.endswith(f"/resolve/{REVISION}/{FILE_NAME}")
    line = (ROOT / "scripts" / "data.sha256").read_text(encoding="utf-8")
    assert line == f"{SHA256}  {FILE_NAME}\n"
