"""Commands before the registration: download, counts, PREREGISTRATION 10 values."""

import argparse
import json
import sys
from pathlib import Path

from bidding_lab.conversions import write_conversion_counts
from bidding_lab.counts import read_counts, write_counts
from bidding_lab.data import (
    BYTES,
    DEFAULT_DATA_DIR,
    FILE_NAME,
    SHA256,
    ChecksumMismatch,
    download,
    sha256_file,
)
from bidding_lab.design import report
from bidding_lab.versions import check_versions

DEFAULT_COUNTS = Path("records/counts.json")
DEFAULT_CONVERSION_COUNTS = Path("records/conversion-counts.json")


def checked_archive(archive: Path) -> tuple[dict[str, str], str]:
    """Versions and SHA-256, after both match the registration; checked before any read."""
    versions = check_versions()
    size, sha256 = archive.stat().st_size, sha256_file(archive)
    if (size, sha256) != (BYTES, SHA256):
        raise ChecksumMismatch(
            f"S1: {archive} has {size} bytes and SHA-256 {sha256}; expected {BYTES} and {SHA256}"
        )
    return versions, sha256


def counts(archive: Path, out: Path) -> None:
    versions, sha256 = checked_archive(archive)
    write_counts(archive, out, sha256, versions)


def conversions(archive: Path, out: Path) -> None:
    versions, sha256 = checked_archive(archive)
    record = write_conversion_counts(archive, out, sha256, versions)
    print(json.dumps(record, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bidding-lab")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("download", help="download the data file; check size and SHA-256")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    p = commands.add_parser("counts", help="write the per-day counts of step R0")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--out", type=Path, default=DEFAULT_COUNTS)
    p = commands.add_parser("conversions", help="write how lc rows map to conversion ids")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--out", type=Path, default=DEFAULT_CONVERSION_COUNTS)
    p = commands.add_parser("design", help="print PREREGISTRATION 10 values and S1 to S4")
    p.add_argument("--counts", type=Path, default=DEFAULT_COUNTS)
    args = parser.parse_args(argv)

    if args.command == "download":
        archive = args.data / FILE_NAME
        download(archive)
        print(f"{archive}: {BYTES} bytes, SHA-256 {SHA256}")
        return 0
    if args.command == "counts":
        counts(args.data / FILE_NAME, args.out)
        print(f"wrote {args.out}")
        return 0
    if args.command == "conversions":
        conversions(args.data / FILE_NAME, args.out)
        return 0
    lines, study_ends = report(read_counts(args.counts))
    print("\n".join(lines))
    return 1 if study_ends else 0


if __name__ == "__main__":
    sys.exit(main())
