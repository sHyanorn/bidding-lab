"""The memory guard of every pipeline process (PREREGISTRATION S8; D074, D085).

`python -m bidding_lab.guard LIMIT RESULT -- ARGV...` runs ARGV as its child, reads the child's
VmHWM from /proc/<pid>/status every 0.2 s, kills it with SIGKILL above LIMIT bytes and, when it
ends, writes to RESULT the exit code, the peak and the wall time. The peak is the child's
`ru_maxrss` from the rusage that `wait4` returns. Linux counts in it the resident peak of the
process that started the child (`exec` keeps the larger of the old and the new address space's
peak), so this module imports the standard library only and the pipeline starts every process
through it: a child started from the pipeline's own process would carry that process's peak.
"""

import json
import os
import select
import signal
import subprocess
import sys
import time
from typing import Any

INTERVAL = 0.2
EXIT_OVER_MEMORY = 3


def vm_hwm(pid: int) -> int | None:
    """VmHWM of a running process in bytes; None once it has ended."""
    try:
        with open(f"/proc/{pid}/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except FileNotFoundError:
        return None
    return None  # an ended process that is not yet waited for has no address space


def guard(argv: list[str], limit: int, interval: float = INTERVAL) -> dict[str, Any]:
    """Run `argv` under the guard; its exit code is recorded as 3 when its peak passed `limit`,
    whether or not the guard killed it (D074)."""
    start = time.monotonic()
    process = subprocess.Popen(argv)
    pidfd = os.pidfd_open(process.pid)
    killed = False
    try:
        while True:
            hwm = vm_hwm(process.pid)
            if not killed and hwm is not None and hwm > limit:
                os.kill(process.pid, signal.SIGKILL)
                killed = True
            ready, _, _ = select.select([pidfd], [], [], interval)
            if ready:
                break
    finally:
        os.close(pidfd)
    _, status, usage = os.wait4(process.pid, 0)
    process.returncode = os.waitstatus_to_exitcode(status)
    peak = usage.ru_maxrss * 1024
    over = killed or peak > limit
    return {
        "exit_code": EXIT_OVER_MEMORY if over else process.returncode,
        "vm_hwm_bytes": peak,
        "wall_seconds": round(time.monotonic() - start, 3),
    }


def main(args: list[str]) -> int:
    if len(args) < 4 or args[2] != "--":
        print("usage: python -m bidding_lab.guard LIMIT RESULT -- ARGV...", file=sys.stderr)
        return 2
    result = guard(args[3:], int(args[0]))
    with open(args[1], "w", encoding="utf-8") as f:
        json.dump(result, f)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
