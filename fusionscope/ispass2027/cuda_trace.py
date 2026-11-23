"""Summarize completed CUDA kernel intervals from a scoped Nsight Systems trace."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3


def summarize(path, calls):
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        spans = db.execute("""
            SELECT n.start, n.end
            FROM NVTX_EVENTS AS n
            LEFT JOIN StringIds AS s ON s.id = n.textId
            WHERE COALESCE(n.text, s.value) = 'request' AND n.end > n.start
            ORDER BY n.start
        """).fetchall()
        has_kernels = db.execute("""
            SELECT 1 FROM sqlite_master WHERE name = 'CUPTI_ACTIVITY_KIND_KERNEL'
        """).fetchone()
        if not has_kernels:
            raise ValueError("No CUDA kernel activity. Reprofile CUDA graphs with --cuda-graph-trace=node.")
        kernels = db.execute("""
            SELECT k.start, k.end, k.deviceId, COALESCE(s.value, '<unknown>')
            FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
            LEFT JOIN StringIds AS s ON s.id = k.shortName
            ORDER BY k.start
        """).fetchall()
    if len(spans) != calls or any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError(f"Expected {calls} nonoverlapping request ranges, found {len(spans)}")

    per_request = [[] for _ in spans]
    request = 0
    for row in kernels:
        while request + 1 < calls and row[0] >= spans[request][1]:
            request += 1
        if spans[request][0] <= row[0] < row[1] <= spans[request][1]:
            per_request[request].append(row)
        elif row[0] < spans[request][1] and row[1] > spans[request][0]:
            raise ValueError("A CUDA kernel crosses a synchronized request boundary")
    if not all(per_request):
        raise ValueError("A captured request has no complete CUDA kernels")
    scoped = [row for items in per_request for row in items]
    if len({row[2] for row in scoped}) != 1:
        raise ValueError("Expected kernels on a single device")
    busy_ns = 0
    covered_until = scoped[0][0]
    for start, end, _, _ in scoped:
        busy_ns += max(0, end - max(start, covered_until))
        covered_until = max(covered_until, end)
    return {
        "requests": calls, "kernel_launches": len(scoped),
        "kernel_launches_per_request": [len(items) for items in per_request],
        "unattributed_kernel_count": len(kernels) - len(scoped),
        "gpu_kernel_busy_ns_per_request": busy_ns / calls,
        "kernel_names": dict(Counter(name for _, _, _, name in scoped)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--calls", type=int, required=True)
    args = parser.parse_args()
    if args.calls < 1:
        parser.error("Require a positive request count")
    print(json.dumps(summarize(args.trace.resolve(), args.calls), indent=2))


if __name__ == "__main__":
    main()
