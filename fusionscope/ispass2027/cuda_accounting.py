"""Account for the device kernels and CUDA API activity in a request trace."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3


def summarize(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        spans = db.execute("""
            SELECT n.start, n.end, n.globalTid, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end > n.start ORDER BY n.start
        """).fetchall()
        kernels = db.execute("""
            SELECT k.start, k.end, s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id
            ORDER BY k.start
        """).fetchall()
        runtime = db.execute("""
            SELECT r.start, r.end, r.globalTid, s.value
            FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId = s.id
        """).fetchall()
        has_copies = db.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'CUPTI_ACTIVITY_KIND_MEMCPY'"
        ).fetchone()
        copies = db.execute(
            "SELECT start, end, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY"
        ).fetchall() if has_copies else []

    requests = [(start, end, tid) for start, end, tid, name in spans if name == "request"]
    if not requests or any(a[1] > b[0] for a, b in zip(requests, requests[1:])):
        raise ValueError("Expected nonoverlapping requests")
    rows = []
    for begin, finish, tid in requests:
        counts = Counter()
        kernel_time = defaultdict(int)
        busy = 0
        covered = begin
        for start, end, name in kernels:
            if begin <= start < end <= finish:
                counts[name] += 1
                kernel_time[name] += end - start
                busy += max(0, end - max(start, covered))
                covered = max(covered, end)
        api_count = Counter()
        api_time = defaultdict(int)
        for start, end, caller, name in runtime:
            if caller == tid and begin <= start < end <= finish:
                api_count[name] += 1
                api_time[name] += end - start
        phase = {name: end - start for start, end, owner, name in spans
                 if owner == tid and begin <= start < end <= finish
                 and name in ("dispatch", "wait", "consume")}
        rows.append({"request_ns": finish - begin, "kernel_counts": dict(counts),
                     "kernel_ns": dict(kernel_time), "busy_ns": busy,
                     "main_thread_cuda_api_counts": dict(api_count),
                     "main_thread_cuda_api_ns": dict(api_time), "host_phases_ns": phase,
                     "cuda_copy_bytes": sum(size for start, end, size in copies if begin <= start < end <= finish)})
    return {"requests": len(rows), "cuda_memcpy_table_present": bool(has_copies), "raw": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    args = parser.parse_args()
    print(json.dumps({key: summarize(args.traces / key / "trace.sqlite") for key in ("V0", "S", "J", "G", "C")
                      if (args.traces / key / "trace.sqlite").is_file()}, indent=2))
