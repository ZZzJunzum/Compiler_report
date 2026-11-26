"""Run FusionScope on a single idle company GPU under the shared project locks."""

import argparse
import fcntl
import os
from pathlib import Path
import socket
import subprocess
from time import monotonic, sleep


def query(fields):
    return subprocess.check_output(
        ["nvidia-smi", fields, "--format=csv,noheader,nounits"], text=True
    ).splitlines()


def idle_cards():
    occupied = set(query("--query-compute-apps=gpu_uuid"))
    for row in query("--query-gpu=index,uuid,memory.used,utilization.gpu"):
        index, uuid, memory, utilization = map(str.strip, row.split(","))
        if uuid not in occupied and memory == utilization == "0":
            yield index, uuid


def lock(path):
    handle = path.open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def try_start(args):
    project = args.root.resolve()
    shared = Path("/mnt/data2/fangerqi/egorecon/docs/experiments")
    with (shared / ".company-gpu-dispatch.lock").open("a") as dispatch:
        fcntl.flock(dispatch, fcntl.LOCK_EX)
        for slot in range(2):
            capacity = lock(shared / f".company-gpu-slot{slot}.lock")
            if capacity is None:
                continue
            for index, uuid in idle_cards():
                card = lock(shared / f".company-gpu-{index}.lock")
                if card is None:
                    continue
                if (index, uuid) not in list(idle_cards()):
                    card.close()
                    continue
                print(f"Claimed {uuid} at device index {index} in shared slot {slot}", flush=True)
                fcntl.flock(dispatch, fcntl.LOCK_UN)
                os.set_inheritable(capacity.fileno(), True)
                os.set_inheritable(card.fileno(), True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, FUSIONSCOPE_COMPANY_LOCKED=uuid)
                script = {"telemetry": "run_telemetry_benchmark.sh", "matched": "run_cross_backend_gpu.sh",
                          "service": "run_service_budget.sh"}[args.panel]
                command = project / "bench/scripts" / script
                arguments = ["bash", str(command), str(project), args.session]
                if args.timed_session:
                    arguments.append(args.timed_session)
                os.execvpe("bash", arguments, env)
            capacity.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("session")
    parser.add_argument("timed_session", nargs="?")
    parser.add_argument("--panel", choices=("matched", "telemetry", "service"), default="matched")
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args()
    if args.panel != "matched" and args.timed_session:
        parser.error("A source timing session is supported only for the matched panel")
    if args.wait_seconds < 0:
        parser.error("--wait-seconds must be nonnegative")
    if socket.gethostname().split(".")[0] != "gpu003":
        parser.error("The direct GPU launcher is specific to gpu003")
    deadline = monotonic() + args.wait_seconds
    while True:
        try_start(args)
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise SystemExit("No idle GPU and shared slot available")
        sleep(min(30, remaining))


if __name__ == "__main__":
    main()
