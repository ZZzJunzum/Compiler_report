"""Run FusionScope on a single idle company GPU under the shared project locks."""

import argparse
import fcntl
import os
from pathlib import Path
import socket
import subprocess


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("session")
    parser.add_argument("timed_session", nargs="?")
    args = parser.parse_args()
    if socket.gethostname().split(".")[0] != "gpu003":
        parser.error("The direct GPU launcher is specific to gpu003")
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
                command = project / "bench/scripts/run_cross_backend_gpu.sh"
                arguments = ["bash", str(command), str(project), args.session]
                if args.timed_session:
                    arguments.append(args.timed_session)
                os.execvpe("bash", arguments, env)
            capacity.close()
    raise SystemExit("No idle GPU and shared slot available")


if __name__ == "__main__":
    main()
