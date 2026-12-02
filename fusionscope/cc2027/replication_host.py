"""Validate the actual Linux host and four distinct physical cores.

This changes only collection-environment validation. Request construction,
compilation, executable binding, timing and effect thresholds remain in the
existing linked-timing modules.
"""
import importlib.metadata
import os
from pathlib import Path
import platform
import re
import socket


def is_physical(plan):
    return plan["hardware"].get("kind") == "physical-host"


def planned_affinity(plan):
    key = "affinity" if is_physical(plan) else "guest_affinity"
    return plan["hardware"][key]


def snapshot():
    if platform.system() != "Linux" or not hasattr(os, "sched_getaffinity"):
        raise ValueError("Original-host replication requires Linux")
    cpuinfo = Path("/proc/cpuinfo").read_text()
    cpus = sorted(os.sched_getaffinity(0))
    topology = []
    for cpu in cpus:
        root = Path(f"/sys/devices/system/cpu/cpu{cpu}")
        topology.append({
            "cpu": cpu,
            "core": int((root / "topology/core_id").read_text()),
            "socket": int((root / "topology/physical_package_id").read_text()),
            "online": int((root / "online").read_text()) if (root / "online").exists() else 1,
        })
    return {
        "system": platform.system(), "hostname": socket.gethostname(),
        "kernel": platform.release(), "python": list(platform.python_version_tuple()[:2]),
        "cpu_models": sorted(set(re.findall(r"^model name\s*:\s*(.+)$", cpuinfo, re.M))),
        "hypervisor_cpu_flag": bool(re.search(r"^flags\s*:.*\bhypervisor\b", cpuinfo, re.M)),
        "affinity": cpus, "logical_cpu_count": os.cpu_count(),
        "memtotal_kib": int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                                 if line.startswith("MemTotal:"))),
        "topology": topology,
        "packages": {name: importlib.metadata.version(name)
                     for name in ("jax", "jaxlib", "numpy", "scipy", "ml_dtypes", "opt_einsum")},
    }


def validate(plan, observed):
    hardware = plan["hardware"]
    expected = planned_affinity(plan)
    if not is_physical(plan):
        raise ValueError("A physical-host validator needs an explicit physical-host plan")
    if expected != sorted(set(expected)) or len(expected) != hardware["physical_cores"]:
        raise ValueError("Plan must name distinct sorted logical CPU IDs")
    if observed["system"] != "Linux" or observed["hypervisor_cpu_flag"]:
        raise ValueError("Expected a Linux physical host, not a hypervisor-flagged guest")
    if observed["affinity"] != expected:
        raise ValueError(f"Apply the frozen affinity {expected} before collecting")
    if not observed["cpu_models"] or any(
            hardware["cpu_model_contains"].lower() not in model.lower()
            for model in observed["cpu_models"]):
        raise ValueError("CPU model does not match the selected AMD/Intel host plan")
    topology = observed["topology"]
    if [row["cpu"] for row in topology] != expected or any(row["online"] != 1 for row in topology):
        raise ValueError("CPU topology does not cover every planned online CPU")
    if len({(row["socket"], row["core"]) for row in topology}) != len(expected):
        raise ValueError("Affinity includes SMT siblings rather than distinct physical cores")
    if hardware["single_socket"] and len({row["socket"] for row in topology}) != 1:
        raise ValueError("Planned cores must belong to one socket")
    if observed["logical_cpu_count"] < len(expected):
        raise ValueError("Inconsistent host CPU inventory")
    if observed["memtotal_kib"] < hardware["minimum_memory_mib"] * 1024:
        raise ValueError("Insufficient host memory for the declared protocol")
    if observed["python"] != ["3", "12"]:
        raise ValueError("Use the original patched Python 3.12 environment")
    for name in ("jax", "jaxlib"):
        if not re.match(r"^0\.9\.0\.1(?:$|[.+-])", observed["packages"][name]):
            raise ValueError(f"Expected the pinned {name} 0.9.0.1 family")
    return observed
