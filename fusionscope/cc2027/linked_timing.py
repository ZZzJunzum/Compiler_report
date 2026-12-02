"""Bind CPU compiler dumps to the very executable used for whole-request timing.

This is an opt-in protocol. Historical separate-audit cohorts are not upgraded by
this module. UUIDs describe an in-process binding, not a hardware attestation of
JIT memory. LLVM/object checks apply to the artifacts emitted by that compile.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
import sys
from time import perf_counter_ns
from uuid import uuid4

from fusionscope.cc2027.partition_probe import (
    ALIASES, CALIBRATION_PAIRS, CASES, OVERRIDE, PASS, compile_mode,
    partition_count, program, reduction_candidates, structure, test_inputs,
)
from fusionscope.ispass2027.compiler_audit import artifact_sets, changes, functions, signatures


SCHEMA = "fusionscope-linked-timing-v1"
EXTRA_FILES = ("input.mlir", "executable.hlo", "executable.bin")
PROCESS_INSTANCE_ID = str(uuid4())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def affinity():
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    import psutil

    return psutil.Process().cpu_affinity()


def environment(jax):
    import jaxlib
    import numpy as np

    root = Path(jaxlib.__file__).parent
    binaries = {p.name: file_digest(p) for p in sorted(root.iterdir())
                if p.suffix in (".so", ".dll", ".pyd")}
    if not binaries:
        raise ValueError("No jaxlib binaries found for provenance")
    sources = {"fusionscope.cc2027.linked_timing": file_digest(Path(__file__))}
    for name, module in sorted(sys.modules.copy().items()):
        path = getattr(module, "__file__", None)
        if name.startswith("fusionscope.") and path and path.endswith(".py"):
            sources[name] = file_digest(Path(path))
    return {"python": sys.version, "platform": platform.platform(),
            "processor": platform.processor(), "jax": jax.__version__,
            "jaxlib": jaxlib.__version__, "numpy": np.__version__,
            "jaxlib_binary_sha256": binaries, "source_sha256": sources,
            "affinity": affinity(), "pid": os.getpid(), "process_instance_id": PROCESS_INSTANCE_ID,
            "flags": {k: os.environ.get(k) for k in
                      ("XLA_FLAGS", "JAX_PLATFORMS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}


def input_fingerprints(jax, inputs):
    import numpy as np

    leaves, tree = jax.tree_util.tree_flatten(jax.device_get(inputs))
    return {"tree": str(tree), "leaves": [
        {"shape": list(a.shape), "dtype": str(a.dtype),
         "sha256": digest(np.ascontiguousarray(a).tobytes())}
        for a in (np.asarray(leaf) for leaf in leaves)]}


def checked_artifacts(folder):
    files = artifact_sets(folder)
    llvm = {name.removesuffix(".ir-with-opt.ll") for name in files
            if name.endswith(".ir-with-opt.ll")}
    objects = {name.removeprefix("obj-file.").removesuffix(".o")
               for name in files if name.endswith(".o")}
    if not llvm or not functions(files, module_scoped=True) or llvm != objects:
        raise ValueError("Incomplete LLVM/object correspondence in " + str(folder))
    return files


def verify_object_payloads(files, serialized):
    # PjRt CPU serialization contains the compiled object payloads. Do not load
    # the opaque executable during offline replay, and do not assume its entire
    # serialization is deterministic (protobuf metadata/order need not be).
    for name, path in files.items():
        if name.endswith(".o"):
            data = path.read_bytes()
            if not data or data not in serialized:
                raise ValueError("Audited object bytes are missing from the actual executable serialization")


def runtime_fingerprint(runtime):
    value = getattr(runtime, "fingerprint", None)
    return value.hex() if isinstance(value, bytes) else str(value) if value is not None else None


def code_audit(native, other, mode, target):
    """Conservative scope check: compare function bodies AND corresponding objects."""
    left = functions(native, module_scoped=True)
    right = functions(other, module_scoped=True)
    changed = changes(left, right)
    delta = changes(signatures(native), signatures(other))
    objects = sorted(name for name in delta if name.endswith(".o"))
    expected_objects = sorted({"obj-file." + module.removesuffix(".ir-with-opt.ll") + ".o"
                               for module, _ in changed})
    allowed = {target.replace("-", "_")} if mode == "target-off" else set()
    reasons = []
    if mode != "pass-off":
        if set(native) != set(other):
            reasons.append("compiler artifact inventory changed")
        if any(symbol.replace("-", "_") not in allowed for _, symbol in changed):
            reasons.append("a non-target optimized function changed")
        if objects != expected_objects:
            reasons.append("object changes do not match the changed function modules")
    return {"accepted": not reasons, "reasons": reasons,
            "changed_functions": [{"module": module, "symbol": symbol, **values}
                                  for (module, symbol), values in changed.items()],
            "changed_objects": objects,
            "changed_reports": sorted(name for name in delta if not name.endswith((".o", ".ll"))),
            "code_changed": bool(changed or objects)}


def audit_bindings(files, configs, native_structure):
    audits = {}
    for lane, config in configs.items():
        if lane == "native":
            continue
        row = code_audit(files["native"], files[lane], **config)
        target = config["target"]
        if target is not None and partition_count(native_structure[target]) == 1 and row["code_changed"]:
            row["accepted"] = False
            row["reasons"].append("an already-serial control changed code")
        audits[lane] = row
    return audits


def check_structure(native, actual, mode, target):
    if mode == "pass-off":
        if any(partition_count(row) != 1 for row in actual.values()):
            raise ValueError("Whole-pass disable retained partitions")
        return
    expected = {name: {**row, "partitions": []}
                if mode == "target-off" and name == target else row
                for name, row in native.items()}
    if actual != expected:
        before = partition_count(native[target]) if target in native else None
        after = partition_count(actual[target]) if target in actual else None
        raise ValueError(f"HLO scope check failed: {mode}, target={target}, tasks={before}->{after}; "
                         "verify that this CPU XLA build contains the partition-cap patch")


@dataclass(frozen=True)
class BoundExecutable:
    executable: object
    runtime: object
    manifest: dict
    reference: dict


def compile_bound(jax, function, inputs, root, run_id, lane, mode, target):
    dest = root / "compiler" / lane
    dest.mkdir(parents=True, exist_ok=False)
    started = perf_counter_ns()
    executable, build, stable = compile_mode(jax, function, inputs, mode, target, dest)
    completed = perf_counter_ns()
    hlo = executable.as_text()
    (dest / "executable.hlo").write_text(hlo, encoding="utf8")
    (dest / "input.mlir").write_text(stable, encoding="utf8")
    files = checked_artifacts(dest)
    runtime = executable.runtime_executable()
    serialized = runtime.client.serialize_executable(runtime)
    verify_object_payloads(files, serialized)
    (dest / "executable.bin").write_bytes(serialized)
    recorded = {**files, **{name: dest / name for name in EXTRA_FILES}}
    manifest = {"schema": SCHEMA, "run_id": run_id, "executable_id": str(uuid4()),
                "pid": os.getpid(), "lane": lane, "mode": mode, "target": target,
                "compile_started_ns": started, "compile_finished_ns": completed,
                "build_ns": build, "stablehlo_sha256": digest(stable.encode()),
                "hlo_sha256": digest(hlo.encode()),
                "runtime_fingerprint": runtime_fingerprint(runtime),
                "serialized_executable_sha256": digest(serialized),
                "object_payloads_verified": True,
                "compile_options": {"xla_dump_to": str(dest.resolve()), "xla_dump_hlo_as_text": True,
                                    "xla_dump_hlo_pass_re": PASS,
                                    "xla_disable_hlo_passes": PASS if mode == "pass-off" else None},
                "partition_override": f"{target}:1" if mode == "target-off" else None,
                "files": {name: {"path": str(path.relative_to(root).as_posix()),
                                 "sha256": file_digest(path)} for name, path in recorded.items()}}
    path = root / "bindings" / f"{lane}.json"
    path.parent.mkdir(exist_ok=True)
    save(path, manifest)
    reference = {"executable_id": manifest["executable_id"],
                 "manifest": path.relative_to(root).as_posix(), "sha256": file_digest(path)}
    return BoundExecutable(executable, runtime, manifest, reference)


def safe_path(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Evidence path leaves its run directory")
    return path


def read_binding(root, reference):
    root = root.resolve()
    path = safe_path(root, reference["manifest"])
    if file_digest(path) != reference["sha256"]:
        raise ValueError("Binding manifest digest differs")
    manifest = json.loads(path.read_text(encoding="utf8"))
    if manifest["executable_id"] != reference["executable_id"] or manifest["schema"] != SCHEMA:
        raise ValueError("Executable identity differs")
    for row in manifest["files"].values():
        if file_digest(safe_path(root, row["path"])) != row["sha256"]:
            raise ValueError("Compiler artifact or source changed after binding")
    files = checked_artifacts(safe_path(root, "compiler/" + manifest["lane"]))
    expected = {name: {"path": path.relative_to(root).as_posix(), "sha256": file_digest(path)}
                for name, path in files.items()}
    if expected != {name: row for name, row in manifest["files"].items()
                    if name not in EXTRA_FILES}:
        raise ValueError("Compiler artifact inventory differs")
    serialized = safe_path(root, manifest["files"]["executable.bin"]["path"]).read_bytes()
    if digest(serialized) != manifest["serialized_executable_sha256"] or not manifest["object_payloads_verified"]:
        raise ValueError("Executable snapshot differs")
    verify_object_payloads(files, serialized)
    return manifest, files


def validate_outputs(jax, executable, inputs, reference, case, provenance):
    import numpy as np

    outputs = jax.device_get(executable(*inputs))
    if provenance.get("reference_output_indices") is not None:
        outputs = tuple(outputs[i] for i in provenance["reference_output_indices"])
    errors = []
    for index, (got, want) in enumerate(zip(outputs, reference, strict=True)):
        dtype = (want.dtype if case.startswith("npbench-") else
                 np.float32 if case in CASES or index == 0 else np.int32)
        if got.shape != want.shape or got.dtype != dtype:
            raise ValueError(f"Output signature differs for output {index}")
        if np.issubdtype(want.dtype, np.inexact):
            rtol, atol = (3e-5, 2e-4) if case in CASES else (3e-4, 3e-4)
            np.testing.assert_allclose(got, want, rtol=rtol, atol=atol)
        else:
            np.testing.assert_array_equal(got, want)
        errors.append(float(np.max(np.abs(got - want))))
    return errors


def run(case, assets, out, process, *, candidates=None, scoped_only=False,
        native_control=False, warmup=8, rounds=32, all_candidates=False):
    """Use the existing requests and compiler entry point; never recompile for timing."""
    import jax

    if process < 0 or warmup < 0 or rounds < 1:
        raise ValueError("Invalid process or timing configuration")
    if jax.default_backend() != "cpu" or any(name in os.environ for name in
            (OVERRIDE, "FUSIONSCOPE_CPU_PARTITION_POLICY")):
        raise ValueError("Use CPU with no preset partition overrides")
    if os.name == "nt" and not str(out.resolve()).isascii():
        raise ValueError("This Windows XLA cannot reliably dump to non-ASCII paths; use an ASCII --out")
    out.mkdir(parents=True, exist_ok=False)
    jax.config.update("jax_enable_compilation_cache", False)
    record = {"schema": SCHEMA, "run_id": str(uuid4()), "case": case, "process": process,
              "process_instance_id": PROCESS_INSTANCE_ID,
              "status": "collecting", "purpose": "native_control" if native_control else "scoped_intervention",
              "warmup": warmup, "rounds": rounds, "bindings": {}, "audit": {},
              "validation_max_abs_error": {}, "stage": "request"}
    try:
        if case in CASES:
            seed, arrays, reference = test_inputs(case, process)
            inputs, function, provenance = jax.device_put(arrays), program(case.split("-")[0]), {"seed": seed}
        else:
            from fusionscope.cc2027.diagnostic_budget import request

            provenance, inputs, function, reference = request(case, assets)
        inputs = jax.block_until_ready(inputs)
        record.update(fixture=provenance, environment=environment(jax), inputs=input_fingerprints(jax, inputs))
        probe, build, stable = compile_mode(jax, function, inputs, "native")
        native_hlo = probe.as_text()
        native_structure = structure(native_hlo)
        (out / "probe.hlo").write_text(native_hlo, encoding="utf8")
        record.update(probe_build_ns=build, stablehlo_sha256=digest(stable.encode()),
                      native_structure=native_structure)
        if native_control:
            if candidates or all_candidates:
                raise ValueError("Native control cannot include intervention candidates")
            targets = []
        elif candidates is not None:
            targets = list(candidates)
        elif all_candidates:
            targets = [name for name, row in native_structure.items()
                       if row["kind"] == "fusion" and partition_count(row) > 1]
        else:
            targets = reduction_candidates(native_hlo)
            if len(targets) != 1:
                raise ValueError(f"Selector abstention: expected one auxiliary reduction, found {targets}")
        if not native_control and not targets:
            raise ValueError("No applicable entry-fusion candidate")
        reserved = {"native", "native-repeat", "pass-off", *ALIASES}
        if len(targets) != len(set(targets)) or any(
                name not in native_structure or native_structure[name]["kind"] != "fusion"
                or name in reserved or Path(name).name != name or "\\" in name for name in targets):
            raise ValueError("Candidates must be distinct named entry fusions")
        configs = {"native": ("native", None), "native-repeat": ("native", None)}
        if not (scoped_only or native_control):
            configs["pass-off"] = ("pass-off", None)
        configs.update({name: ("target-off", name) for name in targets})
        record.update(targets=targets, planned_lanes=list(configs),
                      configs={key: {"mode": mode, "target": target} for key, (mode, target) in configs.items()})
        rng = random.Random(75401 + process)
        order = list(configs)
        rng.shuffle(order)
        record["compile_order"] = order
        save(out / "run.json", record)
        bound = {}
        record["stage"] = "compile_and_validate"
        for lane in order:
            mode, target = configs[lane]
            item = compile_bound(jax, function, inputs, out, record["run_id"], lane, mode, target)
            if any(item.executable is other.executable or item.runtime is other.runtime
                   for other in bound.values()):
                raise ValueError("Independently compiled lanes unexpectedly share an executable handle")
            bound[lane] = item
            record["bindings"][lane] = item.reference
            if item.manifest["stablehlo_sha256"] != record["stablehlo_sha256"]:
                raise ValueError("StableHLO changed between executable instances")
            check_structure(native_structure, structure(item.executable.as_text()), mode, target)
            record["validation_max_abs_error"][lane] = validate_outputs(
                jax, item.executable, inputs, reference, case, provenance)
        record["stage"] = "code_audit"
        files = {lane: read_binding(out, item.reference)[1] for lane, item in bound.items()}
        record["audit"] = audit_bindings(files, record["configs"], native_structure)
        if any(not value["accepted"] for value in record["audit"].values()):
            raise ValueError("Same-instance code audit rejected; see per-lane reasons")
        # Retain the actual objects returned above. No lowering, compilation, dump
        # access, hashing, or output conversion takes place inside timed intervals.
        lanes = {**bound, **{alias: bound["native"] for alias in ALIASES}}
        record["timing_bindings"] = {lane: item.reference for lane, item in lanes.items()}
        samples = {lane: [] for lane in lanes}
        record["stage"] = "timing"
        if affinity() != record["environment"]["affinity"]:
            raise ValueError("CPU affinity changed before timing")
        record["timing_started_ns"] = perf_counter_ns()
        record["round_order"] = []
        for step in range(-warmup, rounds):
            order = list(lanes)
            rng.shuffle(order)
            record["round_order"].append(order)
            for lane in order:
                executable = lanes[lane].executable
                start = perf_counter_ns()
                jax.block_until_ready(executable(*inputs))
                elapsed = perf_counter_ns() - start
                if step >= 0:
                    samples[lane].append(elapsed)
        record.update(timing_finished_ns=perf_counter_ns(), timings_ns=samples, stage="post_timing_check")
        if affinity() != record["environment"]["affinity"]:
            raise ValueError("CPU affinity changed during timing")
        for item in bound.values():
            read_binding(out, item.reference)
            if (item.executable.runtime_executable() is not item.runtime
                    or runtime_fingerprint(item.runtime) != item.manifest["runtime_fingerprint"]
                    or digest(item.executable.as_text().encode()) != item.manifest["hlo_sha256"]):
                raise ValueError("Executable instance or HLO changed during timing")
        record.update(status="complete", stage="complete")
    except Exception as error:
        record.update(status="rejected", reason=f"{type(error).__name__}: {error}")
        record["uncompleted_lanes"] = [name for name in record.get("planned_lanes", [])
                                       if name not in record["validation_max_abs_error"]]
        record["uncompleted_reason"] = "stopped_after_recorded_rejection; no measurements imputed"
        save(out / "run.json", record)
        raise
    save(out / "run.json", record)
    verify_run(out)
    return record


def verify_run(root):
    """Replay the provenance join and audits from raw files, without importing JAX."""
    record = json.loads((root / "run.json").read_text(encoding="utf8"))
    if record["schema"] != SCHEMA:
        raise ValueError("This is not a linked-timing cohort")
    manifests, files, ids = {}, {}, set()
    for lane, reference in record["bindings"].items():
        manifest, artifacts = read_binding(root, reference)
        if (manifest["lane"] != lane or manifest["run_id"] != record["run_id"]
                or manifest["pid"] != record["environment"]["pid"] or manifest["executable_id"] in ids):
            raise ValueError("Duplicate executable or cross-run binding")
        ids.add(manifest["executable_id"])
        manifests[lane], files[lane] = manifest, artifacts
    if record["status"] == "rejected":
        if not record.get("reason"):
            raise ValueError("Rejected record lacks its reason")
        return {"status": "rejected", "reason": record["reason"], "bound_executables": len(ids)}
    planned = set(record["planned_lanes"])
    if (record["status"] != "complete" or set(manifests) != planned
            or set(record["validation_max_abs_error"]) != planned
            or set(record["configs"]) != planned or set(record["compile_order"]) != planned
            or len(record["compile_order"]) != len(planned)):
        raise ValueError("Incomplete planned compile/validation cells")
    if structure((root / "probe.hlo").read_text(encoding="utf8")) != record["native_structure"]:
        raise ValueError("Probe structure differs")
    for lane, manifest in manifests.items():
        config = record["configs"][lane]
        if any(manifest[key] != config[key] for key in ("mode", "target")):
            raise ValueError("Compiled lane differs from its plan")
        text = {name: safe_path(root, manifest["files"][name]["path"]).read_text(encoding="utf8")
                for name in ("input.mlir", "executable.hlo")}
        if (digest(text["input.mlir"].encode()) != record["stablehlo_sha256"]
                or manifest["stablehlo_sha256"] != record["stablehlo_sha256"]
                or digest(text["executable.hlo"].encode()) != manifest["hlo_sha256"]
                or not 0 < manifest["compile_started_ns"] <= manifest["compile_finished_ns"]
                    <= record["timing_started_ns"] < record["timing_finished_ns"]):
            raise ValueError("Source, executable HLO or compilation/timing order differs")
        check_structure(record["native_structure"], structure(text["executable.hlo"]), **config)
    audit = audit_bindings(files, record["configs"], record["native_structure"])
    if audit != record["audit"] or any(not row["accepted"] for row in audit.values()):
        raise ValueError("Raw code audit differs or rejected")
    expected = {**record["bindings"], **{alias: record["bindings"]["native"] for alias in ALIASES}}
    if record["timing_bindings"] != expected or set(record["timings_ns"]) != set(expected):
        raise ValueError("A timed executable is not the audited instance")
    if (len(record["round_order"]) != record["warmup"] + record["rounds"]
            or any(set(order) != set(expected) or len(order) != len(expected) for order in record["round_order"])
            or any(len(values) != record["rounds"] or any(type(t) is not int or t <= 0 for t in values)
                   for values in record["timings_ns"].values())):
        raise ValueError("Missing, duplicate, or invalid timing cells")
    return {"status": "complete", "purpose": record["purpose"], "bound_executables": len(ids),
            "timing_samples": sum(map(len, record["timings_ns"].values()))}


def summarize(root, processes=5):
    if processes < 1:
        raise ValueError("Specify a positive planned process count")
    folders = [root / f"p{i}" for i in range(processes)]
    if {p.name for p in root.glob("p*") if p.is_dir()} != {p.name for p in folders}:
        raise ValueError("Process inventory differs from plan; rerun missing cells")
    verified = [verify_run(folder) for folder in folders]
    records = [json.loads((folder / "run.json").read_text(encoding="utf8")) for folder in folders]
    if any(row["process"] != i for i, row in enumerate(records)) or len({r["run_id"] for r in records}) != processes:
        raise ValueError("Incorrect or duplicated process records")
    if len({row["process_instance_id"] for row in records}) != processes:
        raise ValueError("The protocol requires fresh processes, not repeated runs in one process")
    result = {"schema": SCHEMA, "planned_processes": processes, "processes": verified,
              "complete_processes": sum(row["status"] == "complete" for row in verified)}
    if result["complete_processes"] != processes:
        return {**result, "status": "rejected_cohort", "effects": None,
                "reason": "Every planned process is retained; no stable-process subset is scored"}
    for row in records[1:]:
        for key in ("case", "purpose", "targets", "configs", "warmup", "rounds", "stablehlo_sha256", "native_structure"):
            if row[key] != records[0][key]:
                raise ValueError(f"Cohort mismatch: {key}")
        for key in ("platform", "processor", "jax", "jaxlib", "numpy", "affinity", "jaxlib_binary_sha256", "source_sha256", "flags"):
            if row["environment"][key] != records[0]["environment"][key]:
                raise ValueError(f"Environment mismatch: {key}")
        if row["case"] not in CASES and (row["fixture"] != records[0]["fixture"] or row["inputs"] != records[0]["inputs"]):
            raise ValueError("Model fixture or inputs differ across processes")
    rows = [{lane: median(values) for lane, values in row["timings_ns"].items()} for row in records]
    # This new protocol declares the conservative maximum of six alias contrasts;
    # it does not silently replace historical interpolated-95th-percentile floors.
    floor = max(abs(median(row[a] - row[b] for row in rows)) for a, b in CALIBRATION_PAIRS)
    effects = {}
    for lane in records[0]["planned_lanes"]:
        if lane == "native":
            continue
        paired = [row[lane] - row["native"] for row in rows]
        value = median(paired)
        changed = all(row["audit"][lane]["code_changed"] for row in records)
        enough = processes >= 5 and sum(t * value > 0 for t in paired) >= processes - 1
        resolved = changed and abs(value) > floor and enough
        serial = lane in records[0]["targets"] and partition_count(records[0]["native_structure"][lane]) == 1
        effects[lane] = {"paired_ns": paired, "median_ns": value, "resolved": resolved,
                         "status": "already_serial_control" if serial else "code_identical_control" if not changed
                                   else "resolved" if resolved else "completed_unresolved"}
    return {**result, "status": "complete", "case": records[0]["case"],
            "purpose": records[0]["purpose"], "alias_floor_ns": floor, "effects": effects}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--verify", action="store_true")
    action.add_argument("--summarize", type=int, metavar="PROCESSES")
    action.add_argument("--native-control", action="store_true")
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--process", type=int, default=0)
    args = parser.parse_args()
    if args.native_control:
        if not args.case:
            parser.error("--native-control requires --case")
        run(args.case, None, args.out, args.process, native_control=True)
        result = verify_run(args.out)
    elif args.verify:
        result = verify_run(args.out)
    else:
        result = summarize(args.out, args.summarize)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
