"""Compile and compare the native and capped partitions of one XLA entry fusion."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
from time import perf_counter_ns

import numpy as np


OVERRIDE = "FUSIONSCOPE_CPU_PARTITION"
POLICY = "FUSIONSCOPE_CPU_PARTITION_POLICY"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def target_map(text):
    from fusionscope.hlo import kernel_structure

    return {item["name"]: item for item in kernel_structure(text)}


def target_features(text, name):
    from fusionscope.hlo import Module, REF

    module = Module(text)
    ops = {op.name: op for op in module.comps[module.entry]}
    target = ops[name]
    rows = re.match(r"\(s32\[(\d+)\]", target.shape)
    if not rows:
        raise ValueError(f"Expected a tuple of row counts on {name}")
    sizes = []
    for operand in REF.findall(target.operands):
        match = re.match(r"\w+\[([\d,]*)\]", ops[operand].shape)
        if match:
            sizes.append(math.prod(int(dim) for dim in match[1].split(",") if dim))
    if not sizes:
        raise ValueError(f"Missing static array inputs on {name}")
    return {"rows": int(rows[1]), "largest_operand_elements": max(sizes)}


def verify_attachment(native, candidate, target, cap):
    unchanged = set(native) - {target}
    if set(native) != set(candidate) or any(native[name] != candidate[name] for name in unchanged):
        raise ValueError("Partition annotations or identities changed outside the requested fusion")
    before, after = native[target], candidate[target]
    if before["kind"] != "fusion" or after["role"] != "observer":
        raise ValueError("Target must be an observer-only entry fusion")
    if math.prod(after["partitions"]) > min(math.prod(before["partitions"]), cap):
        raise ValueError("Generated partition count exceeds the requested cap")


def choose_target(structure, name):
    matching = [
        key for key, item in structure.items()
        if item["kind"] == "fusion" and item["role"] == "observer"
    ]
    if name:
        if name not in matching:
            raise ValueError(f"Target {name!r} is not an observer-only fusion. Candidates: {matching}")
        return name
    partitioned = [key for key in matching if structure[key]["partitions"]]
    eligible = partitioned or matching
    if len(eligible) != 1:
        raise ValueError(f"Specify --target after inspecting native.hlo. Candidates: {eligible}")
    return eligible[0]


def run(options):
    if any(key in os.environ for key in (OVERRIDE, POLICY)):
        raise ValueError("Unset FusionScope compiler overrides before benchmarking")
    if options.rounds < 1 or options.warmup < 0 or options.process_index < 0:
        raise ValueError("Invalid timing configuration")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    import jaxlib
    import psutil

    jax.config.update("jax_enable_compilation_cache", False)
    psutil_process = psutil.Process()
    affinity = psutil_process.cpu_affinity() if hasattr(psutil_process, "cpu_affinity") else None

    if options.fixture:
        if options.model in ("bert-request", "bert-attention"):
            from fusionscope.ispass2027.request import fixture, program
            arguments, reference = fixture(options.fixture)
            def make_program(key):
                return program(key, observe_attention=options.model == "bert-attention")
        elif options.model == "resnet18-request":
            from fusionscope.ispass2027.vision_request import fixture, program
            arguments, reference = fixture(options.fixture)
            make_program = program
        elif options.model == "bert":
            from fusionscope.ispass2027.bert_block import fixture, program
            arguments, reference = fixture(options.fixture)
            make_program = program
        elif options.model == "resnet18":
            from fusionscope.ispass2027.model_block import fixture, program
            arguments, reference = fixture(options.fixture)
            make_program = program
        else:
            from fusionscope.ispass2027 import heldout_blocks

            block, names = {
                "convnext": (heldout_blocks.convnext, heldout_blocks.CONVNEXT),
                "mobilenet": (heldout_blocks.mobilenet, heldout_blocks.MOBILENET),
            }[options.model]
            arguments, reference = heldout_blocks.fixture(options.fixture, names)

            def make_program(key):
                return heldout_blocks.program(block, key)

        case_name = options.fixture.stem
    else:
        from fusionscope.partition.workloads import cases, inputs, program

        case = next((item for item in cases("discovery") if item.name == options.case), None)
        if case is None:
            raise ValueError(f"Unknown discovery case {options.case!r}")
        arguments = next(iter(inputs(case).values()))
        reference = None
        case_name = case.name

        def make_program(key):
            return program(case, key)

    low_level = {"J"}
    if options.policy:
        low_level.add("policy")
    if options.global_off:
        if tuple(map(int, jax.__version__.split(".")[:2])) < (0, 9):
            raise ValueError("Whole-module pass controls require JAX 0.9 or later")
        low_level.add("module-off")
    candidates, build, structure = {}, {}, {}
    options.out.mkdir(parents=True, exist_ok=False)
    override = {}
    if options.caps:
        if not options.target or not re.fullmatch(r"[\w.-]+", options.target):
            raise ValueError("Run --probe, then specify the observer name with --target")
        override.update({f"cap-{cap}": (OVERRIDE, f"{options.target}:{cap}") for cap in sorted(set(options.caps))})
        low_level.update(override.keys())
    if options.policy:
        available = len(affinity) if affinity is not None else (os.cpu_count() or 1)
        override["policy"] = (POLICY, ":".join(map(str, (available, *options.policy))))
    if override:
        markers = {name.encode() + b"\x00" for name, _ in override.values()}
        libraries = sorted(Path(jaxlib.__file__).parent.glob("*.so"))
        for marker in markers:
            if not any(has_marker(path, marker) for path in libraries):
                raise ValueError(f"Patched compiler required for {marker[:-1].decode()}")

    from jax import config

    if config.jax_enable_compilation_cache:
        raise ValueError("Disable JAX compilation cache for this experiment")
    if options.dump_compiler and options.probe:
        raise ValueError("Compiler artifact capture requires a measurement run")

    compile_order = ["J"] if options.probe else ["V0", "S", "J", *override]
    if options.fixture and options.model.endswith("-request") and not options.probe:
        compile_order.append("P")
        if options.model == "resnet18-request":
            compile_order.append("R")
    if options.fixture and options.model == "bert-attention" and not options.probe:
        compile_order.extend(("G", "T"))
    if options.narrow_counts:
        if options.probe or options.model not in ("bert-request", "resnet18-request") or not options.fixture:
            raise ValueError("Narrow counts need a full request fixture and a benchmark run")
        compile_order.append("N")
    if options.global_off:
        compile_order.append("module-off")
    random.Random(519 + options.process_index).shuffle(compile_order)
    stable = {}
    native_hlo = None
    for key in compile_order:
        program_kind = "J" if key in override or key == "module-off" else key
        knob = override.get(key)
        jax.clear_caches()
        start = perf_counter_ns()
        lowered = jax.jit(make_program(program_kind)).lower(*arguments)
        if knob:
            os.environ[knob[0]] = knob[1]
        try:
            compiler_options = {}
            if options.dump_compiler:
                compiler_options.update(
                    xla_dump_to=str((options.out / "compiler" / key).resolve()),
                    xla_dump_hlo_as_text=True,
                    xla_dump_hlo_pass_re="cpu-parallel-task-assigner",
                )
            if key == "module-off":
                compiler_options["xla_disable_hlo_passes"] = "cpu-parallel-task-assigner"
            compiled = lowered.compile(compiler_options=compiler_options)
        finally:
            if knob:
                del os.environ[knob[0]]
        build[key] = perf_counter_ns() - start
        candidates[key] = compiled
        label = "native" if key == "J" else key
        text = compiled.as_text()
        (options.out / f"{label}.hlo").write_text(text, encoding="utf8")
        if key == "J":
            native_hlo = text
        if key in low_level:
            structure[key] = target_map(text)
            stable[key] = str(lowered.compiler_ir(dialect="stablehlo")).splitlines()[1:]

    (options.out / "native.structure.json").write_text(
        json.dumps(structure["J"], indent=2) + "\n", encoding="utf8"
    )
    if options.probe:
        return
    for key in low_level - {"J"}:
        if stable[key] != stable["J"]:
            raise ValueError(f"Input StableHLO changed for {key}")
    target = options.target
    if options.caps:
        target = choose_target(structure["J"], target)
        for cap in sorted(set(options.caps)):
            verify_attachment(structure["J"], structure[f"cap-{cap}"], target, cap)
    features = target_features(native_hlo, target) if target else None
    if options.policy and target:
        minimum_elements, minimum_rows = options.policy
        selected_cap = max(1, min(
            available,
            features["largest_operand_elements"] // minimum_elements,
            features["rows"] // minimum_rows,
        ))
        comparison = f"cap-{selected_cap}"
        if comparison not in structure:
            raise ValueError(f"Policy verification needs the explicit comparator {comparison}")
        if structure["policy"] != structure[comparison]:
            raise ValueError(
                f"The emitted policy does not match {comparison}: "
                f"{structure['policy'][target]} vs {structure[comparison][target]}"
            )
    elif options.policy and structure["policy"] != structure["J"]:
        if set(structure["J"]) != set(structure["policy"]):
            raise ValueError("Policy changed the set of entry kernels")
        changed = [name for name in structure["J"] if structure["J"][name] != structure["policy"][name]]
        if len(changed) != 1:
            raise ValueError(f"Policy must only change one observer fusion, saw {changed}")
        name, = changed
        verify_attachment(structure["J"], structure["policy"], name, math.prod(structure["J"][name]["partitions"]))

    expected_main, sites = jax.jit(make_program("diagnostic"))(*arguments)
    if reference is not None:
        np.testing.assert_allclose(expected_main, reference, rtol=3e-4, atol=3e-4)
    if options.model != "bert-attention":
        sites = sites[:2]
    expected_counts = [np.count_nonzero(np.asarray(site) > 0, axis=-1).reshape(-1) for site in sites]
    for key, executable in candidates.items():
        actual = jax.block_until_ready(executable(*arguments))
        np.testing.assert_allclose(actual[0], expected_main, rtol=3e-4, atol=3e-4)
        if key != "V0":
            for counts, expected in zip(actual[1:], expected_counts, strict=True):
                if counts.dtype != np.int32 or counts.shape != expected.shape:
                    raise ValueError(f"Unexpected count type or shape for {key}: {counts.shape} {counts.dtype}")
                np.testing.assert_array_equal(np.asarray(counts), expected)

    if options.verify_only:
        (options.out / "validated.json").write_text(
            json.dumps({"case": case_name, "candidates": sorted(candidates),
                        "fixture_sha256": digest(options.fixture) if options.fixture else None},
                       indent=2) + "\n", encoding="utf8",
        )
        return

    rng = random.Random(137 + options.process_index)
    lanes = {**candidates, **{f"J-aa{idx}": candidates["J"] for idx in range(1, 4)}}
    if options.request_controls:
        for baseline in ("V0", "S"):
            lanes.update({f"{baseline}-aa{idx}": candidates[baseline] for idx in range(1, 4)})
    durations = {key: [] for key in lanes}
    for round_index in range(-options.warmup, options.rounds):
        order = list(lanes)
        rng.shuffle(order)
        for key in order:
            start = perf_counter_ns()
            jax.block_until_ready(lanes[key](*arguments))
            elapsed = perf_counter_ns() - start
            if round_index >= 0:
                durations[key].append(elapsed)

    result = {
        "case": case_name, "jax": jax.__version__, "jaxlib": jaxlib.__version__,
        "features": features,
        "affinity": affinity, "target": target, "process_index": options.process_index,
        "fixture_sha256": digest(options.fixture) if options.fixture else None,
        "warmup": options.warmup, "rounds": options.rounds, "dump_compiler": options.dump_compiler,
        "build_ns": build, "compile_order": compile_order, "policy": options.policy,
        "timings_ns": durations,
        "median_ns": {key: statistics.median(samples) for key, samples in durations.items()},
        "partition_structure": structure,
    }
    (options.out / "measurement.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


def has_marker(path, marker):
    with path.open("rb") as file:
        previous = b""
        while chunk := file.read(1024 * 1024):
            data = previous + chunk
            if marker in data:
                return True
            previous = data[-len(marker):]
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    workload = parser.add_mutually_exclusive_group(required=True)
    workload.add_argument("--case")
    workload.add_argument("--fixture", type=Path)
    parser.add_argument("--model", choices=("resnet18", "bert", "bert-request", "resnet18-request", "bert-attention", "convnext", "mobilenet"), default="resnet18")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--caps", type=int, nargs="+")
    parser.add_argument("--target")
    parser.add_argument("--policy", type=int, nargs=2, metavar=("MIN_ELEMENTS", "MIN_ROWS"))
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--verify-only", action="store_true", help="Check outputs without timing")
    parser.add_argument("--dump-compiler", action="store_true")
    parser.add_argument("--narrow-counts", action="store_true")
    parser.add_argument("--request-controls", action="store_true")
    parser.add_argument("--global-off", action="store_true", help="Collect the whole-module pass-off control")
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--process-index", type=int, default=0)
    options = parser.parse_args()
    if any(value < 1 for values in (options.caps, options.policy) for value in (values or [])):
        parser.error("Task caps and policy inputs must be positive")
    if options.probe and (options.caps or options.policy or options.global_off or options.verify_only):
        parser.error("Probe mode compiles the native program only")
    run(options)


if __name__ == "__main__":
    main()
