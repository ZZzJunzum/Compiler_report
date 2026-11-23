"""Capture CPU runtime events separately from performance measurements."""

import argparse
import gzip
import json
import os
from collections import Counter
from pathlib import Path


def run(fixture, output, calls):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    from fusionscope.ispass2027.request import fixture as load_fixture, program

    jax.config.update("jax_enable_compilation_cache", False)
    arguments, _ = load_fixture(fixture)
    output.mkdir(parents=True)
    found = {}
    for key in ("V0", "S", "J"):
        executable = jax.jit(program(key)).lower(*arguments).compile()
        for _ in range(4):
            jax.block_until_ready(executable(*arguments))
        folder = output / key
        with jax.profiler.trace(str(folder), create_perfetto_trace=True):
            for _ in range(calls):
                with jax.profiler.TraceAnnotation(f"request_{key}"):
                    jax.block_until_ready(executable(*arguments))
        trace, = folder.rglob("perfetto_trace.json.gz")
        with gzip.open(trace, "rt") as stream:
            events = json.load(stream)["traceEvents"]
        shown = Counter(event.get("name", "") for event in events if event.get("ph") == "X")
        found[key] = {"complete_spans": sum(shown.values()), "request_spans": shown[f"request_{key}"],
                      "events": dict(sorted(shown.items()))}
    with (output / "events.json").open("x") as stream:
        json.dump(found, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--calls", type=int, default=15)
    args = parser.parse_args()
    run(args.fixture, args.output, args.calls)
