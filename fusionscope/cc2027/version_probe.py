"""Compile a small fixed structure panel on a specified stock XLA release."""
import argparse
import json
from pathlib import Path

from fusionscope.cc2027.diagnostic_budget import covering_program, request
from fusionscope.cc2027.partition_probe import partition_count, reduction_candidates, structure, test_inputs, program


def run(output, assets):
    import jax
    import jaxlib

    if jax.default_backend() != "cpu":
        raise ValueError("The structural check uses CPU")
    output.mkdir(parents=True)
    workloads = {}
    for case in ("moments-medium-heavy", "maxabs-large-heavy"):
        _, inputs, _ = test_inputs(case, 0)
        workloads[case] = (jax.device_put(inputs), program(case.split("-")[0]))
    if assets is not None:
        for case in ("bert-attention-s128", "resnet18-b1"):
            _, inputs, make, _ = request(case, assets)
            workloads[case] = (inputs, make)
    x = jax.numpy.ones((128, 384))
    y = jax.numpy.ones((128, 640))
    for shape in ("shared", "two", "squares"):
        workloads[shape] = ((x, y), covering_program(shape))
    summary = {}
    for case, (inputs, function) in workloads.items():
        hlo = jax.jit(function).lower(*inputs).compile().as_text()
        (output / f"{case}.hlo").write_text(hlo)
        kernels = structure(hlo)
        summary[case] = {"candidates": {name: partition_count(kernels[name])
                                         for name in reduction_candidates(hlo)},
                         "partitioned_entry_kernels": sum(partition_count(row) > 1
                                                          for row in kernels.values())}
    (output / "summary.json").write_text(json.dumps({"jax": jax.__version__, "jaxlib": jaxlib.__version__,
                                                    "cases": summary}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--assets", type=Path)
    args = parser.parse_args()
    run(args.out, args.assets)
