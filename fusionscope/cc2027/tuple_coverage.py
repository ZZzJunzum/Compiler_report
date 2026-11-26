"""Check auxiliary selection for variadic reductions and tuple projections."""
import argparse
import json
from pathlib import Path

from fusionscope.cc2027.partition_probe import compile_mode, reduction_candidates, structure
from fusionscope.hlo import Module, REF


def examples(x, primary):
    import jax
    import jax.numpy as jnp

    def counts(value):
        zero = jnp.float32(0)
        return jax.lax.reduce((value, value * value), (zero, zero),
                              lambda left, right: (left[0] + right[0], left[1] + right[1]), (1,))

    def exclusive(value, main):
        first, second = counts(value)
        return main + 1, first, second

    def shared(value, main):
        first, second = counts(value)
        return first + main, second

    def nested_primary(value, main):
        first, second = counts(value)
        return (first + main, main * main), second

    return {name: (function, (x, primary)) for name, function in (
        ("exclusive", exclusive), ("shared", shared), ("nested-primary", nested_primary),
    )}


def analyze(path):
    hlo = path.read_text()
    mod = Module(hlo)
    ops = mod.comps[mod.entry]
    fusion_names = {op.name for op in ops if op.kind == "fusion" and op.shape.startswith("(")}
    projections = {op.name: REF.findall(op.operands) for op in ops if op.kind == "get-tuple-element"}
    observed = {row["name"]: row["role"] for row in structure(hlo).values() if row["name"] in fusion_names}
    return {"candidates": reduction_candidates(hlo), "tuple_fusions": observed,
            "tuple_projections": {name: parents for name, parents in projections.items()
                                  if fusion_names.intersection(parents)}}


def run(out):
    import jax
    import jax.numpy as jnp

    if jax.default_backend() != "cpu":
        raise ValueError("The tuple coverage check compiles XLA CPU")
    out.mkdir(parents=True)
    result = {}
    for rows in (128, 1536):
        inputs = jnp.ones((rows, 384), dtype=jnp.float32), jnp.ones(rows, dtype=jnp.float32)
        for name, (function, arguments) in examples(*inputs).items():
            executable, _, _ = compile_mode(jax, function, arguments, "native")
            path = out / f"{name}-{rows}.hlo"
            path.write_text(executable.as_text())
            result[path.stem] = analyze(path)
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.replay:
        checked = {path.stem: analyze(path) for path in sorted(args.out.glob("*.hlo"))}
        if len(checked) != 6 or checked != json.loads((args.out / "summary.json").read_text()):
            raise ValueError("Tuple projections or classifications differ")
        print(json.dumps(checked, indent=2))
    else:
        run(args.out)
