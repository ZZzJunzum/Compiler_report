"""Preflight pinned public workloads without selecting on measured latency."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

from fusionscope.cc2027.diagnostic_budget import rankings, save
from fusionscope.cc2027.npbench_adapter import CASES, LARGE_CASES, EXTENDED_CASES, DYNAMIC_CASES, request
from fusionscope.cc2027.partition_probe import compile_mode


def run(assets, out, cases=CASES):
    import jax
    import numpy as np

    out.mkdir(parents=True, exist_ok=True)
    for case in cases:
        folder = out / case
        if (folder / "record.json").is_file():
            continue
        folder.mkdir(exist_ok=True)
        print(case, flush=True)
        start = perf_counter_ns()
        provenance = {}
        try:
            provenance, inputs, function, expected = request(case, assets)
            native, build_ns, stable = compile_mode(jax, function, inputs, "native")
            actual = jax.device_get(native(*inputs))
            if provenance.get('reference_output_indices') is not None:
                actual = tuple(actual[i] for i in provenance['reference_output_indices'])
            errors = []
            for got, want in zip(actual, expected, strict=True):
                if got.shape != want.shape or got.dtype != want.dtype:
                    raise ValueError(f"Reference type differs: {got.shape}/{got.dtype}, {want.shape}/{want.dtype}")
                if np.issubdtype(want.dtype, np.integer):
                    np.testing.assert_array_equal(got, want)
                else:
                    np.testing.assert_allclose(got, want, rtol=3e-4, atol=3e-4)
                errors.append(float(np.max(np.abs(got - want))))
            hlo = native.as_text()
            (folder / "native.hlo").write_text(hlo)
            (folder / "input.mlir").write_text(stable)
            ordering = rankings(hlo)
            save(folder / "record.json", {**provenance, "status": "validated",
                "eligible": ordering["tasks"], "max_abs_error": errors, "build_ns": build_ns,
                "elapsed_ns": perf_counter_ns() - start})
        except Exception as exc:
            save(folder / "record.json", {**provenance, "case": case, "status": "failed",
                 "exception_type": type(exc).__name__, "reason": str(exc)})
    summary = {case: json.loads((out / case / "record.json").read_text()) for case in cases}
    save(out / "summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--medium", action="store_true")
    p.add_argument("--case", choices=(*CASES, *LARGE_CASES, *EXTENDED_CASES, *DYNAMIC_CASES))
    a = p.parse_args()
    run(a.assets, a.out, (a.case,) if a.case else LARGE_CASES if a.medium else CASES)
