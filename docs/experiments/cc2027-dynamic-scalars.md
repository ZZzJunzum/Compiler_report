# CC-PART-23 | Dynamic preset-scalar policy

Frozen before execution, 2026-11-29. Reviewer objection: closing over all Python
preset scalars may specialize away work or alter candidate selection. The
main NPBench census reports that policy, not arbitrary runtime inputs.

Compare four S-preset algorithms on the original patched 0.9.0.1 Intel CPU
runtime: Mandelbrot1, Mandelbrot2, Nbody and a no-policy-change softmax control.
Use unchanged upstream kernels and initializers at pinned NPBench revision
f2d7f27d87ba4881991e62c18a607aa6ba52b260. Add these runtime arguments:
- Mandelbrot1/2: xmin, xmax, ymin, ymax, horizon.
- Nbody: dt, G, softening; keep sizes and loop counts static.
- Softmax: no added scalar, to verify the wrapper control.

These arguments are not declared static by the upstream JAX entry points.
Preserve initial values and reference tolerance. The four algorithms were
chosen for scalar-input semantics before observing this panel's timings.
They are a policy ablation, not four new algorithms or a second public suite.

Run both policies afresh on four fixed Intel physical cores, CPU only. For
each of eight cells: record input/source hashes, scalar policy, StableHLO,
reference errors, entry candidates and compile time. If candidates exist,
run the complete scope audit, five-process timing and native/global profiles
with the original diagnostic protocol. Preserve numerical or scope failures
as outcomes. No-target cells are completed coverage outcomes and need no
inapplicable scoped timing. Never loosen the audit for this panel.
