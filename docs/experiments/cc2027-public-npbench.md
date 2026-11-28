# CC-PART-16 | Independent public numerical workloads

Freeze NPBench revision f2d7f27d87ba4881991e62c18a607aa6ba52b260 from
https://github.com/spcl/npbench, BSD 3-Clause. The panel uses the upstream S
preset and unchanged upstream JAX and NumPy kernels for 16 named workloads:
softmax, compute, arc_distance, go_fast, atax, bicg, mvt, gesummv, gemm, k2mm,
k3mm, doitgen, hdiff, covariance, correlation, and jacobi_2d. These span
learning, dense linear algebra, reductions, pointwise operations and stencils.
This is a declared subset of NPBench, not a full-suite score.

Preserve initialized dtypes with JAX x64 enabled. Scalar shape parameters are
static; input arrays and initialized scalar coefficients remain runtime
arguments. Run each upstream NumPy reference on copies of its initialized
inputs. For in-place references use declared output_args. The upstream
doitgen NumPy kernel mutates A while its JSON output_args is empty; explicitly
record A as its reference output. No kernel implementation is rewritten.

First validate every case and record its native HLO, input and source hashes,
parameters, dtype and natively partitioned entry fusion candidates on each
host. Compilation or reference failures are retained and investigated. A
validated case without a partitioned entry fusion is outside this diagnostic's
intervention contract and remains in coverage counts. It must not be counted
as a successful diagnosis or a missed experiment.

For every validated case with eligible fusions, use the existing full-sweep
protocol: native and global profiles (20 calls), a separate compiler audit,
five fresh processes, 10 warm-ups, and 36 shuffled synchronized timing rounds.
Apply the same code-change, alias-floor and four-of-five sign criteria.
Report eligible/total workloads and all no-reference outcomes. Keep the
public panel distinct from the earlier model panels; compare all four
rankings at a three-build budget. Record original NumPy agreement before
considering the timing evidence.
