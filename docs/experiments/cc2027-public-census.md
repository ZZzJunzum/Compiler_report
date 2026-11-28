# CC-PART-19 | Complete native-JAX NPBench coverage inventory

The original 16-workload S panel cannot establish unbiased coverage of all
native-JAX NPBench workloads. At the pinned revision, 53 benchmark metadata
files have the corresponding upstream JAX implementation. Freeze the other
37, without consulting their timings. The runner checks this exact set
against the source tree before starting.

Use each unmodified S preset, initializer, JAX kernel and NumPy reference.
Run cases in separate CPU processes, at nice 12 and on the existing four-core
mask. A prespecified 180-second per-case limit bounds reference plus native
compilation; exceeding it is an incomplete test, not a numerical failure or
no-target result. Preserve logs and investigate failed/incomplete cases.
Record the same source hashes, input digest, dtypes, parameters, numerical
agreement, native HLO and eligible entry fusions as CC-PART-16. A recorded
upstream API incompatibility is distinct from a numerical mismatch.

This stage is a coverage inventory, not a performance comparison. Successful
cases with eligible fusions enter a separately recorded full-sweep queue;
none count as diagnosed before code audits and five-process timing complete.
Keep these 37 follow-up workloads separate from the initial frozen 16 in
reported ranking scores. The initial panel and this inventory together
cover all 53 native-JAX metadata entries, not other backend-only NPBench
implementations. Do not call its embedded PolyBench kernels another suite.

Queue after CC-PART-17 and CC-PART-18 on each host to avoid disturbing
the paired timing experiments.

## Adapter correction event, 2026-11-29

The first Intel attempt validates 29/37 entries and records eight failures.
Source inspection identifies interface mismatches: gemver returns A,x,w
rather than metadata order A,w,x; trisolv mutates x rather than metadata b;
FDTD also returns the unchanged fictitious boundary input; scattering mutates
Sigma despite an empty output list. Mandelbrot has no initializer and uses
only the declared scalar parameters. Vadv returns three scratch arrays and
the declared utens_stage observable; retain all four runtime outputs and
validate index 3 against NumPy (scratch storage includes undefined values).
These are explicit harness mapping corrections, not numerical-kernel edits.
Initial records remain in initial-attempts. Rerun the eight cases, including
ADI's as-yet unexplained numerical mismatch, and retain any remaining failure
without relaxing tolerances. No performance measurement uses the failed
initial attempts.

## Intel inventory completed, 2026-11-29

After preserving and correcting the interface failures, 36/37 added entries
pass NumPy checks. Eleven have 44 partitioned entry-fusion candidates; 25 have
none. ADI still fails the declared tolerance (340/10,000 elements, maximum
violating difference 21.04644823), so no performance result is accepted for
it. Its source, parameters and input digest are retained. The complete
37-entry coverage archive is local and checked against all per-case records.

The 11 applicable workloads have entered full code-audit and five-process
sweeps. Progress files are under reproduction/cc-public-census on Intel.
Do not count this as 11 completed diagnostic cohorts until every report or
explicit scope failure is replayed. Current paper counts the census as
coverage only and keeps its timing results separate from the frozen S panel.

## MLP input-repeat correction event

The MLP full-sweep summarizer rejected all five timing processes because
input digests differed from the audit. Inspection found the upstream
initializer uses default_rng(42) for parameters but unseeded np.random.rand
for the input. The harness now seeds only that legacy initializer call with
23717, then restores the caller RNG state; source kernels remain unchanged.
The unseeded inventory, profile, audit and five timing processes are retained
under unseeded-mlp. Rebuild the inventory and repeat the entire MLP cohort.
Do not relax the cross-process input-digest check or reuse its invalid timings.

## Completed diagnosis and numerical follow-up

After the MLP input fix, ten additional workloads complete 29 audited caps
and 50 timing processes. Stockham FFT fails native-repeat scope stability;
its 15 candidates are not assigned latency effects. Three of ten measured
workloads have a resolved positive reference (azimint_hist, cholesky2,
gemver); the other seven remain unresolved. Native and differential rankings
both recover 100% at three builds for all three scoreable requests. Output
bytes recovers zero for azimint_hist. Full archive replays byte for byte
locally as results/cc2027/partition/public-npbench-extended-intel.json.

An exploratory post-failure ADI check compares JAX against NumPy FP64 and
NumPy with extended-precision input arrays, retaining the original source.
JAX/NumPy relative L2 error is 1.4683e-13 despite 340 failed elementwise
comparisons. NumPy FP64 versus extended arithmetic differs by relative L2
1.0356e-13 and itself fails the elementwise criterion in 387 cells. This does
not establish a compiler defect. The strict criterion is not relaxed and
ADI remains excluded from timing. Raw output arrays and source are saved
under adi-numerics; result summary is public-adi-numerics-intel.json. This is
an exploratory precision analysis, not an additional prespecified workload.

## Static-argument scope clarification

The adapter specializes all scalar preset parameters, including physical and
region constants, while initialized NumPy arrays/scalars remain dynamic.
Mandelbrot has only scalar preset inputs, hence no dynamic array argument.
The original protocol's reference to shape parameters was incomplete for
these extended workloads. This is a disclosure of the existing execution
policy, not a rerun or an unspecialized-front-end speed claim. A future
static-versus-dynamic parameter ablation must be a separate cohort.
