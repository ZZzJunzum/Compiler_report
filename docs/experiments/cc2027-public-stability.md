# CC-PART-18 | Native compilation stability

Question: does the GoFast native-repeat failure recur under identical
StableHLO, and do loop, reduction and reduction-plus-dot controls show it?
This is a follow-up motivated by CC-PART-16, not a prespecified original
benchmark or a timing study.

Freeze four S-preset workloads: GoFast, Jacobi-2D, softmax, covariance. Use
the same NPBench revision and unmodified source as CC-PART-16. Each host
uses three fresh processes; each process builds native four times after
clearing JAX caches. Disable persistent compilation caching. Preserve
every input StableHLO, optimized HLO, LLVM function, object file, allocation
report and numerical check. Use four physical cores and no GPU. Run only
after the corresponding host's CC-PART-17 timing jobs finish.

Require byte-identical input StableHLO within each process. Compare the
three later builds against the first for optimized functions and object
bytes. Report all nine within-process comparisons per case and host, and
the three separate processes. These comparisons share a baseline and are
not nine independent samples. Matching outputs do not make differing code
acceptable for a scoped attribution claim. Do not infer a timing effect or
compiler defect from code variation alone.

Replay: `python -m fusionscope.cc2027.public_stability <evidence-root>`.
Raw results and effective configuration are retained below the existing
personal compiler project directory on each host.

## Intel completed and replayed, 2026-11-29

All 48 native builds pass numerical checks and preserve per-process input
StableHLO. GoFast changes LLVM/functions and objects in 3/3, 2/3 and 3/3
first-versus-later comparisons. Jacobi-2D, softmax and covariance change in
0/9 comparisons each. The archive reproduces these results exactly locally:
results/cc2027/partition/public-stability-intel.json. These are three
independent process cohorts per workload, not nine independent builds.
The detected native variability supports retaining the audit refusal; it
is not evidence of a runtime regression or a correctness bug.
