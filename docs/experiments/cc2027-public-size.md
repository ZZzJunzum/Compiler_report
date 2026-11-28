# CC-PART-17 | Public workload size transfer

Run the unmodified NPBench M preset for softmax, hdiff, covariance and
correlation on both CPUs. The four workloads were chosen to test reductions,
a stencil, and reductions feeding linear algebra, all with multiple data
sizes available upstream. This is a fixed follow-up, chosen after inspecting
the S panel and before reading M timings. It is not an independent random
sample of workloads.

Preserve the upstream dtypes and initialization. Reuse CC-PART-16's NumPy
validation, entry-fusion eligibility, separate code audit, 20-call profiles,
five processes, 10 warm-ups and 36 shuffled timing rounds. Report every
no-target, scope-failure and no-resolved-effect result. S and M results must
remain separate. Compare recovery under equal three-build budgets, and
report the local effects and timing floors rather than only relative ranks.
