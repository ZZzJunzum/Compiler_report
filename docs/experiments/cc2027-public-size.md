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

## Intel completed and replayed, 2026-11-29

All four M presets pass numerical validation, 17 separate candidate audits,
and 20 timed processes. Strongest resolved slowdowns / floors in microseconds:
softmax 36999.866 / 420.124; hdiff 1929.257 / 16.768; covariance 866.858 /
464.653; correlation 1494.073 / 286.080. Covariance and correlation have
four and six candidates, versus three and four at S. Native and differential
recover 100% of the strongest effect for all four at three builds. The
anonymous archive replays byte for byte locally. Results are in
results/cc2027/partition/public-npbench-medium-intel.json.

School AMD was launched but the SSH channel stopped responding before results
were retrieved. Do not mark that part complete or infer its outcomes from
Intel. Current main-text scale results are explicitly Intel-only.
