# CC-PART-04 | Conditional task-assignment effects

Protocol recorded before timing on 2026-11-25. CC-PART-02 measured individual changes and the whole-pass change, but did not test additivity. Here we test whether the change from serializing fusion A depends on whether fusion B is already serial.

Use the three archived four-core configurations below. Each has exactly two natively partitioned entry fusions. The Moments cases have an independent primary fusion and an auxiliary reduction. MaxAbs has an auxiliary producer and a window reduction on the same dependency chain. The three cases were selected by this structural criterion from the preceding panel. In the two Moments cases, A is the auxiliary fusion. In MaxAbs, A is the producer. B is the other partitioned fusion.

For each process, measure the same StableHLO with native assignment, A capped at one, B capped at one, and both serial. The existing pass toggle may represent the last cell only if it produces precisely the expected annotations and the compiled function and object audit confirms exactly the expected changed kernels. The original code is used for all unaffected kernels. Verify the expected output shapes, dtypes, and numerical values. The interaction is T(both) - T(A only) - T(B only) + T(native), using the median of each lane within process. A positive sign implies that jointly serializing both costs more than the sum of the individual changes. A negative sign implies the reverse. A nonzero interaction identifies dependence under this compilation experiment. It does not by itself attribute the cause to a particular hardware resource.

Run nine fresh processes in each of two four-core configurations on the Intel company host (cores 24–27 and 28–31). Try matched school replication if access allows. Use 12 warm-ups and 48 measured rounds, four identical native lanes, and seeds 71203–71211. Shuffle lanes each round. Estimate the noise floor with all three pairings of four identical-native lane medians into a difference of differences, taking the largest absolute median across processes. Treat a sign as replicated only if it beats this floor in both cohorts and at least seven of nine processes have that sign in each cohort. Also report the signed effects, all individual differences, and inconclusive outcomes.

## Results

All 54 timing processes and six separate code audits completed on the company Intel Xeon Gold 6426Y. Both cohorts used the same patched XLA binary as CC-PART-03. School-server SSH returned an authentication failure, so the two new cohorts use distinct core sets on the same Intel host. The raw sessions are below the project directory at the company lab.

| Condition | Cores 24–27 interaction / floor / same sign | Cores 28–31 interaction / floor / same sign |
|---|---:|---:|
| Medium Moments, heavy readout | −18.60 µs / 3.29 µs / 7 of 9 | −9.04 µs / 6.03 µs / 6 of 9 |
| Large Moments, heavy readout | −10.10 µs / 6.66 µs / 6 of 9 | −15.53 µs / 10.52 µs / 6 of 9 |
| Large MaxAbs, light readout | +69.08 µs / 69.72 µs / 7 of 9 | +50.78 µs / 24.69 µs / 7 of 9 |

Medium Moments satisfied the rule on the first core set. Large MaxAbs satisfied it on the second only. None satisfied the rule in both cohorts. These data leave the runtime additivity question unresolved under the stated replication rule.

A follow-up check of the six saved compiler audits compares the actual optimized LLVM definitions and object bytes across all four cells. For each artifact, take the native bytes if both single caps leave it unchanged, or the bytes emitted by the single cap that changes it. In each audit this construction gives exactly the per-function and per-object bytes emitted by the two-serial variant. Scope is limited to the recorded optimized functions and objects. The reported latency interactions are measured separately.

Run the reconstruction from the repository root. The archived server timing summaries omit the post-run code composition field. The local reconstruction reproduces the timing fields and adds the byte-composition result.

~~~bash
python -m fusionscope.cc2027.fusion_interaction --out reproduction/cc2027/cc-20261125-factorial-a
python -m fusionscope.cc2027.fusion_interaction --out reproduction/cc2027/cc-20261125-factorial-b
~~~

[Core set A summary](../../results/cc2027/partition/interaction-a.json) · [Core set B summary](../../results/cc2027/partition/interaction-b.json)

A third cohort on the school AMD host repeats the protocol on four physical cores. All 27 timing processes and three artifact audits passed. The compound compiler output still matches the composition of the two single-cap versions for all three cases. The median interactions, repeatability floors, and same-sign counts are −2.24/0.53 µs (8/9) for medium Moments, −4.77/2.25 µs (7/9) for large Moments, and −2.09/28.45 µs (5/9) for large MaxAbs. The first two exceed their AMD floors. The tests establish a setting in which neither single-fusion effect transfers exactly to the other assignment background. They leave the size and reproducibility of the interaction across CPUs unresolved. [AMD follow-up](../../results/cc2027/partition/interaction-amd.json)
