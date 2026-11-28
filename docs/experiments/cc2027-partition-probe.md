# CC2027 partition attribution experiment

CC-PART-01 tests whether disabling the XLA CPU task-assignment pass identifies the effect of changing one fusion. The comparison uses native compilation, a cap of one task on the selected fusion, and the named pass disabled for the entire module. All three use the same StableHLO. Selection takes optimized native HLO and requires a unique entry fusion containing a reduction on the backward slice of auxiliary outputs and outside the backward slice of the primary output. The intervention uses the existing XLA patch. The dry compilation and targeting are diagnostic setup outside the timed requests.

The panel uses two floating-point reductions. One returns per-row sums and sums of squares, and the other returns the maximum absolute value per row. Each follows the same per-column affine producer. Cross three observer sizes (4×160, 288×160, and 1536×1024) with a separately sized pointwise primary readout (4×128 or 1536×1024). The two readouts hold the auxiliary computation fixed. The main readout and auxiliary reduction use independent inputs. This isolates other affected work in one module. Earlier BERT and ResNet audits supply examples with model dependencies. Timing uses one and four physical cores on each of the school AMD and company Intel machines, five fresh processes per condition, eight warmup rounds and 32 timed rounds. Rounds interleave the schedules and three aliases of the native executable. The floor is an empirical 95th percentile of the six absolute median paired differences among native and its aliases. A sign reversal is counted when both differences from native exceed that floor and point in opposite directions. Differences are descriptive.

The primary validation checks matched StableHLO, no scheduled partition annotation change outside the selected entry fusion under the scoped intervention, suppression of all compiled partitions with the pass disabled, and output comparisons against NumPy references. Selected conditions have separate LLVM, object and buffer report audits. The numerical contract is FP32 shape and dtype with absolute tolerance 2e-4 and relative tolerance 3e-5 against an independent reference, using float64 auxiliary accumulation. The main reference uses FP32.

CC-PART-02 attributes observed whole-pass changes to individual kernels. After looking at the AMD panel, we selected maxabs-large with both readouts and moments-medium with the heavy readout. On four other physical cores per host, cap each natively partitioned entry fusion independently and compare with native and whole-pass disabling. These cases are targeted follow-ups. They share the generators of the first panel. The follow-up uses five new processes per case and the same timing protocol. Code attachment and numerical checks run on every candidate.

| Host | CC-PART-01 one core / four cores | CC-PART-02 four cores | Raw sessions |
|---|---|---|---|
| School AMD Threadripper PRO 9975WX | 20 / 20–23 | 24–27 | `/mnt/ssd/fangerqi/compiler_report/reproduction/cc-20261124-school-v1`, `cc-20261124-school-localize` |
| Company Intel Xeon Gold 6426Y | 24 / 24–27 | 28–31 | `/mnt/data2/fangerqi/compiler_report/reproduction/cc-20261124-company-v1`, `cc-20261124-company-localize` |

The hosts used JAX 0.9.0.1 and the same patched jaxlib binary (SHA-256 `d8c7e49ee4146c8dc842112f0aa15a9d570bb73bf511500f0644d1d5f8603e21`) at XLA revision `bb760b047bdbfeff962f0366ad5cc782c98657e0`. Input seeds are 71103–71107. Timing order seeds begin at 91281 and 65321 in the two cohorts. The archive retains per-process affinities for the first cohort, StableHLO fingerprints, lowered HLO, independent reference checks, timing arrays, and separate LLVM and object dumps. The target-selection guard refused three compiled cases with no unique eligible target (shared reduction, two candidates, and no reduction).

The initial panel completed all 240 timing processes and 48 separate artifact audits. The follow-up completed all 30 timing processes. All reference comparisons passed. At one core the pass already produced no partition annotations, and all object and optimized function changes were empty. Minor timing differences sometimes exceeded the descriptive alias floor even when the emitted code was identical. These cases establish a limitation of the floor.

At four cores, each host had four cases in which the targeted fusion received four tasks natively. Scoped suppression changed just its optimized LLVM function and object. In the other eight cases the scoped intervention preserved all captured optimized functions and objects. The whole-pass contrast differed from the scoped contrast beyond the alias floor in eight cases per host. On each host, seven of these eight also changed other optimized functions. No condition met the directional reversal criterion.

For maxabs-large-heavy the terminal reduction already ran as one task. Its scoped effect was −0.81 µs on AMD and −1.51 µs on Intel, both within their floors (63.11 and 43.50 µs). Disabling the pass increased latency by 2,769.24 µs and 4,517.61 µs, respectively. Its additional changes were in the primary pointwise kernel, an auxiliary affine/absolute-value fusion, and an auxiliary reduce-window. In the fresh follow-up, serializing the reduce-window alone added 2,863.54 µs and 3,744.65 µs, against 2,982.23 µs and 4,344.98 µs for disabling the pass on the same collections. These effects use medians of paired differences and are not assumed to be additive.

In moments-medium-heavy, capping the primary kernel alone added 57.23 µs on AMD and 206.21 µs on Intel in the targeted follow-up. Capping the reduction added 12.92 µs and 3.98 µs, respectively. The latter fell within the 28.67 µs repeatability floor. The independent heavy readout creates collateral work in the same module while preserving the auxiliary computation. This demonstrates attribution under a controlled mechanism, and it does not estimate its prevalence in general model graphs.

Run the verifier at the repository root after fetching the raw archives under `reproduction/cc2027`.

```bash
python -m fusionscope.cc2027.partition_report \
  reproduction/cc2027/cc-20261124-school-v1 \
  reproduction/cc2027/cc-20261124-school-localize
python -m fusionscope.cc2027.partition_report \
  reproduction/cc2027/cc-20261124-company-v1 \
  reproduction/cc2027/cc-20261124-company-localize
```

[School summary](../../results/cc2027/partition/school-audit.json) · [Company summary](../../results/cc2027/partition/company-audit.json)

## Complete model replication

CC-PART-03 tests automatic discovery and the same three interventions on complete requests. It covers BERT-Tiny with two FFN counts or eight attention counts at each of 16, 64, and 128 tokens, and ResNet-18 with two counts at batch one. Each BERT fixture contains four examples. Both sessions use company Intel, five fresh processes per configuration, 12 warm-up rounds, and 64 timed rounds per process. They use cores 24–27 and 28–31 respectively. The raw sessions are `/mnt/data2/fangerqi/compiler_report/reproduction/cc-20261125-company-model-v1` and `cc-20261125-company-model-repeat`. The archived environment records identify the binary and affinity. The replay keeps fixture SHA-256, StableHLO, optimized HLO and the compiler audit for each configuration. Predictions match the framework references within 3e-4 absolute and relative tolerance. Integer statistics match counts from exported diagnostic activations exactly.

All 70 timing processes and 14 artifact audits completed. The selector found one eligible fusion in each configuration and both sessions. Five configurations had two tasks. Capping changed only the selected LLVM function and its object in each of these configurations. Both 16-token configurations had one task and byte-identical scoped code. Measured BERT FFN 16-token differences still exceeded the timing floor in both sessions with unchanged code. This control prevents interpretation of the alias floor alone as evidence of a compiler effect.

The whole-pass minus scoped difference exceeded the timing floor in all 14 configuration/session pairs. The median paired difference ranged from 43.70 µs to 1,611.46 µs across them. It was 1,611.46 µs and 1,521.23 µs in the two ResNet sessions. Median native probe compilation spanned 156.51–248.65 ms, HLO selection 5.12–12.49 ms, and scoped compilation 163.28–245.39 ms. Selection is timed after extracting HLO text. The reported components exclude validation and artifact dumps. The two model sessions change physical cores, and the synthetic evaluation supplies the AMD versus Intel replication. School SSH required credentials for the new cohort. The older AMD full-model artifact checks were already archived independently.

[First core set](../../results/cc2027/partition/company-model.json) · [Second core set](../../results/cc2027/partition/company-model-repeat.json)

The anonymous ZIP reconstructs both model summaries and the earlier CPU panel and localization summaries. The full model timing replay requires the pinned input fixtures separately. The ZIP contains model code, fixture digests, recorded HLO and raw timings. Earlier frozen policy results remain in the [CPU holdout report](ispass2027-partition.md).

A clean extraction on the company host also recompiled the medium Moments and 64-token BERT FFN smoke cases using the patched compiler and existing pinned fixtures. It reproduced the three selector refusals. This checks executable reproduction in addition to offline reconstruction.

## Audit of the pre-assignment HLO and allocation footprint

An offline follow-up checks the bytes of the native and scoped HLO dumps immediately before CPU task assignment. All 24 pairs per synthetic host and all seven pairs per Intel model cohort match. The anonymous archive also preserves the pairs with normalized source paths. The same replay recomputes selector coverage for SqueezeNet 1.1 and MobileNetV2 on both hosts from the archived native HLO.

For three representative cases, the buffer-assignment reports record identical total and temporary allocation sizes across all variants. The temporary count also matches the executable's reported size. No explicit scheduled entry copy appears in the audited HLO. This does not measure runtime memory traffic. [Assignment and coverage replay](../../results/cc2027/partition/assignment-evidence.json) · [Allocation replay](../../results/cc2027/partition/allocation-audit.json)

November 28 follow-up: the archived 16-token BERT attention control has 17,939,596 total and 426,048 temporary bytes for each mode, with zero explicit entry copies. The temporary count agrees with executable analysis. All four runtime-traced requests now have a static allocation check. The fourth row comes from reanalysis of stored compiler output.
