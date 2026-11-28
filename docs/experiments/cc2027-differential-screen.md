# CC-PART-09 | Differential profiling under a fixed compilation budget

A native profile ranks fusions by current duration. We test whether comparing profiles before and after disabling CPU task assignment gives a better order in which to perform scoped caps. With the same input and optimization pipeline, a candidate whose median recorded span increases after the pass is disabled may benefit from its native task assignment. As an ablation, the screen can filter out candidates whose optimized LLVM function stays unchanged in the whole-pass audit. Candidates without spans in both versions use native span as a fallback. A candidate's global span change can include interactions with other fusions, so the screen only proposes which local counterfactual to build next.

The two primary methods rank by native span or by the difference in median inclusive span across 20 calls per variant. Fix descending differences as the ranking rule, followed by descending native span and the existing task-count ordering as tie breaks. Candidates observed in both traces come first, even if the difference is negative. The filtered method uses the same order but admits only fusions with a changed optimized function under the global toggle. The filter uses the whole-pass audit. The reference uses no filtering and caps every natively partitioned entry fusion.

Budget includes all builds after the shared native compilation. At a budget of three, native span, task count and output bytes can each spend three scoped builds. A differential method spends one build on the whole-pass toggle and up to two scoped builds. Fixed secondary budgets are two and five. Report the fraction of the largest resolved positive slowdown recovered, the number of exact hits, the number of candidate caps with matching code or insufficient timing evidence, and measured median build time plus capture and export time. Report cohorts with no resolved positive slowdown separately. A positive slowdown resolves if its code changes, its paired median exceeds the same-executable alias floor, and at least four of five process differences are positive. We retain the original full-sweep timing and audit protocol.

The fresh panel runs BERT-Tiny with 128 tokens and feed-forward counts, SqueezeNet 1.1 with a two-image batch from fixture indices 5 and 6, MobileNetV2 with only standard logits on fixture index 5, and RegNetX-400MF with only standard logits on its fixed reference input. The BERT configuration has appeared in the targeted comparison. Its full-sweep ranking is new. Run all four on AMD and Intel. Fix this panel and the comparison rules before reading its timing results. The earlier two-host shape and model transfer panels are retrospective evidence. The follow-ups use resident pretrained parameters and do not include data loading.

After freezing the comparison, test whether the workflow produces usable recommendations without any scoped sweep as input. Run a new profile pair on both hosts for BERT-Tiny FFN 128 and MobileNetV2 logits, representing the auxiliary and standard inference interfaces. Generate and save the three-build prefixes first. Time only the union of the two proposed prefixes and the standard controls in five fresh processes. Compare resolved scoped effects within this measured union and note any shared recommendation. The confirmation uses a different four-core mask on each host.

## Complete two-host results, November 28, 2026

The first retrieval covered six fresh cohorts and three confirmations. That snapshot reported 81.3% versus 66.7% mean recovery at three builds. The recovered AMD evidence completes the originally specified panel. No workloads or thresholds changed. The manifest now contains eight fresh cohorts (300 candidate/host pairs) and four confirmations.

| Three-build ordering | Mean recovery | Exact hits | Median measured cost |
| --- | ---: | ---: | ---: |
| Task count | 50.4% | 1/8 | 0.92 s |
| Output bytes | 56.2% | 3/8 | 0.93 s |
| Native profile | 62.5% | 5/8 | 1.43 s |
| Differential profile | 86.0% | 6/8 | 1.83 s |

Differential profiling improves the two RegNetX logits cohorts and ties the other six. It recovers 100% on AMD and 88.0% on Intel, where both native prefixes find no resolved cap. Both methods miss the Intel MobileNetV2 logits winner. At two builds, differential and native recovery are 61.0% and 62.5%. At five they are 86.0% and 75.0%. Median measured costs include builds and capture/export. The whole-pass toggle consumes one comparison build. Execution for repeated timing, audit dump generation and analysis are excluded.

On the 12 earlier request-shape and vision architecture cohorts, mean recovery is 68.7% for native and 90.6% for differential profiling, with exact first-sweep winners in eight and ten cohorts. These retrospective cohorts include noisy MobileNetV2 batch-four winners that do not replicate.

The optimized-function filter excludes no resolved candidate in the verified fresh and retrospective panels. At three builds it avoids two code-identical caps in the fresh panel and five in the retrospective panel without changing recovery. The filter uses the whole-pass LLVM audit. Its reported cost excludes that audit.

Both independent BERT profiles recommend the window reduction on AMD (0.494 ms) and Intel (0.629 ms). On AMD MobileNetV2 logits, both recommend the transpose (1.318 ms, floor 0.287 ms). On Intel MobileNetV2 logits, only the differential prefix resolves a contrast, `broadcast_clamp_fusion.9` (2.447 ms, floor 1.499 ms). These results describe the measured union of the prefixes. The full sweep is a separate experiment.

Fresh, retrospective, and confirmation reports matched byte for byte on replay from separately extracted archives. The CC supplement records the workload inventory, timing rules, detailed tables and replay commands.

[Fresh](../../results/cc2027/partition/screen-fresh.json) · [Retrospective](../../results/cc2027/partition/screen-retrospective.json) · [Confirmation](../../results/cc2027/partition/screen-confirmation.json) · [Availability](../../results/cc2027/partition/screen-availability.json)

Post-hoc baseline: exact enumeration by maximum rank gives uniform random expected recovery of 13.3%, 19.2%, and 29.7% at budgets two, three and five on the eight fresh cohorts. Each prefix is a uniformly drawn subset of natively partitioned entry fusions. Unresolved caps contribute zero when the reference resolves. This comparison uses the recorded full sweeps and does not estimate additional runtime costs. [Calculation](../../paper/cc2027_random_baseline.py) · [Reported values](../../results/cc2027/partition/screen-uniform.json)
