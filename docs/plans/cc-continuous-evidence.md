# CC evidence iteration plan

Goal: a reproducible, evidence-dense CC paper, with explicit limits and complete
reported panels. Acceptance cannot be guaranteed.

## Iteration cycle
1. Record the reviewer objection, testable claim, and prespecified protocol.
2. Run every applicable cell. Preserve failures and no-target cases.
3. Verify outputs, compiler scope, and paired timing from archived evidence.
4. Report core evidence in the main text and full details in the appendix.
5. Conduct a fresh adversarial review and identify the next material gap.

## Current queue
- IN PROGRESS — CC-PART-16: external NPBench S-preset panel, 16 workloads on two
  hosts. All 32 native compilations and NumPy comparisons passed. Ten workloads
  per host have eligible entry fusions (22 candidates per host); six per host do
  not. Complete all 20 applicable full sweeps before claiming coverage.
- IN PROGRESS — repair float placement and reduce placeholders to teaser and
  benchmark construction; add public workload counts as a distinct inventory.
- NEXT — inspect public-panel no-target cases: distinguish library calls,
  serial fusions, and nested control flow. Scope language must reflect the
  entry-fusion restriction.
- NEXT — examine whether differential ranking adds information when task-count
  and output-byte baselines already select the winner; quantify ties and failure.
- NEXT — sensitivity to workload size using upstream presets, selected before
  timings rather than based on favorable outcomes.
- NEXT — independent compiler-version intervention replication. The current
  stock-version graph study is not a cross-version causal timing experiment.
- NEXT — compare original and packed layout across more request lifetimes and
  input instances; a fixed image and one architecture do not establish broad gains.

## Candidate public suites
NPBench has native JAX implementations and NumPy references and is the current
external suite. Its embedded PolyBench kernels are not a second independent
suite. Further suites require a source-pinned, semantics-preserving JAX route
or a separately stated compiler/backend; do not silently translate workloads
and call them unmodified benchmark results.

## Reviewer audit 2026-11-29 (before public full sweeps)
- The paper's seven model architectures do not imply compiler-general coverage.
- Entry fusion coverage excludes library-internal scheduling and nested loops.
- The ranking advantage is concentrated in RegNetX; wider panels can invalidate
  a broad ranking claim even if the tool remains useful.
- Same-executable aliases do not remove all shared-host or compilation variation.
- The source fix is standard weight prepacking; contribution must be diagnosis
  and verified attribution, not novelty of the packing operation.
- More experiments do not substitute for a clear intervention contract.
