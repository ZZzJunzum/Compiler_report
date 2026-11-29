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
- COMPLETE — CC-PART-16: all 32 S-preset native compilations/reference checks
  passed. Each host has 10 eligible workloads / 22 candidates. GoFast fails
  native-repeat scope stability on both hosts, with the failed evidence kept.
  The remaining 18 host/workload sweeps cover 42 candidate/host pairs and 90
  timing processes. Both anonymous archives replay locally byte for byte.
- PARTIAL — CC-PART-17: all four Intel M configurations completed (17 cap
  audits, 20 timing processes), archived and replayed. School SSH is still
  unresponsive, so AMD completion remains unverified.
- PARTIAL — CC-PART-18: Intel 48 native builds completed and replayed. GoFast
  changes in 8/9 baseline comparisons; all three controls are stable (0/27).
  School replication awaits reconnection.
- PARTIAL — CC-PART-19: Intel's full 37-entry follow-up is now complete and
  replayed. 36 validate; 25 have no entry target; ten complete sweeps cover
  29 caps and 50 timing processes; Stockham FFT fails native-repeat scope.
  ADI remains outside timing due to strict numerical validation. A seeded
  MLP rerun replaced the preserved invalid, input-varying comparison.
  All eleven applicable cases now have a verified measured or scope-failure
  outcome. School replication remains pending access.
- COMPLETE THIS CYCLE — Main and appendix public evidence tables, two
  finished evidence figures, compact main results and full appendix matrices.
  Main text is ten pages; references and the expanded appendix follow.
- PARTIAL — CC-PART-20: 20 fixed inputs (10 natural/dimmed pairs), three
  rewrite interfaces and five processes. Company Intel completed all 15 processes and the archive replays exactly.
  Both ShuffleNet interfaces resolve all 20 input variants; EfficientNet
  resolves five, with 15 unresolved.
  Lifetime estimates include measured compilation and packing costs and remain
  accounting, not independently timed cold-start trials.
- IN PROGRESS — CC-PART-21: JAX 0.8.2 / pinned XLA 913ae2e source hashes verified;
  the existing cap patch applies unchanged. Private hermetic build started after
  multi-input timing completed, then both compiler versions run
  the 12-reduction panel. Stock-version graphs are not causal replication.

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

## Reviewer audit after CC-PART-16
- "Did you choose favorable public kernels?" The initial 16 are explicitly a
  subset. CC-PART-19 freezes the remaining 37 native-JAX entries without timing
  selection; correct/eligible/failure denominators remain separate.
- "Does differential ranking improve across external benchmarks?" Not in S:
  native and differential both recover 100% at three builds in the 16 scoreable
  cohorts; at two builds native is stronger. This qualifies the paper's claim.
- "Are most rankings trivial?" Four of nine measured algorithms have one
  candidate; six have at most two. Do not use their ties to claim ranking power.
- "Does compilation itself move code?" GoFast fails two native-repeat audits.
  CC-PART-18 separates repeat variability from a scheduling intervention.
- "Do effects persist with larger upstream presets?" CC-PART-17 is in progress;
  the four M configurations are scale follow-ups, not four new algorithms.
- "Is a second suite actually independent?" NPBench's PolyBench subset is not.
  Prioritize the complete native-JAX inventory before adding a translated suite.

## Reviewer audit after scale and stability follow-ups
- Larger sizes still do not establish general differential superiority:
  Intel M has four more ties. Keep this negative result in the main text.
- Native-rebuild variation is reproducible in GoFast but not in three
  controls. The scope audit is an acceptance condition, not an optimization.
- The full 53-entry census currently has only one host. Complete AMD when
  access is restored. Its coverage results are not 53 diagnosed workloads.
- ADI is not ready for timing: input/reference stability and numerical
  sensitivity need diagnosis without tolerance relaxation.
- Full sweep queue contains expensive original S workloads (azimint and
  Stockham); let them complete, do not reduce sizes or rounds retrospectively.

## Reviewer audit after the complete Intel public follow-up
- Coverage is now an enumerated 53-workload native-JAX census on Intel,
  not a claim about every NPBench backend. 52 pass correctness; 21 expose
  candidate fusions; 31 valid entries have no such target. ADI has no accepted
  applicability/timing result. AMD only has the original 16-entry panel.
- The new ten valid sweeps produce three scoreable positive references and
  seven unresolved ones. Both profiles recover 100% at three builds in all
  three. Broader ranking superiority remains unsupported.
- Stockham FFT adds another native-repeat code instability case. Before
  extending the intervention to nested computations, quantify repeat
  stability and preserve the strict per-compilation contract.
- MLP's upstream unseeded input was caught by cross-process digests; all
  invalid first comparisons were retained and the entire cohort rerun with
  a declared initializer seed. Do not present a repaired adapter as untouched
  evaluation metadata even though the kernels are unmodified.
- ADI's strict elementwise mismatch coexists with 1.47e-13 normwise error;
  extended-precision NumPy also differs elementwise. This is a numerical
  sensitivity boundary, not established compiler incorrectness.
- Next material experiment remains a second patched XLA release. The pinned
  old stock release is useful structural evidence but no causal replication.
  Retrieved JAX 0.4.38 pins XLA 20a482597b7dd3067b26ca382b88084ee5a21cf7.
  Company has clang 14; a compatible project-local toolchain is required.
- Source-rewrite evidence still covers one fixed request input per model.
  Test multiple input instances and request lifetimes before broad deployment
  claims. Preserve EfficientNet's unresolved result and all noisy controls.

- Additional reviewer gap: the public harness specializes scalar preset
  constants, including the scalar-only Mandelbrot requests. This policy is
  now explicit. Test dynamic physical/region parameters separately before
  making any frontend-general performance claim.

## Reviewer audit after multi-input rewrite transfer
- The fixed-image objection is reduced: 20 preselected input variants across
  ten identities repeat the ShuffleNet gain on Intel. The paired/dimmed
  images are not independent scenes and the shape/batch remains fixed.
- EfficientNet resolves only 5/20 gains. Its other 15 are unresolved; do not
  infer a universal packing win or call unresolved effects zeros.
- Same-source rebuilt programs give material setup and execution differences.
  Report lifetime accounting beside that control, not as observed cold-start
  savings. A direct cold-start service study is still distinct future work.
- CC-PART-22 records a source hypothesis: unordered parameter collection in
  ComputationKernelEmitter may explain kernel argument permutations. The
  candidate deterministic-order patch applies but is unbuilt/unvalidated;
  no paper claim about fixing native variability is warranted yet.

## Figure and verifier audit, 2026-11-29
- Completed the teaser and benchmark-construction figures from measured
  evidence and pinned inventory counts; neither is a result placeholder.
- Verified both pinned emitter files byte-identical. The source-pattern audit
  records exact line numbers and archive hashes; it supports a hypothesis,
  not a claim that a patch is proven to fix native variability.
- Strengthened cross-version replay to reconstruct target selection and
  off-target HLO invariants and check input hashes/output-check coverage.
  An archived original cohort passes and a deliberately altered input hash
  fails. Earlier stability archives still reproduce exactly.
- Cross-version reduction timing and the five-workload native-stability
  extension are queued in sequence behind the active compiler build. The
  latter adds Stockham FFT without changing CC-PART-18's frozen four controls.

- Cross-version preflight now requires the patch-specific absent-fusion
  rejection and records loaded binary hashes. The replay was checked against
  all 12 historical Intel controls and 60 timing processes. Confirm wheel
  metadata/dependency compatibility at installation; build.py defaults to a
  selfbuilt snapshot suffix, so package installation is still unverified.
