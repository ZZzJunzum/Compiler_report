# CC-PART-22 | Native compilation variability: source hypothesis

Status: source hypothesis and candidate patch only; no fixed-compiler claim.

Prior evidence: CC-PART-18 found GoFast LLVM/object differences in 8/9
native-repeat comparisons on Intel. CC-PART-19 also rejected Stockham FFT
for native-repeat changes. Their numerical outputs passed. Differences in
GoFast move buffers between kernel argument slots.

Inspection of pinned XLA 913ae2e shows ComputationKernelEmitter collects
KernelParameter values in absl::flat_hash_set and copies iteration order
straight into the argument/result vectors used by EmitKernelPrototype.
That iteration order does not define a stable ABI. This is a plausible
mechanism for slot permutations; source inspection alone does not prove
that it accounts for either observed failure on the original newer version.

Candidate stable-computation-parameters.patch orders parameters by allocation
index, slice offset, slice size and shape-with-layout. Both operands and
results are ordered; no scheduling proposal or numeric expression is changed.
The patch applies cleanly to 913ae2e. It has not yet been built or evaluated.

Required validation after CC-PART-21 establishes its unchanged baseline:
1. Reproduce native variability (or record its absence) on GoFast and
   Stockham FFT, retaining Jacobi-2D, softmax and covariance controls.
2. Build the candidate in a separate variant; preserve the baseline wheel,
   environment, source snapshot and all build hashes.
3. Repeat identical StableHLO compilations and exact LLVM/object audits;
   compare all outputs to NumPy, without relaxing the original tolerance.
4. Verify the variant's direct call-kernel argument mapping and rerun full
   scoped diagnosis only if native stability passes. Keep baseline and fixed
   compiler timing panels separate. Report remaining non-determinism.
5. Do not label this a compiler correctness fix, a speedup, or an upstream
   accepted issue. The intended property is reproducible code emission.

## Source audit extension, 2026-11-29

Fetched the exact bb760b archive used by the original 0.9.0.1 build and
verified SHA-256 76a3e1d5118e7bd6e5f275818a0ef0440407d8e946068590ed03c84b93383f0b.
The entire computation_kernel_emitter.cc is identical between this revision
and 913ae2e (file SHA-256 f37dd4fba4c486c7d57dd08e9428bcf2b3f23567695958fbb8b19056ced44a3e).
Lines 146-147 declare the unordered sets and lines 167/169 copy their
iteration order into vectors. scripts/check_cc_parameter_order.py verifies
both archives, extracts the evidence and records line numbers. The summary
is results/cc2027/partition/native-order-source.json. This strengthens the
source relevance to the observed 0.9.0.1 results, but patch validation and
causal attribution remain pending. Do not conflate source equality with
cross-version timing replication.

The next baseline stability panel freezes five workloads: the four original
CC-PART-18 controls plus Stockham FFT. Run three fresh processes and four
native compilations in each on both patched versions after the paired
reduction panel. public_stability --extended records all five; the default
four-case report is unchanged so the old artifacts retain their exact replay.
The follow-up driver is queued, not counted as completed evidence.

## Built and tested variant, 2026-11-29

This event supersedes the earlier unbuilt status while preserving that history.
A separate 0.8.2 XLA tree and environment retain the baseline cap patch and add
stable-computation-parameters.patch. Wheel SHA-256:
c034ba54df311d8b14106643f61a6269c96353d324a299cf65986fa71329c7d9.
Patched emitter SHA-256:
be3bf5c865da9d1652f296dac71cb157a29f542e5c80f9d4a28b9f62cb4fdaa9.
The same hermetic toolchain, dependencies, two build jobs and four-core CPU
measurement mask were used. Baseline source, wheel and environment remain
intact. The generated frontend configuration was restored after the build.

All five prespecified workloads completed three processes x four native
builds (60 builds). GoFast changes fall from baseline 9/9 to variant 0/9.
Jacobi-2D, softmax and covariance remain 0/9. Stockham retains 3/9 exact LLVM
function differences, but no changed objects. All numerical comparisons pass.
The variant archive was extracted separately and replayed exactly into
results/cc2027/partition/stable-parameters-intel.json.

For each of Stockham's three differing pairs, first-occurrence renaming of
LLVM local identifiers produces identical function text. The explanatory
checker scripts/check_cc_stockham_names.py preserves instructions, globals,
constants and metadata and records original function hashes. This analysis
does not change the strict audit: Stockham remains rejected, and no scoped
Stockham timing is claimed for the variant.

After the stability gate, GoFast completed one full generated-code audit and
five fresh timing processes with Native, native rebuild, Global, the sole
scoped candidate and the existing aliases. Only broadcast_add_fusion changes
under the cap. The resolved Scoped minus Native contrast is 5.158 ms versus
a 0.151 ms floor; native rebuild is -0.006 ms. This is a scheduling contrast,
not a demonstrated source-level speedup. With one candidate, all ranking
methods recover it; no ranking superiority follows.

reproduction/cc2027/cc-stable-parameters-diagnosis-intel.zip includes the
replayable diagnosis, anonymized profile, exact patch, effective build config,
environment, wheel/emitter hashes and loaded-binary hashes. Its separate
extraction reproduced the expected report exactly. Binary hashes were read
from the unchanged variant environment after measurement, not instrumented
inside each process. The recorded native and capped code is the primary
scope evidence. This one-host, one-release variant does not prove a general
compiler correctness fix or universal reproducibility; no upstream claim is
made.
