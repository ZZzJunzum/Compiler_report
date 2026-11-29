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
