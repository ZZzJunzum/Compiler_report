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
