# CC-PART-20 | Layout rewrite across inputs and request lifetimes

Question: is the diagnosed classifier-prepacking benefit restricted to the
single fixed image used by CC-PART-14, and how do setup costs affect short
request lifetimes? This is a follow-up, separate from the frozen original.

Freeze 10 held-out natural Imagenette inputs: source fixture indices 2+8*k
for k=0..9, one non-calibration image from each class. Pair each with the
already-exported brightness-0.55 version at index +80. No selection uses
latency. Reuse the exact resident ShuffleNetV2 and EfficientNet weights.
Export independent TorchVision logits and ShuffleNet tap counts for these
20 inputs, preserving source fixture and parameter digests. These are ten
paired image identities, not 20 independent natural scenes.

Cases: ShuffleNet counts, ShuffleNet logits only, EfficientNet logits only.
Run five fresh CPU processes per case on four pinned physical cores. Compile
native, native-repeat and packed programs once per process in randomized
order; all 20 inputs share those executables. Keep three native aliases.
Warm each input/lane five times, then collect 24 rounds with shuffled
input/lane pairs; synchronize each call. Preserve every timing sample and
per-input output check. This protocol differs from the original 36-round
single-image panel and must not be pooled with it.

Logits must agree with TorchVision within rtol=atol=3e-4. Packed count maps
must match the native JAX maps exactly; separately report any native-JAX
versus TorchVision count disagreement, as already done for the original
fixture. Abort on a packed/native disagreement. Verify native and packed
transpose structure and record compile/packing times. Fixture hashes and
input digests must match across all five processes.

For each input, report paired process median savings, native median,
maximum alias floor and positive process count. Resolution requires a
positive saving above that input's floor and at least 4/5 positive process
differences. Report natural and dimmed strata, all unresolved and adverse
outcomes, and preserve the pairing.

Describe lifetime costs for L=1,10,100,1000 calls using measured per-process
compile costs, one-time packing cost and mean latency over the fixed 20-input
sequence. This is accounting of measured components, not a directly timed
cold-start service. Show execution-only savings separately and do not infer
cold-start improvement from packing-only break-even. No runtime recommendation
may use test-input timings to select an implementation.

CPU-only on the company Intel host first. The school AMD replication remains
queued until SSH access returns. Keep all files under the personal compiler
project; run this timing panel before the second-XLA build to avoid contention.

## Intel completed and replayed, 2026-11-29

All 15 processes completed all 20 input/lane combinations with 24 measured
rounds each. All TorchVision logits agree within the declared tolerance; no
ShuffleNet source count discrepancy or packed/native count discrepancy was
observed. The anonymous archive recomputes the complete result byte for byte.

ShuffleNet counts resolves gains on 10/10 natural and 10/10 dimmed inputs;
median paired savings are 1.749699 and 1.729389 ms. Logits-only resolves all
20 inputs; stratum medians are 1.818991 and 1.800335 ms. EfficientNet resolves
2/10 natural and 3/10 dimmed gains, no losses, and 15 unresolved results.
Do not describe the latter as a uniformly beneficial rewrite.

At one-call lifetime, ShuffleNet logits accounting gives +19.769 ms savings
but a +37.187 ms same-source native-rebuild control. At 1,000 calls these
become +1,800.279 and +32.774 ms. This does not establish cold-start speedup:
compiler setup variation is of comparable scale for the shortest lifetimes.
Same-executable aliases also do not bound all rebuilt-executable variation.
The recorded control is reported beside every lifetime estimate.

Source-change deployment remains Intel/batch-one in this follow-up; the
original AMD single-input result remains separate. These 20 variants are ten
paired identities, not 20 independent natural scenes or additional models.
