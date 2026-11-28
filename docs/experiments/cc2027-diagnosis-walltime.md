# CC-PART-11 | Wall time to a verified diagnosis

Compare the actual native and differential workflows at three comparison builds on RegNetX-400MF logits and SqueezeNet 1.1 logits on AMD and Intel. These are a previously observed differential win and a tie. Their timing comparison is a case study, not an estimate of prevalence across models. Use the fixed fixtures from CC-PART-09 and CC-PART-10. Run three trials per method and host/request, alternating method order across trials and starting with opposite methods for the two requests. Use pinned four-core allocations and fresh Python processes.

Measure elapsed wall time from before loading, compiling and profiling the request through a saved candidate prefix, a separate generated-code audit, five fresh timed and output-validated processes, and the final result calculation. Record four stages. The native method profiles native only, with up to three scoped builds. The differential method additionally builds and profiles whole-pass-off, then tests up to two scoped caps. Report fixture setup and process startup as part of the measured reference implementation. Allow the independent native rebuild and alias controls for both methods, outside the candidate budget but inside wall time. Neither method receives full-sweep effects as input. A result also reports when its prefix yields no resolved cap under CC-PART-09's rule.

## Results

The 24 independent diagnostics include 120 fresh timing processes. A total begins before the first profiling subprocess and ends after result verification. The scoped audit and timing subprocesses carry their actual verified prefixes. The table records returned caps as well as wall time, since running a diagnosis and resolving an effect are different outcomes.

| Host and request | Native median (s) | Differential median (s) | Native resolved | Differential resolved |
| --- | ---: | ---: | ---: | ---: |
| AMD RegNetX | 35.72 | 31.57 | 3/3 | 3/3 |
| AMD SqueezeNet | 20.56 | 18.88 | 3/3 | 3/3 |
| Intel RegNetX | 72.77 | 65.41 | 0/3 | 1/3 |
| Intel SqueezeNet | 42.01 | 38.35 | 3/3 | 3/3 |

The differential workflow verifies one fewer cap, which offsets its extra profiling phase under this repeat-and-audit protocol. It resolves a RegNetX cap in all AMD trials, as does native profiling, but the largest effect found by the differential trials is higher on this case. Intel RegNetX remains sensitive to the timing floor. Any difference reported here concerns the archived workflow with five rebuilt timing processes and three trials, on the fixed requests used here.

Both host summaries reproduce byte for byte from independent extraction of the anonymous archives. Across all four pairs, median profile and ranking time rises by 0.34 to 1.66 s. The verification stage is the largest phase and takes 1.90 to 7.31 s less for the differential prefix.

[Phase times and per-trial results](../../results/cc2027/partition/diagnosis-walltime.json)
