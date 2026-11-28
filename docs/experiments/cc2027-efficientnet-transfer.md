# CC-PART-12 | EfficientNet-B0 logits transfer

Freeze a complete pretrained EfficientNet-B0 request at batch one and 224 by 224. This adds a vision architecture with squeeze-and-excitation and SiLU. Use TorchVision's IMAGENET1K_V1 weights and the fixed first image from the existing SqueezeNet fixture. Export the TorchVision logits once and check every compiled lane against them. Use the same fixture on AMD and Intel, and keep the four-core masks, 20 profiled calls per version, five timing processes, and three-build primary budget of CC-PART-09. Exhaustively cap every natively partitioned entry fusion. Compare differential profiling with native profiling, output bytes and task count. Report the observed effect, same-executable alias floor, independent native rebuild difference, and the exact reference or the reason that recovery is undefined. Keep this transfer study separate from the original frozen eight cohorts.

The first compiler audit on each host stopped at a same-name GEMV helper. Multiple LLVM modules define this symbol. The corrected audit compares hashes by artifact and symbol, preserving distinct definitions. The failed audit directories are retained as first attempts. The revised audit was tested against the previously frozen differential panel before accepting the new runs.

## Verified results

Both hosts completed 58 candidate caps, five independent timing processes, and a full LLVM and object audit. The two anonymous archives have the same TorchVision fixture manifest and reproduce their full-sweep summaries byte for byte.

| Host | Maximum resolved effect (ms) | Timing floor (ms) | Task count | Output bytes | Native profile | Differential profile |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AMD | 0.496 | 0.213 | 100% | 100% | 100% | 100% |
| Intel | 1.657 | 0.543 | 0% | 85.7% | 85.7% | 85.7% |

Recovery uses three comparison builds. The strongest AMD effect comes from capping a transpose. On Intel both profile prefixes yield a resolved 1.420 ms slowdown and miss the 1.657 ms full-sweep winner. This architecture provides another example where differential screening matches native profiling with two scoped caps. It adds no observed recovery advantage in these cohorts.

[Full summary](../../results/cc2027/partition/screen-efficientnet.json)
