# CC-PART-14 | Transfer of the classifier layout change

Apply the ShuffleNetV2 loading-time weight transpose to two plain logits requests on both CPUs. ShuffleNetV2 tests the same model after removing all auxiliary outputs. EfficientNet-B0 tests another architecture with an audited classifier transpose. That transpose was the strongest scoped cap on AMD, while an activation fusion ranked first on Intel. Keep the exported image and TorchVision checkpoints fixed. For each of four cohorts use five fresh processes, 10 warm-ups and 36 shuffled measured calls per lane. Include the independently rebuilt native executable and three alias controls. Verify logits against the pinned fixture, and inspect each HLO for the original transpose and its removal. Report paired median per-request savings, the alias floor, the native rebuild difference, and one-time packing. A timing effect requires a median outside the floor and at least four of five process differences of the same sign. Keep the earlier logits-and-counts experiment separate.

## Completed two-host results

Each archive contains five independent processes for each request, all three compiled HLO variants, shuffled timing samples, build costs, and output checks. Summaries reproduce byte for byte locally.

| Host | Interface | Native ms | Paired saving ms | Floor ms | Positive processes |
| --- | --- | ---: | ---: | ---: | ---: |
| AMD | ShuffleNet logits | 3.965 | 0.873 | 0.028 | 5/5 |
| Intel | ShuffleNet logits | 8.258 | 1.711 | 0.111 | 5/5 |
| AMD | EfficientNet logits | 32.289 | 0.416 | 0.455 | 5/5 |
| Intel | EfficientNet logits | 63.843 | -0.595 | 1.740 | 2/5 |

The original two-task classifier transpose is absent from the prepacked HLO for every process and request. ShuffleNet benefits on both interfaces and both CPUs. EfficientNet does not resolve a benefit on either CPU despite removal of the same kind of transpose. The source change must therefore be validated per request; a slowdown from serializing a fusion does not predict the benefit of eliminating it.

[Reported measurements](../../results/cc2027/partition/classifier-transfer.json)
