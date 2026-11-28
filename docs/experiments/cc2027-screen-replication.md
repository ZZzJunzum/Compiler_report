# CC-PART-10 | Ranking transfer to standard inference requests

Freeze this follow-up before collecting timings. Rerun the entire batch-one MobileNetV2 logits-and-counts sweep on both hosts. The earlier Intel cohort had no scoreable reference. Treat the repeat as a separate observation even if its reference resolves. Keep the same image and seed schedule, and use a different four-core mask from the original diagnostic sweep. Evaluate differential and native ranking in the new cohort, but do not substitute its recovery into the original budget table.

Also measure two new logits-only requests on each host, SqueezeNet 1.1 and ShuffleNetV2 x0.5 at batch one. Reuse the fixed auxiliary-request fixtures (SqueezeNet index zero and the archived ShuffleNet reference). This tests whether differential ranking helps when the model returns ordinary predictions, including a ShuffleNet graph whose corresponding auxiliary request already has a strong native-profile baseline.

Reuse CC-PART-09's 20 synchronized profile calls per lane, five fresh timing processes, 10 warm-ups and 36 shuffled measurement rounds per process, full scoped sweep and changed-code check. Use the maximum same-executable alias difference and at least four of five positive process differences. Report independent native rebuild differences separately. Score the two rankings at three comparison builds, including the global toggle. Record eligibility, absolute effects, floor, recovery, and no-reference outcomes on each host. Keep the two new interfaces separate from the repeat and compare them side by side with the prior frozen panel.

## Verified two-host results, November 28, 2026

The school server used AMD cores 24–27 and the company lab used Intel cores 28–31. The six independent cohorts comprise 130 eligible candidate/host pairs, 30 timing processes, six compiler audits, and a native/pass-off profile pair per cohort. The recorded protocol is commit bd85658. All six reports match on local replay from separate anonymous archives.

| Request | Host | Eligible caps | Alias floor (ms) | Native rebuild difference (ms) | Strongest resolved effect (ms) | Native / differential recovery |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2, logits and counts | AMD | 41 | 0.701 | -0.247 | 1.356 | 56.1% / 56.1% |
| MobileNetV2, logits and counts | Intel | 41 | 1.373 | -0.215 | Unresolved | Undefined |
| SqueezeNet, logits only | AMD | 18 | 0.019 | +0.016 | 1.493 | 100% / 100% |
| SqueezeNet, logits only | Intel | 18 | 0.118 | +0.046 | 1.342 | 100% / 100% |
| ShuffleNetV2, logits only | AMD | 6 | 0.020 | +0.069 | 1.913 | 100% / 100% |
| ShuffleNetV2, logits only | Intel | 6 | 0.161 | -0.129 | 2.038 | 100% / 100% |

Both profiles recover the SqueezeNet window reduction and ShuffleNetV2 transpose on both hosts. The AMD MobileNetV2 repeat has a different full-sweep winner than the shared recommendation. The Intel repeat again has no resolved reference, even as the independent native rebuild difference falls within the alias floor. These measurements establish ties on the five scoreable repeats and transfer cohorts. Differential profiling's earlier three-build improvement is concentrated in the RegNetX logits cohorts.

[Verified reports](../../results/cc2027/partition/screen-replication.json)
