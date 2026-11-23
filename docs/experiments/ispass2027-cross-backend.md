# Matched CPU and CUDA observer study

ISPASS-XB-01 tests whether schedule choices carry across Linux CPUs and across XLA backends. It follows ISPASS-CPU-09 through ISPASS-CPU-11 in [the grouping study](ispass2027-grouping.md). ISPASS-XB-02 repeats the original frozen per-fusion CPU task-cap rule from [the partition study](ispass2027-partition.md) on a second Linux host. Both hosts were measured on 2026-11-23.

The matched panel has 11 workload instances. Four synthetic cases cover two and eight independent producers, clipped producers and a residual graph. The clipped and residual cases use the same shape and seed, so they provide a controlled contrast in graph structure. BERT-Tiny, batch four, returns either two FFN counts or eight attention projection counts alongside encoder output at 16, 64 and 128 tokens. ResNet-18, batch one, counts two sites in its first residual block alongside logits. Each program uses the same inputs and variants on all three devices. `V0` returns the main output alone. `S` uses separate reductions, `J` a single variadic reduction, `G` pairs of counts, `T` tiling by 32, and `P` unsigned packing for the two-site model requests.

For each condition, five fresh Python processes alternate the schedules in shuffled order. Each process uses 20 warm-up rounds, 50 measured rounds and three aliases of the identical joint executable. Inputs and parameters are resident. Latency includes dispatch and waits for every result. We take the median across rounds per process and then the median of paired process differences. The floor is the linearly interpolated 95th percentile of the three absolute median paired alias differences. It describes this run's repeatability and supplies no calibrated significance level. Reported cost ratios use the selected cold build plus 1,000 measured calls. Compilation caching is disabled and the compiler uses highest FP32 matmul precision.

Every timed candidate's main output is checked to `atol=rtol=3e-4` against a diagnostic executable. For pretrained models the diagnostic also has to agree with the source framework's stored main output. Each count must have shape and dtype as specified and match host counts computed on the same backend's diagnostic activations. This verifies tested variants on each backend. CPU and GPU diagnostic activations may themselves differ numerically near zero.

Synthetic seeds are `20261123 + (process % 3) + rows + width + sites`. Shuffle seeds are `14503 + process`. Fixture hashes are shared across hosts:

| Fixture | SHA-256 |
|---|---|
| bert-b4-s16.npz | `4cfa63d5816f99e1cf9bd6b66736813995886defca7165ccd48d9b04596ed875` |
| bert-b4-s64.npz | `9aa3ed5c90360df3a8ec5e8da053e46b14b754c1bccc457c552cc70a5847a678` |
| bert-b4-s128.npz | `d305a9c4bb39e25083f089caab285da8bc450ce5e94204c06a9903b0de512da6` |
| resnet18-b1.npz | `89b917b9ef9af9a9911cdd87ff52f58d6724793083d014ca0d733cb644300281` |

| Host | Hardware and allocation | Raw session directory |
|---|---|---|
| School server | AMD Threadripper PRO 9975WX, four physical cores (20–23) | `/mnt/ssd/fangerqi/compiler_report/reproduction/ispass-school-20261123-cpu-matched-v2` |
| Company lab | Intel Xeon Gold 6426Y, four physical cores on socket 1 (24–27) | `/mnt/data2/fangerqi/compiler_report/reproduction/ispass-company-20261123-cpu-matched` |
| Company lab | One GeForce RTX 5090, driver 590.44.01, CUDA 12.8 | `/mnt/data2/fangerqi/compiler_report/reproduction/ispass-company-20261123-cuda-v3` |
| Company lab | Frozen cap rule, 1 or 4 physical cores (20 and 20–23) | `/mnt/data2/fangerqi/compiler_report/reproduction/ispass-company-20261123-confirmation-v2` |

The matched runs use JAX/JAXLIB 0.9.0.1 and NumPy 2.3.5. The CUDA run uses the 0.9.0.1 CUDA 12 plugin, cuDNN 9.8.0.87 and NVSHMEM 3.2.5 under the project directory. It held one shared company GPU slot plus a per-device lock. The host and device environment snapshots are in each session. The company cap-rule confirmation uses the same patched Linux wheel and frozen policy as the school runs.

## CPU results

All candidates passed their contract checks in 55 processes on each Linux CPU. Negative `G−J` favors grouping. The floor and latency differences are in microseconds.

| Case | School `G−J` | Company `G−J` | School floor | Company floor |
|---|---:|---:|---:|---:|
| Independent 1024×768, 8 sites | −17.20 | −14.35 | 1.03 | 10.15 |
| Clipped independent 1536×640, 8 sites | −39.00 | −28.71 | 0.76 | 16.51 |
| Residual 1536×640, 8 sites | −24.86 | +263.77 | 1.33 | 29.75 |

The independent cases also reduced build-plus-1,000-call cost on both CPUs. BERT FFN joint beat separate by 6.92–22.16 µs on the AMD CPU and 28.90–143.13 µs on the Intel CPU across the three lengths. All six differences exceeded their floor. The corresponding ResNet-18 joint versus separate contrasts fell within the floor. The company CPU's larger floors, particularly on model runs, limit the effects that the study resolves.

The independent cap-rule confirmation covers 16 conditions and 80 fresh processes, with 10 warm-ups and 36 measured rounds. It uses the eight input hashes from the [holdout manifest](ispass2027-holdout.json) and the frozen thresholds of 65,536 operand elements and 16 output rows per task. It missed the frozen gate. At 1,000 calls including compilation, it cost 1.00321× native joint. The fixed three-task cap, the strongest fixed comparator by aggregate cost relative to native, cost 0.99820× native. These ratios use separate per-cell paired medians.

[School CPU summary](../../results/ispass2027/cross_backend/school-cpu.json) · [Company CPU summary](../../results/ispass2027/cross_backend/company-cpu.json) · [Frozen policy verdict](../../results/ispass2027/cross_backend/company-confirmation.json)

## CUDA results

All 55 unprofiled process runs passed on one RTX 5090. The two independent cases that benefited from grouping on both CPUs were slower with grouping on CUDA, by 1.81 µs (floor 0.62 µs) and 0.81 µs (floor 0.16 µs). The residual case was 1.46 µs faster with grouping against a 1.26 µs floor. The residual effect is close to the floor. BERT FFN joint beat separate by 1.44–2.92 µs at all three lengths. On the eight-site attention request at 64 tokens, joint beat separate by 7.60 µs (floor 0.42 µs). Grouping reduced planned temporary allocation from 1,969,216 to 1,642,768 bytes and added 3.28 µs to the synchronized call. ResNet batch one's joint versus separate effect was within the floor on all three devices.

At the 1024×768 eight-site case, XLA planned 25,264,128 temporary bytes for separate CPU counting and 64 for joint. CUDA already lowered each of separate, joint, and pairwise grouping to one fused kernel returning both prediction and counts. Its plans used 72 bytes for separate and 320 for joint. Nsight Systems measured 6.88, 6.52, and 6.90 µs of kernel activity per synchronized request for separate, joint, and grouping, respectively. The clipped graph also used one kernel in each schedule. The timing and trace cohorts are separate, and the traced kernel durations are descriptive measurements from ten consecutive requests. The launch counts cannot account for the latency differences between these one-kernel schedules.

Nsight Compute 2025.4 rejected all four DRAM read/write counter attempts with `ERR_NVGPUCTRPERM`. The archive retains the error logs. XLA temporary-buffer plans measure planned storage capacity rather than runtime memory traffic.

The first BERT attention traces contained ten CUDA graph intervals per variant. The initial trace setting did not expose the individual kernels. The follow-up `/mnt/data2/fangerqi/compiler_report/reproduction/ispass-company-20261123-cuda-node-profile` uses Nsight Systems 2025.5.2 with `--cuda-graph-trace=node`. BERT attention at 64 tokens executed 32 kernels for `V0`, 40 for `S`, 33 for `J` and 34 for `G` in every captured request. Kernel-active time per request was 107.98, 114.54, 109.27, and 110.21 µs, respectively. These are interval unions from the traces for complete requests. They include work for the main output. Profiled times can change with instrumentation.

[CUDA timing summary](../../results/ispass2027/cross_backend/company-cuda.json) · [CUDA trace summary](../../results/ispass2027/cross_backend/company-cuda-traces.json)

## Replay

The scripts expect the Linux replay tree, with repository sources in `bench`, stock Python and JAX in `stock`, and fixtures under `assets/requests-replication`. Set a quiet set of physical cores for the CPU run. The CUDA launcher for the company lab checks both the shared project capacity and device locks. The school launcher submits through the school Slurm wrapper.

    FUSIONSCOPE_MATCHED_CPUS=24-27 bash bench/scripts/run_cross_backend_cpu.sh "$PWD" replay-cpu
    bash bench/scripts/prepare_company_cross_backend.sh "$PWD" replay-cuda

An optional final argument to the company launcher names an existing timing session. In that mode it reuses the summary and captures only the two model traces. The per-session archives retain rounds, shuffled orders, validation records, optimized HLO, compiler timings and raw profiler reports. To recalculate a completed timing panel or one archived trace from the repository root, use:

    python -m fusionscope.ispass2027.cross_backend --out <timing-session> --summarize 5
    python -m fusionscope.ispass2027.cuda_trace <trace.sqlite> --calls 10
