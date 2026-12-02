# CC-LINK-01: original-host executable-linked repetition

Completed 2026-12-02 (Asia/Shanghai). This is a new cohort using the frozen 2026-11-30 handoff, not a replacement for the historical separate-audit panels or the local VM cohort.

## Question and protocol

Does the local-versus-global attribution survive when the exact executable used for request timing is also the executable whose HLO, LLVM and object payloads are audited?

Use the unchanged original-host plans: five fresh processes for each of MaxAbs large/heavy, Moments large/heavy and BERT attention s128. MaxAbs tests both its window reduction and its already-serial terminal control. The main panel and the independent capture/no-capture panel remain separate. Preserve all measured signs and code-identical controls. No retries or process selection were used.

Both existing patched Python 3.12/JAX 0.9.0.1 environments passed hardware, fixture and scope preflights. CPU affinity: AMD 20–23; Intel 24–27; four distinct physical cores on one socket. These are shared machines, not exclusive whole-server allocations. Other workloads were present at launch; affinity and native aliases do not eliminate external interference. No GPU computation or environment modification was performed.

The frozen BERT fixture has SHA-256 `c9e170b9ca97d970db01ddcb179aaa1fc082ad42ecd14805eee6ca5f5ff744fc`. It is a new export from matching historical model sources, not the historical NPZ bytes. Keep its cohort separate.

## Completed inventory

| Panel | Per host processes | Per host timed instances | Per host raw samples | Both-host samples |
|---|---:|---:|---:|---:|
| Main | 15 | 65 | 4,640 | 9,280 |
| Capture control | 15 | 30 | 3,200 | 6,400 |
| Scope preflight, excluded from formal totals | 1 | 3 | 6 | 12 |

Both hosts report `complete`: 60 formal processes, 190 formal timed instances and 15,680 formal samples. Every object-to-serialization binding, input/output check, non-target scope check and source manifest passes. The complete return manifests each contain 5,863 verified files. Independent server replay produces byte-identical analysis JSON; local archive SHA-256 and every RETURN-SHA256 member were independently verified.

## Main effects (microseconds)

| Host | Target | Native tasks | Scoped−Native | Global−Scoped | Main floor | Outcome |
|---|---|---:|---:|---:|---:|---|
| AMD | wrapped_reduce-window | 2 | 2863.06 | 119.40 | 113.37 | resolved |
| AMD | wrapped_reduce | 1 | 155.21 | 2647.14 | 113.37 | already_serial_control |
| AMD | multiply_reduce_fusion | 4 | 934.11 | 49.72 | 3.65 | resolved |
| AMD | bitcast_reduce_fusion | 2 | 9.55 | 861.55 | 0.81 | resolved |
| INTEL | wrapped_reduce-window | 2 | 3269.76 | 303.10 | 154.81 | resolved |
| INTEL | wrapped_reduce | 1 | 214.19 | 3241.23 | 154.81 | already_serial_control |
| INTEL | multiply_reduce_fusion | 4 | 1367.76 | 183.48 | 1.55 | resolved |
| INTEL | bitcast_reduce_fusion | 2 | 9.94 | 1008.99 | 23.16 | completed_unresolved |

Each entry is the median of five process-paired differences. The alias floor is the maximum absolute median of all six native/alias contrasts. Resolution requires changed code in all five processes, magnitude above floor and at least four agreeing signs. Residual medians are computed separately; displayed medians need not sum to a separately aggregated global contrast.

## Capture and independent-rebuild controls (microseconds)

| Host | Request | Native-repeat−Native | Main floor | Captured−plain | Capture floor | Capture resolved |
|---|---|---:|---:|---:|---:|---|
| AMD | maxabs-large-heavy | 57.49 | 113.37 | 15.59 | 6.95 | True |
| AMD | moments-large-heavy | -2.24 | 3.65 | 0.33 | 0.75 | False |
| AMD | bert-attention-s128 | -0.68 | 0.81 | 0.59 | 1.21 | False |
| INTEL | maxabs-large-heavy | 179.11 | 154.81 | 28.88 | 25.79 | False |
| INTEL | moments-large-heavy | -1.86 | 1.55 | 0.98 | 3.99 | False |
| INTEL | bert-attention-s128 | 11.64 | 23.16 | -12.46 | 27.79 | False |

## Findings and limits

- The MaxAbs window cap slows the request by 2.86/3.27 ms on AMD/Intel, while capping the already-serial terminal changes no code. This locates assignment sensitivity upstream of the nominal terminal reduction on the actually timed executable.
- Moments changes exactly one function/object per scoped instance and slows the request by 0.93/1.37 ms. Global-minus-scoped still resolves at 49.72/183.48 µs, with non-target changes, so the global contrast includes collateral work.
- BERT resolves a 9.55 µs local slowdown on AMD, but the 9.94 µs Intel estimate remains unresolved against 23.16 µs of alias variation. The respective global-minus-scoped contrasts are 861.55/1,008.99 µs. Similar point estimates with different floors are not contradictory evidence or a missing run.
- AMD MaxAbs capture-minus-plain resolves at 15.59 µs against 6.95 µs. The other five capture controls do not resolve; this is not an equivalence test or evidence of zero overhead.
- Both MaxAbs terminal controls exceed their main floors with identical code (155.21/214.19 µs); Intel native-repeat also exceeds its floor (179.11 µs). The same-executable alias floor is insufficient by itself to establish causality across independent executable instances.
- The study supports attribution under the declared captured-executable protocol. It does not establish zero capture influence, full isolation from shared-host scheduling, additive fusion effects, new public-workload coverage, or a deployment improvement.

## Provenance and reproduction

- Frozen plans: `docs/plans/cc2027-linked-original-{amd,intel}.json`.
- Full launch, binary, environment and archive checksums: `results/cc2027/partition/linked-original-20261202-receipts.json`.
- Complete paired arrays: `results/cc2027/partition/linked-original-{amd,intel}-20261202.json`.
- Historical local-VM comparison: `results/cc2027/partition/linked-replication-local-20261130.json`; do not pool it with physical hosts.
- School archive: `/mnt/ssd/fangerqi/compiler_report/linked-original-20261202/linked-amd-20261202-r1.tar.gz`.
- Company archive: `/mnt/data2/fangerqi/compiler_report/linked-original-20261202/linked-intel-20261202-r1.tar.gz`.
- Local verified copies: `reproduction/linked-original-20261202/`; excluded from Git. The handoff code and fixed fixture remain on both servers. The original input ZIP is retained in Downloads.

In the unmodified handoff source directory, with the corresponding original patched Python:

```bash
python -B -m scripts.run_cc_linked_replication --verify --out /path/to/linked-HOST-20261202-r1/raw
python -B -m scripts.summarize_cc_linked_replication --raw /path/to/linked-HOST-20261202-r1/raw --out /new/path/rechecked-analysis.json
```

All 13 host/protocol and 16 linked-binding rejection tests passed on both hosts. Manuscript tables regenerate with `python3 -B paper/cc2027_linked_rows.py`; this checks the complete formal inventories and every non-serial target’s function/object count. Offline replay checks archived measurements; it does not repeat physical timing.

The main manuscript cites the linked protocol and its primary table; the same document’s appendix contains all process differences and capture/rebuild controls. The earlier separate-audit protocols and results remain unchanged.
