# CC-PART-21 | A second patched compiler release

Reviewer objection: structural selection comparisons across stock releases
do not show that scoped timing survives a compiler change.

Freeze JAX tag jax-v0.8.2 (source SHA-256
f7e5080c97c1aaffb490a17d174cb59a83dd037800d9c41d309287bebd15b0b8),
whose upstream revision.bzl pins XLA
913ae2eaa3cb88971003592a90959685a78c9e30 with archive SHA-256
b0420fdca3789e659e314cae7ee38d1f13c613c458c00376a9d44dde51740d7f.
Use the same scoped-cap implementation, rebasing only if required by the
source interface. Archive the exact patch, source hashes, build command,
Bazel/toolchain versions and wheel hashes. Build in a separate personal
project directory and install into a new environment. Existing environments
and results stay unchanged. Use CPU only, two build jobs and 16 GiB declared
Bazel memory. The build waits until CC-PART-20 timing completes.

Primary paired experiment: all 12 existing controlled-reduction configurations
on the same four Intel cores, five fresh processes, eight warm-ups and
32 shuffled measured rounds, with native, scoped, whole-pass and three
native aliases. Repeat both compiler versions on this fixed mask in a
separate paired session, keeping old results untouched. First inspect the
compiled selector and native task proposals. A zero/multiple target case is
an explicit selection outcome, not a silently chosen alternate target.
If a unique target exists, use the same within-version code-scope checks,
output tolerance and timing floors as the original controlled panel. Add
separate artifact audits. Do not compare absolute compiler version latency
as though only task assignment changed; compare the local/global contrast
and target structure within each compiler, then report transfer.

The old stock 0.4.38 structural results remain separate. They cannot act as
this experiment's second patched timing release. A successful build is not
a completed replication; all applicable timed cells and audits must finish.

## Build event, 2026-11-29

The existing cap patch applies unchanged to the pinned XLA source. The
private build has started using Bazel 7.7.0 and the release's hermetic Clang
(default Linux x86_64 toolchain), two compile jobs and 16 GiB declared Bazel
memory. The original system clang 14 is not used or replaced. The generated
.jax_configure.bazelrc confirms the local XLA override and all resource
options. CPU-only source builds may still compile support code named for
other backends; this does not allocate a GPU or run GPU work.

The paired-run driver is queued behind build-finished.txt, and must still
complete inventory, per-case audits and timing on both 0.8.2 and 0.9.0.1.
The build and driver use the existing four physical cores after CC-PART-20
finished; original environments and source snapshots remain unchanged.

## Preflight verification addition

Before timing, the driver checks both loaded package versions and deliberately
requests an absent fusion with the patch's environment variable. It requires
the patch-specific rejection message; a stock wheel cannot silently enter
the experiment. The loaded jaxlib shared objects are hashed in
compiler-identity.json. The version-transfer replay was exercised against all
12 historical Intel controls / 60 timing processes, then separately verified
to reject an altered StableHLO file. This validates the offline checker, not
the still-incomplete second-version experiment.
