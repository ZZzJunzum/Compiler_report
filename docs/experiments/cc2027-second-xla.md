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

## Build completion and installation correction

The native compilation completed all 12,615 actions and produced
jaxlib-0.8.2.dev0+selfbuilt-cp312-cp312-manylinux_2_27_x86_64.whl. The first
combined pip install stopped because release JAX's metadata requires jaxlib
>=0.8.2 and the selfbuilt prerelease suffix sorts below it. Preserve the
first install log. Do not replace or relabel the compiled binary.

The install-only helper uses the exact local jaxlib wheel with --no-deps,
then the already-pinned JAX source tree with --no-deps. Numerical packages
are separately pinned to the existing control environment: NumPy 2.3.5,
SciPy 1.18.1, ml_dtypes 0.7.0, opt_einsum 3.4.0. This bypasses only resolver
metadata; the runtime version checks and mandatory absent-fusion patch
preflight still apply. Installation and experiment completion remain
unproven until their output records exist.

## Completed paired panel, 2026-11-29

Installation and the mandatory patch-specific preflight passed. Baseline wheel
SHA-256: df4c3fbbb4e31d7c4e6534979138ee68f08f64b60c671d39f6df576506c344a5.
All 12 cases completed on both releases: 24 independent code audits and 120
timing processes, each with the frozen warmup/round/alias protocol. Every
target is unique; each version changes only the scoped function in four cases.
Seven residual contrasts exceed their alias floors with non-target code
changes in each version. Large-heavy MaxAbs retains a serial target and
3.992/3.873 ms residuals. Large-heavy Moments retains a positive scoped
contrast (1.840/1.459 ms), but its residual changes sign (-0.449/+0.095 ms).
This supports the local/global distinction, not portable effect magnitudes.

The anonymous archive reproduction/cc2027/cc-version-paired-intel.zip was
extracted independently and both version_transfer reports exactly matched
expected.json. results/cc2027/partition/version-paired-intel.json and the
paper table derive from that replay. Source, cap patch, build/install scripts,
wheel identity, dependencies and loaded-binary hashes are archived. The first
failed install remains in the private log; no binary was substituted.

The subsequent five-workload stability panel also finished: 120 native builds,
three processes and four builds per case/release. GoFast changes in 9/9
comparisons on both releases; Stockham in 7/9 and 3/9; the three controls in
0/9 each. Both anonymous stability archives replay exactly. Counts describe
correlated first-versus-later comparisons, not independent Bernoulli trials.
