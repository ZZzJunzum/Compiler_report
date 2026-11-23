# FusionScope Linux replay

This package runs the frozen XLA partition decision and full request benchmarks offline on Linux x86_64. It includes both stock and patched CPU wheels, the pinned Python dependencies, exact model fixtures and the original policy. The source fixtures are the two held-out model families and the full BERT-Tiny and ResNet-18 pilot requests.

Use Python 3.12, glibc 2.28 or later, and four available physical CPU cores. The runner selects one logical CPU per physical core by default. Set both `FUSIONSCOPE_ONE_CPU` and `FUSIONSCOPE_MANY_CPUS` to use a specific allocation. The second value should list four CPUs. Set `FUSIONSCOPE_PYTHON` if the Python 3.12 executable has another name.

```bash
sha256sum -c fusionscope-linux-x86_64-r5.tar.sha256
tar -xf fusionscope-linux-x86_64-r5.tar
cd fusionscope-linux-x86_64-r5
bash replay_partition_linux.sh verify
bash replay_partition_linux.sh smoke
bash replay_partition_linux.sh benchmark second-host
```

The benchmark writes raw rounds, compiler IR, buffer reports and per-session summaries under `reproduction/`. The matched holdout uses nine fresh processes, 12 warmups and 48 timed rounds per condition. Each full request uses five fresh processes, eight warmups and 36 timed rounds. Record whether the CPU cores were shared, and avoid running benchmarks concurrently on the selected physical cores. For the holdout, the 1,000-call totals and regression flags are in `verdict.json`. Full request experiments use three physical cores from the four selected for the holdout. The replication uses alternate text and a second single-image case, seven fresh processes, 10 warmups, and 48 rounds. The batch-three ResNet uses the same three images in a different order. The full requests report the main-only cost, each observed variant, paired differences and the native aliases used to estimate timing repeatability.

The same command repeats the four synthetic controls under one and four allowed CPUs. It compares the native joint executable with a cap on the target fusion and with the full task-assignment pass disabled. Each condition uses five fresh processes. The bundled school summary records the reference observations. The cross-machine result is evaluated with the same inputs and policy thresholds.

Run `bash replay_partition_linux.sh grouping second-host` to replay the observer grouping study, including 54 development conditions, 24 confirmation conditions and the full BERT-Tiny eight-site request. The reference school sessions are `ispass-20261123-grouped`, `ispass-20261123-grouped-holdout` and `ispass-20261123-bert-attention`.

The school server's verified base archive is r4. If using r4, extract the separate grouping extension into a fresh r4 directory after verifying the two archive checksums. The extension contains the new sources, runner and results. Rebuild the internal manifest before installation.

```bash
cd fusionscope-linux-x86_64-r4
sha256sum --quiet --check SHA256SUMS
sha256sum -c ../fusionscope-grouping-extension.tar.gz.sha256
tar -xzf ../fusionscope-grouping-extension.tar.gz
find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
bash replay_partition_linux.sh grouping second-host
```
