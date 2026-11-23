#!/usr/bin/env bash
set -euo pipefail
root=$(cd "${1:?source project directory}" && pwd)
bundle="$root/reproduction/${2:?package name}"
mkdir "$bundle"
cd "$root"
mkdir -p "$bundle"/{bench,assets,wheels/policy,patches,wheelhouse}
cp -a bench/{fusionscope,docs,scripts,protocol.json,run.py} "$bundle/bench/"
cp -a assets/holdout assets/requests assets/requests-replication "$bundle/assets/"
cp -a wheels/1/*.whl "$bundle/wheels/policy/"
cp -a portable-wheelhouse/*.whl "$bundle/wheelhouse/"
cp -a patches/*.patch "$bundle/patches/"
cp -a bench/scripts/replay_partition_linux.sh "$bundle/"
cp -a bench/docs/experiments/ispass2027-linux-replay.md "$bundle/README.md"
cp -a reproduction/ispass-20261123-confirmation/policy.json "$bundle/frozen-policy.json"
cp -a reproduction/ispass-20261123-full-requests-v2/summary.json "$bundle/school-full-requests.json"
cp -a reproduction/ispass-20261123-alt-cores-full-requests/summary.json "$bundle/school-full-requests-alt-cores.json"
cp -a reproduction/ispass-20261123-confirmation-repeat/verdict.json "$bundle/school-confirmation-repeat.json"
cp -a reproduction/ispass-20261123-bert-requests-profile/events.json "$bundle/school-bert-runtime-events.json"
cp -a reproduction/ispass-20261123-confirmation/verdict.json "$bundle/school-confirmation.json"
cp -a bench/results/ispass2027/school/summary.json "$bundle/school-summary.json"
cp -a bench/results/ispass2027/grouping "$bundle/school-grouping"
(
    cd "$bundle"
    find . -type d -name __pycache__ -prune -exec rm -r {} +
    find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
    sha256sum --quiet --check SHA256SUMS
)
tar -cf "$bundle.tar" -C "$(dirname "$bundle")" "$(basename "$bundle")"
(cd "$(dirname "$bundle")" && sha256sum "$(basename "$bundle").tar" > "$(basename "$bundle").tar.sha256")
