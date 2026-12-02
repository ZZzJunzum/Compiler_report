"""Package the source, fixed BERT fixture and optional tested CPU wheel for reruns."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "FusionScope-original-host-replication"
FIXTURE_SHA = "c9e170b9ca97d970db01ddcb179aaa1fc082ad42ecd14805eee6ca5f5ff744fc"
WHEEL_SHA = "1b4a84b39de62056cf2ccf688d82315899e77d53b0b26bbf42d0aa3dce5b26fe"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def package(assets, wheel, destination):
    files = {p.relative_to(ROOT).as_posix(): p for p in sorted((ROOT / "fusionscope").rglob("*.py"))}
    names = [
        "protocol.json", "patches/xla/fusion-partition-cap.patch",
        "scripts/run_cc_linked_replication.py", "scripts/run_cc_linked_original_host.py",
        "scripts/summarize_cc_linked_replication.py", "scripts/check_cc_linked_timing.py",
        "scripts/check_cc_linked_host.py", "scripts/build_partition_xla.sh",
        "scripts/export_partition_bert.py", "scripts/package_cc_linked_handoff.py",
        "docs/plans/axis_probe_manifest.json", "docs/plans/partition_boundary.json",
        "docs/plans/cc2027-linked-replication-20261130.json",
        "docs/plans/cc2027-linked-replication-20261130-v2.json",
        "docs/plans/cc2027-linked-original-amd.json", "docs/plans/cc2027-linked-original-intel.json",
        "docs/experiments/bert_request_replication.txt",
        "docs/experiments/cc2027-partition-probe.md",
        "docs/experiments/cc2027-linked-original-host-handoff.md",
    ]
    files.update({name: ROOT / name for name in names})
    files["README.md"] = ROOT / "docs/experiments/cc2027-linked-original-host-handoff.md"
    files["reference/local-vm-analysis.json"] = ROOT / "results/cc2027/partition/linked-replication-local-20261130.json"
    for suffix in ("npz", "json"):
        name = f"requests-replication/bert-b4-s128.{suffix}"
        files["assets/" + name] = assets / name
    assert sha(files["assets/requests-replication/bert-b4-s128.npz"]) == FIXTURE_SHA
    assert json.loads(files["assets/requests-replication/bert-b4-s128.json"].read_text())["fixture_sha256"] == FIXTURE_SHA
    if wheel is not None:
        assert sha(wheel) == WHEEL_SHA
        files["runtime/" + wheel.name] = wheel
    manifest = {name: sha(path) for name, path in sorted(files.items())}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "x", compression=ZIP_DEFLATED) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, PREFIX + "/" + name)
        archive.writestr(PREFIX + "/HANDOFF-SHA256.json", json.dumps(manifest, indent=2) + "\n")
    receipt = {"archive": str(destination.resolve()), "sha256": sha(destination),
               "bytes": destination.stat().st_size, "files": len(files),
               "fixture_sha256": FIXTURE_SHA, "optional_wheel_sha256": WHEEL_SHA if wheel else None,
               "scope": "Original-host rerun handoff; no new host measurements claimed",
               "root_directory": PREFIX}
    destination.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    package(args.assets.resolve(), args.wheel.resolve() if args.wheel else None, args.out.resolve())
