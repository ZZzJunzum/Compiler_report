"""Run the unchanged linked-timing cases on an explicitly identified original host.

Use the original patched Python 3.12 environment. Only this process and its
children are pinned. All successes, audit rejections and interrupted/failed
collections are retained; no automatic retries or selection of stable runs.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback

from fusionscope.cc2027 import replication_host

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def verify_package():
    manifest = ROOT / "HANDOFF-SHA256.json"
    if manifest.exists():
        for name, expected in json.loads(manifest.read_text("utf8")).items():
            source = (ROOT / name).resolve()
            if not source.is_relative_to(ROOT) or not source.is_file() or sha(source) != expected:
                raise ValueError(f"Handoff file differs: {name}")


def prepare(plan, assets):
    if not hasattr(os, "sched_setaffinity"):
        raise ValueError("Run this entry point on the designated Linux AMD/Intel host")
    expected = replication_host.planned_affinity(plan)
    if not set(expected).issubset(os.sched_getaffinity(0)):
        raise ValueError(f"Planned cores {expected} are not available in this process's allocation")
    os.sched_setaffinity(0, expected)
    host = replication_host.validate(plan, replication_host.snapshot())
    for case in plan["cases"]:
        if case["case"].startswith("bert"):
            path = assets / "requests-replication/bert-b4-s128.npz"
            metadata = path.with_suffix(".json")
            if not path.is_file() or not metadata.is_file() or sha(path) != case["fixture_sha256"]:
                raise ValueError("Missing or different frozen BERT fixture")
            if json.loads(metadata.read_text())["fixture_sha256"] != case["fixture_sha256"]:
                raise ValueError("BERT sidecar hash differs")
    for name in ("XLA_FLAGS", "FUSIONSCOPE_CPU_PARTITION", "FUSIONSCOPE_CPU_PARTITION_POLICY"):
        if name in os.environ:
            raise ValueError(f"Clear the unexpected compiler override {name}")
    return host


def archive_result(out):
    archive = out.with_name(out.name + ".tar.gz")
    checksum = archive.with_name(archive.name + ".sha256")
    if archive.exists() or checksum.exists():
        raise FileExistsError("Return archive already exists; no previous result is overwritten")
    files = sorted(p for p in out.rglob("*") if p.is_file() and not p.is_symlink())
    manifest = {p.relative_to(out).as_posix(): sha(p) for p in files
                if p.name != "RETURN-SHA256.json"}
    save(out / "RETURN-SHA256.json", manifest)
    with tarfile.open(archive, "x:gz") as package:
        package.add(out, arcname=out.name, recursive=True)
    checksum.write_text(f"{sha(archive)}  {archive.name}\n", encoding="utf8")
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", choices=("amd", "intel"), required=True)
    parser.add_argument("--out", type=Path, help="New output directory, outside the handoff code directory")
    parser.add_argument("--assets", type=Path, default=ROOT / "assets")
    parser.add_argument("--plan", type=Path, help="Explicit amended plan; preserve its amendment reason")
    parser.add_argument("--check-only", action="store_true", help="Validate hardware and fixture; no compilation/timing")
    args = parser.parse_args()
    os.chdir(ROOT)
    plan_path = (args.plan or ROOT / f"docs/plans/cc2027-linked-original-{args.host}.json").resolve()
    plan = json.loads(plan_path.read_text("utf8"))
    if plan["hardware"].get("host_label") != args.host:
        parser.error("Selected host and plan label disagree")
    verify_package()
    host = prepare(plan, args.assets.resolve())
    if args.check_only:
        print(json.dumps({"status": "hardware_and_fixture_checked", "timing_started": False,
                          "host": host, "plan_sha256": sha(plan_path)}, indent=2))
        return 0
    if args.out is None:
        parser.error("--out is required for collection")
    out = args.out.resolve()
    if out.is_relative_to(ROOT) or ROOT.is_relative_to(out):
        parser.error("Output must be outside and must not contain the handoff source tree")
    if out.with_name(out.name + ".tar.gz").exists():
        parser.error("A return archive already exists for this output name")
    out.mkdir(parents=True, exist_ok=False)
    save(out / "launch.json", {"started_utc": datetime.now(timezone.utc).isoformat(),
                              "host_label": args.host, "host": host,
                              "plan_sha256": sha(plan_path),
                              "meaning": "New linked-executable runs on the operator-designated original host"})
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    command = [sys.executable, "-B", "-m", "scripts.run_cc_linked_replication", "--collect",
               "--plan", str(plan_path), "--assets", str(args.assets.resolve()), "--out", str(out / "raw")]
    status, code = "external_block", 1
    try:
        with (out / "driver.log").open("w", encoding="utf8") as log:
            with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                code = process.wait()
        if code == 0:
            from scripts.summarize_cc_linked_replication import summarize
            analysis = summarize(out / "raw")
            save(out / "analysis.json", analysis)
            status = analysis["status"]
            code = 0 if status == "complete" else 2
    except BaseException:
        (out / "wrapper-error.txt").write_text(traceback.format_exc(), encoding="utf8")
        code, status = 1, "external_block"
    save(out / "completion.json", {"status": status, "exit_code": code,
                                   "command": command, "ended_utc": datetime.now(timezone.utc).isoformat(),
                                   "automatic_retries": 0})
    archive = archive_result(out)
    print(json.dumps({"status": status, "return_archive": str(archive),
                      "note": "Return the whole archive, including failed/rejected cells."}, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
