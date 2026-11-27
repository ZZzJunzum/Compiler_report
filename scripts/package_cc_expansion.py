"""Archive completed CC scaling, task caps, and full-request cohorts."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from package_cc_partition import CODE, EXACT_SUFFIXES, write_evidence, write_traces

EXTRA_CODE = (
    "fusionscope/cc2027/scaling_report.py",
    "fusionscope/cc2027/task_curve.py",
    "fusionscope/cc2027/ranking_stability.py",
    "scripts/run_cc_task_curves.sh",
    "scripts/export_cc_vision_requests.py",
    "scripts/run_cc_vision_extension.sh",
    "scripts/run_cc_mobilenet_followup.sh",
)
COMPLETE_CASES = ("bert-ffn-s64", "bert-attention-s64", "squeezenet11-b4")
OPTIONAL = {
    "shufflenet": "shufflenetv2-x05",
    "regnet": "regnetx-400mf",
    "mobile-followup": "mobilenetv2-b4",
}


def write_session(archive, folder, prefix, cases=(), include_all_hlo=False):
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(folder)
        if rel.parts[0] == "profile":
            continue
        if cases and (len(rel.parts) < 2 or rel.parts[1] not in cases):
            continue
        if (path.name.endswith(EXACT_SUFFIXES)
                or path.name in ("run.json", "native.hlo", "input.mlir")
                or (not cases and path.name == "summary.json")
                or (include_all_hlo and path.suffix == ".hlo")):
            write_evidence(archive, path, f"{prefix}/{rel}")
    for case in cases:
        profile = folder / "profile" / case
        if not profile.is_dir():
            continue
        name = f"{prefix}/profile/{case}"
        if tuple(profile.rglob("perfetto_trace.json.gz")):
            write_traces(archive, profile, name)
        else:
            write_evidence(archive, profile / "summary.json", f"{name}/summary.json")


def write_stability(archive, repo, host, case, prefix, commands):
    result = repo / f"results/cc2027/partition/{case}-stability-{host}.json"
    if result.is_file():
        write_evidence(archive, result, f"{prefix}/stability.json")
        commands.append(f"python -m fusionscope.cc2027.ranking_stability {prefix} {case}")


def package(root, output):
    repo = Path(__file__).resolve().parents[1]
    commands = []
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name in dict.fromkeys((*CODE, *EXTRA_CODE)):
            write_evidence(archive, repo / name, name)
        for host in ("amd", "intel"):
            sessions = root / host
            folder = sessions / "cc-20261127-scaling"
            write_session(archive, folder, f"{host}/scaling")
            commands.append(f"python -m fusionscope.cc2027.scaling_report {host}/scaling")
            folder = sessions / "cc-20261127-task-curves"
            if not (folder / "finished.txt").is_file():
                raise ValueError(f"Incomplete task curves: {folder}")
            write_session(archive, folder, f"{host}/task-curves", include_all_hlo=True)
            commands.append(f"python -m fusionscope.cc2027.task_curve --out {host}/task-curves")

            folder = sessions / "cc-20261127-transfer"
            full = (folder / "finished.txt").is_file()
            cases = (*COMPLETE_CASES, "mobilenetv2-b4") if full else COMPLETE_CASES
            prefix = f"{host}/transfer"
            write_session(archive, folder, prefix, cases)
            summary = "summary.json" if full else "complete-cases.json"
            ranking = "ranking.json" if full else "complete-rankings.json"
            write_evidence(archive, folder / summary, f"{prefix}/summary.json")
            write_evidence(archive, folder / ranking, f"{prefix}/ranking.json")
            only = "" if full else "".join(f" --only {case}" for case in cases)
            commands.append(f"python -m fusionscope.cc2027.diagnostic_budget --out {prefix} --transfer{only}")
            commands.append(f"python -m fusionscope.cc2027.budget_comparison {prefix}/summary.json --traces {prefix}/profile")

            if full:
                case = "mobilenetv2-b4"
                write_stability(archive, repo, host, case, prefix, commands)
            for experiment, case in OPTIONAL.items():
                folder = sessions / f"cc-20261127-{experiment}"
                if not (folder / "finished.txt").is_file():
                    continue
                prefix = f"{host}/{experiment}"
                write_session(archive, folder, prefix, (case,))
                write_evidence(archive, folder / "summary.json", f"{prefix}/summary.json")
                commands.append(f"python -m fusionscope.cc2027.diagnostic_budget --out {prefix} --transfer --only {case}")
                if (folder / "ranking.json").is_file():
                    write_evidence(archive, folder / "ranking.json", f"{prefix}/ranking.json")
                    commands.append(f"python -m fusionscope.cc2027.budget_comparison {prefix}/summary.json --traces {prefix}/profile")
                if experiment in ("shufflenet", "regnet"):
                    write_stability(archive, repo, host, case, prefix, commands)
                provenance = folder / "fixture.json"
                if provenance.is_file():
                    write_evidence(archive, provenance, f"{prefix}/fixture.json")
        archive.writestr("README.md", "# Expanded CPU evaluation\n\n"
                         "Run the commands below from the archive root using Python 3.12 or newer. "
                         "Each command reproduces the corresponding archived summary or ranking. "
                         "The MobileNetV2 follow-up retests selected candidates and has no full-sweep rank. "
                         "The model weights are not included.\n\n"
                         + "\n".join(f"    {command}" for command in commands) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package(args.root, args.output)
