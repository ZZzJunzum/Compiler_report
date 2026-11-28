"""Record exact XLA artifact deltas for a single-fusion intervention."""
import argparse
import hashlib
import json
from pathlib import Path
import re


MODULE_PREFIX = re.compile(r"^module_[0-9]+\.[^.]+\.")
FUNCTION = re.compile(r"^define .*?@(?P<name>[^ (]+)\(.*?^}", re.MULTILINE | re.DOTALL)


def artifact_sets(folder):
    suffixes = (".o", "ir-with-opt.ll", "buffer-assignment.txt", "memory-usage-report.txt")
    files = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.name.endswith(suffixes):
            name = MODULE_PREFIX.sub("", path.name)
            if name in files:
                raise ValueError(f"Duplicate compiler artifact {name!r} in {folder}")
            files[name] = path
    if not files or not any(name.endswith(".o") for name in files):
        raise ValueError(f"No object files in {folder}")
    return files


def signatures(files):
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}


def functions(files, *, module_scoped=False):
    definitions = {}
    for name, path in files.items():
        if name.endswith("ir-with-opt.ll"):
            for match in FUNCTION.finditer(path.read_text(encoding="utf8")):
                identity = match["name"].strip('"')
                if module_scoped:
                    identity = (name, identity)
                if identity in definitions:
                    raise ValueError(f"Duplicate optimized LLVM function {identity}")
                definitions[identity] = hashlib.sha256(match[0].encode("utf8")).hexdigest()
    return definitions


def changes(native, other):
    return {key: {"before": native.get(key), "after": other.get(key)}
            for key in sorted(native.keys() | other.keys()) if native.get(key) != other.get(key)}


def audit(folder):
    measure = json.loads((folder / "measurement.json").read_text())
    compiler = folder / "compiler"
    native = artifact_sets(compiler / "J")
    return {
        "target": measure["target"],
        "case": measure["case"],
        "candidates": {
            name: {
                "artifact_deltas": changes(signatures(native), signatures(other)),
                "optimized_function_deltas": changes(functions(native), functions(other)),
            }
            for name in measure["partition_structure"] if name.startswith("cap-")
            for other in (artifact_sets(compiler / name),)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    args = parser.parse_args()
    data = audit(args.session)
    with (args.session / "compiler-audit.json").open("x", encoding="utf8") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
