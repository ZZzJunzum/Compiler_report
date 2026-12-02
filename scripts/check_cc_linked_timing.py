"""Offline protocol tests. Toy artifacts/times below are NOT experiment results.

Run from the repository root: python -m scripts.check_cc_linked_timing
"""
import json
from contextlib import chdir
from pathlib import Path
import tempfile
from time import perf_counter_ns
import unittest
from unittest.mock import patch
from uuid import uuid4

from fusionscope.cc2027 import linked_timing as linked


def hlo(serial=False):
    annotation = '' if serial else ', backend_config={"outer_dimension_partitions":["4"]}'
    return '''HloModule unit_test_only
%fused (p: f32[4]) -> f32[4] {
  %p = f32[4] parameter(0)
  ROOT %sum = f32[4] add(%p, %p)
}
ENTRY %main (x: f32[4]) -> f32[4] {
  %x = f32[4] parameter(0)
  ROOT %target = f32[4] fusion(%x), kind=kLoop, calls=%fused''' + annotation + '\n}\n'


def make_artifacts(folder, changed=False):
    for name in ("target", "unrelated"):
        body = '  %x = add i32 1, 2\n' if changed and name == "target" else ''
        (folder / f"module_0001.jit_test.{name}_kernel_module.ir-with-opt.ll").write_text(
            f"define void @{name}() {{\n{body}  ret void\n}}\n", encoding="utf8")
        data = f"UNIT-TEST-OBJECT:{name}:{body}".encode()
        (folder / f"module_0001.jit_test.obj-file.{name}_kernel_module.o").write_bytes(data)


class FakeRuntime:
    fingerprint = b"unit-test-only"

    def __init__(self, data):
        self.data = data
        self.client = self

    def serialize_executable(self, runtime):
        assert runtime is self
        return self.data


class FakeExecutable:
    def __init__(self, folder, serial):
        self.text = hlo(serial)
        self.runtime = FakeRuntime(b"UNIT-TEST-EXECUTABLE" + b"".join(
            p.read_bytes() for p in sorted(folder.glob("*.o"))))

    def as_text(self):
        return self.text

    def runtime_executable(self):
        return self.runtime


def fake_compile(jax, function, inputs, mode, target, dest):
    changed = mode == "target-off"
    make_artifacts(dest, changed)
    return FakeExecutable(dest, changed), 1, "unit-test-only-stablehlo"


def fixture(root, process=0):
    root.mkdir(parents=True)
    run_id = str(uuid4())
    configs = {"native": {"mode": "native", "target": None},
               "native-repeat": {"mode": "native", "target": None},
               "target": {"mode": "target-off", "target": "target"}}
    bound = {}
    with patch.object(linked, "compile_mode", side_effect=fake_compile) as compiler:
        for lane, config in configs.items():
            bound[lane] = linked.compile_bound(None, None, (), root, run_id, lane, **config)
        assert compiler.call_count == len(configs)
    references = {lane: item.reference for lane, item in bound.items()}
    timing = {**references, **{alias: references["native"] for alias in linked.ALIASES}}
    native = linked.structure(hlo())
    files = {lane: linked.checked_artifacts(root / "compiler" / lane) for lane in configs}
    (root / "probe.hlo").write_text(hlo(), encoding="utf8")
    environment = dict.fromkeys(("platform", "processor", "jax", "jaxlib", "numpy", "affinity",
                                 "jaxlib_binary_sha256", "source_sha256", "flags"), "unit-test-only")
    environment.update(pid=bound["native"].manifest["pid"], process_instance_id=str(uuid4()))
    record = {"schema": linked.SCHEMA, "run_id": run_id, "case": "maxabs-large-heavy", "process": process,
              "process_instance_id": environment["process_instance_id"],
              "status": "complete", "purpose": "scoped_intervention", "environment": environment,
              "bindings": references, "timing_bindings": timing, "planned_lanes": list(configs),
              "compile_order": list(configs), "configs": configs, "targets": ["target"],
              "stablehlo_sha256": bound["native"].manifest["stablehlo_sha256"],
              "native_structure": native, "validation_max_abs_error": dict.fromkeys(configs, [0.0]),
              "audit": linked.audit_bindings(files, configs, native), "warmup": 1, "rounds": 2,
              "timing_started_ns": perf_counter_ns(), "timing_finished_ns": perf_counter_ns() + 1000,
              "round_order": [list(timing)] * 3,
              "timings_ns": {lane: [130, 130] if lane == "target" else [100, 100] for lane in timing}}
    linked.save(root / "run.json", record)
    return record


class LinkedTimingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="fusionscope-unit-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "cohort" / "p0"
        self.record = fixture(self.root)

    def write(self):
        linked.save(self.root / "run.json", self.record)

    def test_complete_join_and_object_payloads(self):
        self.assertEqual(linked.verify_run(self.root)["timing_samples"], 12)
        self.assertTrue(self.record["audit"]["target"]["accepted"])
        self.assertFalse(self.record["audit"]["native-repeat"]["code_changed"])

    def test_relative_evidence_path(self):
        with chdir(self.temp.name):
            self.assertEqual(linked.verify_run(Path('cohort/p0'))['timing_samples'], 12)

    def test_swapped_timed_instance_rejected(self):
        self.record["timing_bindings"]["target"] = self.record["bindings"]["native-repeat"]
        self.write()
        with self.assertRaisesRegex(ValueError, "timed executable"):
            linked.verify_run(self.root)

    def test_mutated_object_rejected(self):
        next((self.root / "compiler/native").glob("*.o")).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "artifact or source changed"):
            linked.verify_run(self.root)

    def test_missing_llvm_rejected(self):
        next((self.root / "compiler/target").glob("*.ll")).unlink()
        with self.assertRaises(FileNotFoundError):
            linked.verify_run(self.root)

    def test_extra_artifacts_rejected(self):
        folder = self.root / "compiler/native"
        (folder / "module_0001.jit_test.extra.ir-with-opt.ll").write_text("define void @extra() {\n ret void\n}")
        (folder / "module_0001.jit_test.obj-file.extra.o").write_bytes(b"extra")
        with self.assertRaisesRegex(ValueError, "inventory differs"):
            linked.verify_run(self.root)

    def test_serialized_executable_without_object_rejected(self):
        ref = self.record["bindings"]["target"]
        path = self.root / ref["manifest"]
        manifest = json.loads(path.read_text())
        payload = self.root / manifest["files"]["executable.bin"]["path"]
        payload.write_bytes(b"wrong executable, internally consistent hashes")
        value = linked.file_digest(payload)
        manifest["files"]["executable.bin"]["sha256"] = value
        manifest["serialized_executable_sha256"] = value
        linked.save(path, manifest)
        ref["sha256"] = linked.file_digest(path)
        self.write()
        with self.assertRaisesRegex(ValueError, "object bytes are missing"):
            linked.verify_run(self.root)

    def test_missing_timing_and_duplicate_order_rejected(self):
        self.record["timings_ns"]["target"].pop()
        self.write()
        with self.assertRaisesRegex(ValueError, "timing cells"):
            linked.verify_run(self.root)
        self.record["timings_ns"]["target"].append(130)
        self.record["round_order"][0][0] = "target"
        self.write()
        with self.assertRaisesRegex(ValueError, "timing cells"):
            linked.verify_run(self.root)

    def test_compile_after_timing_rejected(self):
        self.record["timing_started_ns"] = 1
        self.write()
        with self.assertRaisesRegex(ValueError, "compilation/timing order"):
            linked.verify_run(self.root)

    def test_noop_cap_on_partitioned_target_rejected(self):
        with self.assertRaisesRegex(ValueError, "tasks=4->4"):
            linked.check_structure(linked.structure(hlo()), linked.structure(hlo()), "target-off", "target")

    def test_native_variation_and_already_serial_variation_rejected(self):
        native = linked.checked_artifacts(self.root / "compiler/native")
        other = linked.checked_artifacts(self.root / "compiler/target")
        self.assertFalse(linked.code_audit(native, other, "native", None)["accepted"])
        audits = linked.audit_bindings({"native": native, "target": other},
                                      {"target": {"mode": "target-off", "target": "target"}},
                                      linked.structure(hlo(True)))
        self.assertIn("an already-serial control changed code", audits["target"]["reasons"])

    def test_unrelated_object_cannot_hide_behind_target_function(self):
        folder = self.root / "compiler/target"
        next(folder.glob("*.unrelated_kernel_module.o")).write_bytes(b"unrelated-change")
        audit = linked.code_audit(linked.checked_artifacts(self.root / "compiler/native"),
                                 linked.checked_artifacts(folder), "target-off", "target")
        self.assertFalse(audit["accepted"])

    def test_rejection_remains_explicit(self):
        self.record.update(status="rejected", reason="unit-test native instability")
        self.write()
        self.assertEqual(linked.verify_run(self.root)["status"], "rejected")
        self.assertIsNone(linked.summarize(self.root.parent, 1)["effects"])

    def test_missing_process_not_summarized(self):
        with self.assertRaisesRegex(ValueError, "Process inventory"):
            linked.summarize(self.root.parent, 5)

    def test_complete_cohort_and_no_stable_subset(self):
        for i in range(1, 5):
            fixture(self.root.parent / f"p{i}", i)
        summary = linked.summarize(self.root.parent, 5)
        self.assertTrue(summary["effects"]["target"]["resolved"])
        self.record.update(status="rejected", reason="unit-test native instability")
        self.write()
        summary = linked.summarize(self.root.parent, 5)
        self.assertEqual(summary["complete_processes"], 4)
        self.assertIsNone(summary["effects"])

    def test_fresh_process_requirement(self):
        other = fixture(self.root.parent / "p1", 1)
        other["environment"]["process_instance_id"] = self.record["environment"]["process_instance_id"]
        other["process_instance_id"] = self.record["process_instance_id"]
        linked.save(self.root.parent / "p1/run.json", other)
        with self.assertRaisesRegex(ValueError, "fresh processes"):
            linked.summarize(self.root.parent, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
