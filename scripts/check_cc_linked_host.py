"""Offline checks for original-host resource validation and result packaging."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fusionscope.cc2027 import replication_host as host
from scripts.run_cc_linked_original_host import archive_result, prepare, sha
from scripts.run_cc_linked_replication import ROOT, source_snapshot, verify_sources


class HostValidation(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads((ROOT / "docs/plans/cc2027-linked-original-amd.json").read_text())
        self.observed = {
            "system": "Linux", "hostname": "synthetic-unit-test", "kernel": "test-only",
            "python": ["3", "12"], "cpu_models": ["AMD Ryzen Threadripper PRO 9975WX"],
            "hypervisor_cpu_flag": False, "affinity": [20, 21, 22, 23],
            "logical_cpu_count": 64, "memtotal_kib": 128 * 1024 * 1024,
            "topology": [{"cpu": cpu, "core": cpu, "socket": 0, "online": 1}
                         for cpu in [20, 21, 22, 23]],
            "packages": {"jax": "0.9.0.1", "jaxlib": "0.9.0.1.dev0+selfbuilt"},
        }

    def test_large_server_not_restricted_to_vm_resources(self):
        self.assertIs(host.validate(self.plan, self.observed), self.observed)

    def test_reject_wrong_cpu_model(self):
        self.observed["cpu_models"] = ["Intel Core i5-13420H"]
        with self.assertRaisesRegex(ValueError, "CPU model"):
            host.validate(self.plan, self.observed)

    def test_reject_smt_siblings(self):
        self.observed["topology"][1]["core"] = 20
        with self.assertRaisesRegex(ValueError, "SMT"):
            host.validate(self.plan, self.observed)

    def test_reject_two_sockets(self):
        self.observed["topology"][1]["socket"] = 1
        with self.assertRaisesRegex(ValueError, "one socket"):
            host.validate(self.plan, self.observed)

    def test_reject_wrong_affinity(self):
        self.observed["affinity"] = [0, 1, 2, 3]
        with self.assertRaisesRegex(ValueError, "affinity"):
            host.validate(self.plan, self.observed)

    def test_reject_guest(self):
        self.observed["hypervisor_cpu_flag"] = True
        with self.assertRaisesRegex(ValueError, "hypervisor"):
            host.validate(self.plan, self.observed)

    def test_reject_compiler_version(self):
        self.observed["packages"]["jaxlib"] = "0.9.0.10"
        with self.assertRaisesRegex(ValueError, "jaxlib"):
            host.validate(self.plan, self.observed)

    def test_intel_plan_uses_distinct_recorded_mask(self):
        plan = json.loads((ROOT / "docs/plans/cc2027-linked-original-intel.json").read_text())
        self.observed["cpu_models"] = ["Intel(R) Xeon(R) Gold 6426Y"]
        self.observed["affinity"] = [24, 25, 26, 27]
        self.observed["topology"] = [{"cpu": c, "core": c, "socket": 0, "online": 1}
                                     for c in self.observed["affinity"]]
        host.validate(plan, self.observed)

    def test_vm_plan_keeps_its_original_affinity(self):
        plan = json.loads((ROOT / "docs/plans/cc2027-linked-replication-20261130-v2.json").read_text())
        self.assertFalse(host.is_physical(plan))
        self.assertEqual(host.planned_affinity(plan), [0, 1, 2, 3])

    def test_entry_checks_exact_fixture_before_collection(self):
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp)
            folder = assets / "requests-replication"
            folder.mkdir()
            fixture = folder / "bert-b4-s128.npz"
            fixture.write_bytes(b"synthetic unit-test bytes, not a model or measurement")
            bert = next(c for c in self.plan["cases"] if c["case"].startswith("bert"))
            bert["fixture_sha256"] = sha(fixture)
            metadata = fixture.with_suffix(".json")
            metadata.write_text(json.dumps({"fixture_sha256": sha(fixture)}))
            with patch("os.sched_setaffinity", create=True), \
                 patch("os.sched_getaffinity", return_value=set(range(64)), create=True), \
                 patch.object(host, "snapshot", return_value=self.observed), \
                 patch.dict("os.environ", {}, clear=True):
                self.assertEqual(prepare(self.plan, assets), self.observed)
                metadata.write_text('{"fixture_sha256":"wrong"}')
                with self.assertRaisesRegex(ValueError, "sidecar"):
                    prepare(self.plan, assets)

    def test_host_changes_only_hardware_and_identifiable_metadata(self):
        vm = json.loads((ROOT / "docs/plans/cc2027-linked-replication-20261130-v2.json").read_text())
        for label in ("amd", "intel"):
            plan = json.loads((ROOT / f"docs/plans/cc2027-linked-original-{label}.json").read_text())
            for key in ("cases", "processes_per_case", "capture_preflight", "empirical_floor",
                        "resolved_signed_effect", "scope_acceptance", "rejection_policy",
                        "main_expected_processes", "main_expected_timed_executables",
                        "main_expected_timing_samples"):
                self.assertEqual(plan[key], vm[key], (label, key))

    def test_snapshot_includes_native_entry_and_plans(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manifest = source_snapshot(folder)
            verify_sources(folder)
            self.assertIn("fusionscope/cc2027/replication_host.py", manifest)
            self.assertIn("scripts/run_cc_linked_original_host.py", manifest)
            self.assertIn("docs/plans/cc2027-linked-original-intel.json", manifest)

    def test_return_bundle_retains_failure_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "failed-test"
            folder.mkdir()
            (folder / "completion.json").write_text('{"status":"external_block"}')
            (folder / "driver.log").write_text("synthetic unit-test failure, not a measurement")
            result = archive_result(folder)
            self.assertTrue(result.is_file())
            manifest = json.loads((folder / "RETURN-SHA256.json").read_text())
            self.assertIn("driver.log", manifest)
            with self.assertRaises(FileExistsError):
                archive_result(folder)


if __name__ == "__main__":
    unittest.main(verbosity=2)
