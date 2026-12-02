"""Replay original-host linked summaries into manuscript tables.

Raw executable bindings are verified separately by run_cc_linked_replication.
This renderer checks complete declared panels and retains every measured value,
including serial controls and effects below the resolution criterion.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = ("maxabs-large-heavy", "moments-large-heavy", "bert-attention-s128")
NAMES = ("MaxAbs window", "Moments", "BERT attention")
TARGETS = ("wrapped_reduce-window", "multiply_reduce_fusion", "bitcast_reduce_fusion")


def read(host):
    result = json.loads((ROOT / f"results/cc2027/partition/linked-original-{host}-20261202.json").read_text())
    assert result["status"] == "complete"
    assert result["counts"] == {
        "capture": {"complete_processes": 15, "timed_executables": 30, "timing_samples": 3200},
        "main": {"complete_processes": 15, "timed_executables": 65, "timing_samples": 4640},
    }
    assert set(result["case_results"]) == set(CASES)
    return result


def us(value):
    return f"{value / 1000:.2f}"


def main():
    main_rows, control_rows, process_rows = [], [], []
    statuses = {"resolved": "Resolved", "completed_unresolved": "Unresolved",
                "already_serial_control": "Serial"}
    for host in ("amd", "intel"):
        result = read(host)
        for case, name, target in zip(CASES, NAMES, TARGETS):
            row = result["case_results"][case]
            effect = row["targets"][target]
            assert len(effect["paired_ns"]) == 5
            assert effect["changed_functions_per_process"] == [1] * 5
            assert effect["changed_objects_per_process"] == [1] * 5
            assert all(effect["global_changed_non_target_functions"])
            main_rows.append(" & ".join((host.upper() if host == "amd" else "Intel", name,
                us(effect["median_ns"]), us(effect["residual_median_ns"]),
                us(row["alias_floor_ns"]), statuses[effect["status"]])) + r"\\")
            capture = result["panels"]["capture"][case]
            assert capture["captured_objects_in_plain_executable"]
            control_rows.append(" & ".join((host.upper() if host == "amd" else "Intel", name,
                us(row["native_repeat"]["median_ns"]), us(row["alias_floor_ns"]),
                us(capture["effect_ns"]), us(capture["alias_floor_ns"]),
                "Yes" if capture["timing_difference_above_floor"] else "No")) + r"\\")
            for target_name, target_row in row["targets"].items():
                label = "MaxAbs terminal" if target_name == "wrapped_reduce" else name
                assert len(target_row["paired_ns"]) == 5
                process_rows.append(" & ".join((host.upper() if host == "amd" else "Intel", label,
                    *(us(v) for v in target_row["paired_ns"]), statuses[target_row["status"]])) + r"\\")
    for name, rows in (("main", main_rows), ("controls", control_rows), ("processes", process_rows)):
        (ROOT / f"paper/cc2027_linked_{name}.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")


if __name__ == "__main__":
    main()
