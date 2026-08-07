from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest


SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "verify_macos_archives.py"
SPEC = importlib.util.spec_from_file_location("archive_verifier", SCRIPT)
assert SPEC and SPEC.loader
VERIFIER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = VERIFIER
SPEC.loader.exec_module(VERIFIER)


def write_json(path: pathlib.Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def context() -> dict[str, object]:
    return {
        "power_source": {"status": "observed", "value": "AC Power", "source": "fixture", "reason": "observed"},
        "low_power_mode": {"status": "observed", "value": False, "source": "fixture", "reason": "observed"},
    }


def make_report(chip: str, workload: str, version: str = "0.1.0") -> dict[str, object]:
    report: dict[str, object] = {
        "metadata": {"schema_version": 8, "tool_version": version, "unix_timestamp_seconds": 1},
        "hardware": {"chip_or_cpu": chip, "execution_context": context()},
        "workload": {"kind": workload},
        "backend": {"activation_datatype": "FP16"},
        "statistics": {"count": 2, "median_ms": 1.05},
        "samples_ms": [1.0, 1.1],
    }
    report["workload"]["measured_runs"] = 2
    if workload == "streaming-bandwidth":
        report["validation"] = {"status": "passed", "method": "fixture sentinel"}
        report["device_samples_ms"] = [0.8, 0.9]
        report["device_statistics"] = {"count": 2, "median_ms": 0.85}
    else:
        report["validation"] = {"checked_elements": 1, "max_absolute_error": 0.0,
                                "max_relative_error": 0.0, "rmse": 0.0}
        if workload != "decode":
            report["device_samples_ms"] = []
            report["device_statistics"] = None
    if workload in {"dense-gemm", "decode-gemm", "end-to-end-metal-gemm"}:
        report["workload"].update({
            "algorithmic_operation_semantics": "fixture operations",
            "operation_rate_unit": "equivalent GFLOP/s",
        })
    return report


def make_archive(root: pathlib.Path, chip: str, revision: str = "a" * 40) -> pathlib.Path:
    root.mkdir()
    (root / "logs").mkdir()
    (root / "reports").mkdir()
    write_json(root / "environment.json", {
        "chip": {"exit_code": 0, "stdout": chip, "stderr": "", "command": ["sysctl"]},
        "git_revision": {"exit_code": 0, "stdout": revision, "stderr": "", "command": ["git"]},
        "git_status": {"exit_code": 0, "stdout": "", "stderr": "", "command": ["git"]},
        "uname": {"exit_code": 0, "stdout": "Darwin fixture arm64", "stderr": "", "command": ["uname"]},
        "macos": {"exit_code": 0, "stdout": "ProductVersion: 15.0", "stderr": "", "command": ["sw_vers"]},
    })
    write_json(root / "info.json", {
        "chip_or_cpu": chip, "architecture": "aarch64", "operating_system": "macOS fixture",
        "execution_context": context(),
        "metal": {"name": "Apple fixture GPU", "registry_id": 1,
                  "supported_families": ["apple8"],
                  "bf16": {
                      "shader_type": {"status": "supported", "reason": "fixture probe"},
                      "native_matrix_arithmetic": {"status": "unknown", "reason": "not inferred"},
                  }},
    })
    case_records = []
    for case_id, (report_path, workload) in VERIFIER.required_cases().items():
        record = {"id": case_id, "status": "passed", "exit_code": 0,
                  "report": report_path, "expected_workload": workload}
        if case_id == "metal-standard-float-special-values":
            record["command"] = ["cargo", "test", "--locked", "--release", "--all-features",
                                 "special_values_follow_ieee_policy_on_odd_shape", "--", "--nocapture"]
        case_records.append(record)
        if report_path:
            report = make_report(chip, workload)
            if case_id.startswith("odd-gemm-"):
                report["workload"].update({"m": 7, "n": 9, "k": 35})
                report["backend"]["requested"] = case_id.removeprefix("odd-gemm-")
                limit = 4096 if report["backend"]["requested"] == "cpu-w8a16" else 64
                report["validation"]["checked_elements"] = min(7 * 9, limit)
            elif case_id.startswith("smoke-4096-gemm-"):
                report["workload"].update({"m": 4096, "n": 4096, "k": 4096})
                report["backend"]["requested"] = case_id.removeprefix("smoke-4096-gemm-")
                limit = 4096 if report["backend"]["requested"] == "cpu-w8a16" else 64
                report["validation"]["checked_elements"] = limit
            elif case_id == "odd-end-to-end-metal-fp32":
                report["workload"].update({"m": 7, "n": 9, "k": 35})
                report["backend"]["requested"] = "metal-fp32"
                report["validation"]["checked_elements"] = 63
                report["device_timing_status"] = "unavailable-or-incomplete-command-buffer-timestamps"
            elif case_id.startswith("bandwidth-metal-"):
                report["workload"]["operation"] = case_id.removeprefix("bandwidth-metal-")
                report["backend"]["name"] = "metal-streaming"
            elif case_id.startswith("decode-"):
                report["workload"]["format"] = case_id.removeprefix("decode-")
                report["workload"]["logical_elements"] = 768
                report["validation"]["checked_elements"] = 768
            write_json(root / report_path, report)
    special = "metal-standard-float-special-values"
    (root / "logs" / f"{special}.stdout").write_text(
        "test backend::metal::tests::fp32_special_values_follow_ieee_policy_on_odd_shape ... ok\n"
        "test backend::metal::tests::fp16_special_values_follow_ieee_policy_on_odd_shape ... ok\n"
        "test backend::metal::tests::bf16_conversion_special_values_follow_ieee_policy_on_odd_shape ... ok\n"
        "test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 76 filtered out\n",
        encoding="utf-8",
    )
    (root / "logs" / f"{special}.stderr").write_text("", encoding="utf-8")
    write_json(root / "manifest.json", {
        "protocol_version": 2, "platform_verified": True, "profile": "full",
        "status": "passed", "unsupported_is_success": False,
        "summary": {"passed": len(case_records), "unsupported": 0, "failed": 0, "not-run": 0},
        "cases": case_records,
    })
    return root


class ArchiveVerifierTests(unittest.TestCase):
    def test_help_is_available_without_opening_archives(self) -> None:
        output = subprocess.run([sys.executable, SCRIPT, "--help"], text=True, capture_output=True)
        self.assertEqual(output.returncode, 0, output.stderr)
        self.assertIn("ARCHIVE ARCHIVE", output.stdout)

    def test_valid_pair_emits_human_and_json_success(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = pathlib.Path(temporary)
            older = make_archive(base / "older", "Apple M2 Max")
            newer = make_archive(base / "newer", "Apple M4 Pro")
            human = subprocess.run([sys.executable, SCRIPT, older, newer], text=True, capture_output=True)
            self.assertEqual(human.returncode, 0, human.stderr)
            self.assertIn("PASS", human.stdout)
            machine = subprocess.run([sys.executable, SCRIPT, older, newer, "--json"], text=True, capture_output=True)
            self.assertTrue(json.loads(machine.stdout)["passed"])

    def test_manifest_pass_does_not_hide_corrupt_report(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = pathlib.Path(temporary)
            older = make_archive(base / "older", "Apple M1")
            newer = make_archive(base / "newer", "Apple M3 Max")
            report = older / "reports" / "odd-gemm-metal.json"
            value = json.loads(report.read_text())
            value["samples_ms"] = []
            write_json(report, value)
            payload = VERIFIER.result_payload([VERIFIER.verify_archive(older), VERIFIER.verify_archive(newer)])
            self.assertFalse(payload["passed"])
            self.assertTrue(any("wall samples" in error for error in payload["errors"]))

    def test_unknown_chip_and_revision_mismatch_fail_pair(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = pathlib.Path(temporary)
            older = make_archive(base / "older", "unknown", "a" * 40)
            newer = make_archive(base / "newer", "Apple M4", "b" * 40)
            payload = VERIFIER.result_payload([VERIFIER.verify_archive(older), VERIFIER.verify_archive(newer)])
            self.assertFalse(payload["passed"])
            self.assertTrue(any("M1/M2" in error for error in payload["errors"]))
            self.assertTrue(any("same successfully observed Git revision" in error for error in payload["errors"]))

    def test_partial_device_timing_and_missing_validation_fail(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = pathlib.Path(temporary)
            older = make_archive(base / "older", "Apple M2")
            newer = make_archive(base / "newer", "Apple M3")
            report = newer / "reports" / "bandwidth-metal-read.json"
            value = json.loads(report.read_text())
            value["device_samples_ms"] = [0.8]
            del value["validation"]
            write_json(report, value)
            payload = VERIFIER.result_payload([VERIFIER.verify_archive(older), VERIFIER.verify_archive(newer)])
            self.assertFalse(payload["passed"])
            self.assertTrue(any("one-to-one" in error for error in payload["errors"]))
            self.assertTrue(any("validation" in error for error in payload["errors"]))

    def test_special_value_filter_must_run_at_least_one_test(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = pathlib.Path(temporary)
            older = make_archive(base / "older", "Apple M2")
            newer = make_archive(base / "newer", "Apple M3")
            special = newer / "logs" / "metal-standard-float-special-values.stdout"
            special.write_text(
                "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 79 filtered out\n",
                encoding="utf-8",
            )
            payload = VERIFIER.result_payload([VERIFIER.verify_archive(older), VERIFIER.verify_archive(newer)])
            self.assertFalse(payload["passed"])
            self.assertTrue(any("all three" in error for error in payload["errors"]))

    def test_info_must_be_structured_metal_and_bf16_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = pathlib.Path(temporary)
            older = make_archive(base / "older", "Apple M1")
            newer = make_archive(base / "newer", "Apple M4")
            write_json(older / "info.json", [])
            info = json.loads((newer / "info.json").read_text())
            del info["metal"]["bf16"]
            write_json(newer / "info.json", info)
            payload = VERIFIER.result_payload([VERIFIER.verify_archive(older), VERIFIER.verify_archive(newer)])
            self.assertFalse(payload["passed"])
            self.assertTrue(any("root must" in error for error in payload["errors"]))
            self.assertTrue(any("BF16 probe" in error for error in payload["errors"]))

    def test_execution_context_changes_fail_within_and_across_archives(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = pathlib.Path(temporary)
            older = make_archive(base / "older", "Apple M2")
            newer = make_archive(base / "newer", "Apple M3")
            report_path = older / "reports" / "odd-gemm-metal.json"
            report = json.loads(report_path.read_text())
            report["hardware"]["execution_context"]["power_source"]["value"] = "Battery Power"
            write_json(report_path, report)
            payload = VERIFIER.result_payload([VERIFIER.verify_archive(older), VERIFIER.verify_archive(newer)])
            self.assertFalse(payload["passed"])
            self.assertTrue(any("changed within" in error for error in payload["errors"]))

            # Restore the first archive, then make every observation in the second
            # archive consistently different. This isolates pair compatibility.
            report["hardware"]["execution_context"]["power_source"]["value"] = "AC Power"
            write_json(report_path, report)
            info = json.loads((newer / "info.json").read_text())
            info["execution_context"]["power_source"]["value"] = "Battery Power"
            write_json(newer / "info.json", info)
            for report_file in (newer / "reports").glob("*.json"):
                value = json.loads(report_file.read_text())
                value["hardware"]["execution_context"]["power_source"]["value"] = "Battery Power"
                write_json(report_file, value)
            payload = VERIFIER.result_payload([VERIFIER.verify_archive(older), VERIFIER.verify_archive(newer)])
            self.assertFalse(payload["passed"])
            self.assertTrue(any("incompatible observed" in error for error in payload["errors"]))

    def test_validation_coverage_and_pinned_fused_tolerance_are_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = pathlib.Path(temporary)
            older = make_archive(base / "older", "Apple M2")
            newer = make_archive(base / "newer", "Apple M4")
            no_coverage = older / "reports" / "odd-gemm-metal.json"
            value = json.loads(no_coverage.read_text())
            value["validation"]["checked_elements"] = 0
            write_json(no_coverage, value)
            excessive = newer / "reports" / "odd-gemm-metal-w4a16.json"
            value = json.loads(excessive.read_text())
            value["validation"]["max_absolute_error"] = 1.0
            value["validation"]["rmse"] = 0.5
            write_json(excessive, value)
            payload = VERIFIER.result_payload([VERIFIER.verify_archive(older), VERIFIER.verify_archive(newer)])
            self.assertFalse(payload["passed"])
            self.assertTrue(any("positive integer" in error for error in payload["errors"]))
            self.assertTrue(any("pinned acceptance tolerance" in error for error in payload["errors"]))

    def test_device_fields_and_end_to_end_status_are_required(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = pathlib.Path(temporary)
            older = make_archive(base / "older", "Apple M1")
            newer = make_archive(base / "newer", "Apple M3")
            missing = older / "reports" / "odd-gemm-metal.json"
            value = json.loads(missing.read_text())
            del value["device_samples_ms"]
            del value["device_statistics"]
            write_json(missing, value)
            end_to_end = newer / "reports" / "odd-end-to-end-metal-fp32.json"
            value = json.loads(end_to_end.read_text())
            value["device_timing_status"] = "complete-command-buffer-timestamps"
            write_json(end_to_end, value)
            payload = VERIFIER.result_payload([VERIFIER.verify_archive(older), VERIFIER.verify_archive(newer)])
            self.assertFalse(payload["passed"])
            self.assertTrue(any("missing device_samples_ms" in error for error in payload["errors"]))
            self.assertTrue(any("device_timing_status" in error for error in payload["errors"]))


if __name__ == "__main__":
    unittest.main()
