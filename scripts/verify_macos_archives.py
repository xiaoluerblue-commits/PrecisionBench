#!/usr/bin/env python3
"""Offline verification of the two PrecisionBench macOS protocol-v2 archives.

This verifier treats reports, logs, and observed environment probes as the
evidence.  A manifest saying ``passed`` is necessary, but is never sufficient.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys
from dataclasses import dataclass, field
from typing import Any


PROTOCOL_VERSION = 2
REPORT_SCHEMA_VERSION = 8
GEMM_BACKENDS = (
    "cpu-w8a16", "accelerate", "mps", "metal", "metal-fp16",
    "metal-bf16-fp32", "metal-w4a16", "metal-w8a8", "metal-mxfp4",
    "metal-iq2-xxs", "metal-iq3-xxs",
)
DECODE_GEMM_BACKENDS = {
    "cpu-w8a16", "metal-w4a16", "metal-mxfp4", "metal-iq2-xxs",
    "metal-iq3-xxs",
}


def required_cases() -> dict[str, tuple[str | None, str | None]]:
    """Return case id -> (report path, expected workload), pinned for protocol v2."""
    result: dict[str, tuple[str | None, str | None]] = {"info": (None, None)}
    for backend in GEMM_BACKENDS:
        workload = "decode-gemm" if backend in DECODE_GEMM_BACKENDS else "dense-gemm"
        result[f"odd-gemm-{backend}"] = (f"reports/odd-gemm-{backend}.json", workload)
    result["odd-end-to-end-metal-fp32"] = (
        "reports/odd-end-to-end-metal-fp32.json", "end-to-end-metal-gemm",
    )
    for operation in ("read", "write", "copy"):
        result[f"bandwidth-metal-{operation}"] = (
            f"reports/bandwidth-metal-{operation}.json", "streaming-bandwidth",
        )
    for fmt in ("w4a16", "mxfp4", "iq2-xxs", "iq3-xxs"):
        result[f"decode-{fmt}"] = (f"reports/decode-{fmt}.json", "decode")
    result["metal-standard-float-special-values"] = (None, None)
    for backend in GEMM_BACKENDS:
        workload = "decode-gemm" if backend in DECODE_GEMM_BACKENDS else "dense-gemm"
        result[f"smoke-4096-gemm-{backend}"] = (
            f"reports/smoke-4096-gemm-{backend}.json", workload,
        )
    return result


@dataclass
class ArchiveEvidence:
    path: pathlib.Path
    chip: str | None = None
    chip_class: str | None = None
    git_revision: str | None = None
    tool_version: str | None = None
    observed_context: dict[str, set[str]] = field(
        default_factory=lambda: {"power_source": set(), "low_power_mode": set()}
    )
    errors: list[str] = field(default_factory=list)

    def fail(self, message: str) -> None:
        self.errors.append(message)


def load_json(path: pathlib.Path, evidence: ArchiveEvidence, label: str) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        evidence.fail(f"{label}: missing or invalid JSON ({error})")
        return None


def nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def finite_samples(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(item, (int, float)) and not isinstance(item, bool)
                and math.isfinite(item) and item > 0 for item in value)
    )


def interpolated_median(samples: list[float]) -> float:
    ordered = sorted(samples)
    rank = 0.5 * (len(ordered) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


def validate_statistics(value: Any, samples: list[float], label: str,
                        evidence: ArchiveEvidence) -> None:
    if not isinstance(value, dict):
        evidence.fail(f"{label}: missing statistics object")
        return
    if value.get("count") != len(samples):
        evidence.fail(f"{label}: statistics.count does not match raw samples")
    median = value.get("median_ms")
    if (not isinstance(median, (int, float)) or isinstance(median, bool)
            or not math.isfinite(median)
            or not math.isclose(median, interpolated_median(samples), rel_tol=1e-12, abs_tol=1e-12)):
        evidence.fail(f"{label}: statistics.median_ms does not match raw samples")


def validate_context(payload: dict[str, Any], label: str, evidence: ArchiveEvidence) -> None:
    hardware = payload.get("hardware", payload)
    if not isinstance(hardware, dict):
        evidence.fail(f"{label}: missing hardware object")
        return
    context = hardware.get("execution_context")
    if not isinstance(context, dict):
        evidence.fail(f"{label}: missing hardware.execution_context")
        return
    for name in ("power_source", "low_power_mode"):
        observation = context.get(name)
        if not isinstance(observation, dict):
            evidence.fail(f"{label}: missing execution-context {name} observation")
            continue
        status = observation.get("status")
        if status not in ("observed", "unknown"):
            evidence.fail(f"{label}: invalid {name} observation status {status!r}")
        if not nonempty_string(observation.get("source")):
            evidence.fail(f"{label}: {name} observation has no source")
        if not nonempty_string(observation.get("reason")):
            evidence.fail(f"{label}: {name} observation has no reason")
        if status == "observed" and "value" not in observation:
            evidence.fail(f"{label}: observed {name} has no value")
        elif status == "observed":
            evidence.observed_context[name].add(
                json.dumps(observation["value"], sort_keys=True)
            )


def validate_validation(value: Any, workload: str, label: str,
                        evidence: ArchiveEvidence, report: dict[str, Any]) -> None:
    if not isinstance(value, dict):
        evidence.fail(f"{label}: missing structured validation evidence")
        return
    # Numerical workloads report the three error metrics. Streaming workloads
    # Streaming paths serialize the backend-specific sentinel/checksum outcome
    # rather than inventing floating-point error metrics.
    if workload == "streaming-bandwidth":
        if value.get("status") != "passed" or not nonempty_string(value.get("method")):
            evidence.fail(f"{label}: streaming validation must record passed status and method")
        return
    checked = value.get("checked_elements")
    if not isinstance(checked, int) or isinstance(checked, bool) or checked <= 0:
        evidence.fail(f"{label}: validation.checked_elements must be a positive integer")
    for key in ("max_absolute_error", "max_relative_error", "rmse"):
        item = value.get(key)
        if (not isinstance(item, (int, float)) or isinstance(item, bool)
                or not math.isfinite(item) or item < 0):
            evidence.fail(f"{label}: invalid validation field {key}")
    maximum = value.get("max_absolute_error")
    rmse = value.get("rmse")
    if (isinstance(maximum, (int, float)) and isinstance(rmse, (int, float))
            and math.isfinite(maximum) and math.isfinite(rmse) and rmse > maximum):
        evidence.fail(f"{label}: validation RMSE cannot exceed maximum absolute error")

    report_workload = report.get("workload", {})
    backend = report.get("backend", {})
    if workload == "decode":
        expected_checked = report_workload.get("logical_elements")
        if checked != expected_checked or maximum != 0 or value.get("max_relative_error") != 0 or rmse != 0:
            evidence.fail(f"{label}: decode validation must cover every element exactly")
        return
    m, n, k = (report_workload.get(name) for name in ("m", "n", "k"))
    requested = backend.get("requested")
    if all(isinstance(item, int) and not isinstance(item, bool) and item > 0
           for item in (m, n, k)):
        sample_limit = 4096 if requested == "cpu-w8a16" else 64
        if checked != min(m * n, sample_limit):
            evidence.fail(f"{label}: validation.checked_elements does not match the backend sampling contract")
        exact = requested == "metal-w8a8"
        tolerance_factor = {
            "metal-w4a16": 2.0e-6,
            "metal-mxfp4": 2.0e-6,
            "metal-iq2-xxs": 4.0e-6,
            "metal-iq3-xxs": 4.0e-6,
        }.get(requested)
        if exact and any(value.get(key) != 0 for key in
                         ("max_absolute_error", "max_relative_error", "rmse")):
            evidence.fail(f"{label}: exact W8A8 validation contains non-zero error")
        if (tolerance_factor is not None and isinstance(maximum, (int, float))
                and maximum > tolerance_factor * k):
            evidence.fail(f"{label}: fused decode-GEMM error exceeds its pinned acceptance tolerance")


def validate_report(report: Any, expected_workload: str, label: str,
                    evidence: ArchiveEvidence) -> None:
    if not isinstance(report, dict):
        evidence.fail(f"{label}: report root is not an object")
        return
    metadata = report.get("metadata")
    if not isinstance(metadata, dict) or metadata.get("schema_version") != REPORT_SCHEMA_VERSION:
        evidence.fail(f"{label}: report is not schema v{REPORT_SCHEMA_VERSION}")
    else:
        version = metadata.get("tool_version")
        if not nonempty_string(version):
            evidence.fail(f"{label}: metadata.tool_version is absent")
        elif evidence.tool_version is None:
            evidence.tool_version = version
        elif evidence.tool_version != version:
            evidence.fail(f"{label}: tool version {version!r} differs from archive version {evidence.tool_version!r}")

    wall = report.get("samples_ms")
    if not finite_samples(wall):
        evidence.fail(f"{label}: wall samples must be non-empty, finite, and positive")
        wall = []
    else:
        validate_statistics(report.get("statistics"), wall, label, evidence)
    device_present = "device_samples_ms" in report
    device = report.get("device_samples_ms", [])
    if expected_workload != "decode" and not device_present:
        evidence.fail(f"{label}: schema-v{REPORT_SCHEMA_VERSION} report is missing device_samples_ms")
    if device_present:
        if not isinstance(device, list):
            evidence.fail(f"{label}: device_samples_ms is not an array")
        elif device and (not finite_samples(device) or len(device) != len(wall)):
            evidence.fail(f"{label}: device samples must be empty or finite, positive, and one-to-one with wall samples")
        statistics_present = report.get("device_statistics") is not None
        if isinstance(device, list) and bool(device) != statistics_present:
            evidence.fail(f"{label}: device statistics and device samples violate all-or-none semantics")
        if isinstance(device, list) and device and finite_samples(device):
            validate_statistics(report.get("device_statistics"), device, f"{label} device", evidence)
    if expected_workload == "end-to-end-metal-gemm":
        timing_status = report.get("device_timing_status")
        expected_status = (
            "complete-command-buffer-timestamps"
            if isinstance(device, list) and bool(device)
            else "unavailable-or-incomplete-command-buffer-timestamps"
        )
        if timing_status != expected_status:
            evidence.fail(f"{label}: device_timing_status disagrees with device samples")

    workload = report.get("workload")
    actual = workload.get("kind") if isinstance(workload, dict) else None
    if actual != expected_workload:
        evidence.fail(f"{label}: workload {actual!r} does not match {expected_workload!r}")
    if expected_workload in {"dense-gemm", "decode-gemm", "end-to-end-metal-gemm"}:
        if not isinstance(workload, dict):
            pass
        else:
            if not nonempty_string(workload.get("algorithmic_operation_semantics")):
                evidence.fail(f"{label}: missing operation semantics")
            if not nonempty_string(workload.get("operation_rate_unit")):
                evidence.fail(f"{label}: missing operation-rate unit")
        backend = report.get("backend")
        if not isinstance(backend, dict) or not nonempty_string(backend.get("activation_datatype")):
            evidence.fail(f"{label}: missing structural activation datatype")

    if isinstance(workload, dict):
        measured_runs = workload.get("measured_runs")
        if (not isinstance(measured_runs, int) or isinstance(measured_runs, bool)
                or measured_runs != len(wall)):
            evidence.fail(f"{label}: workload.measured_runs does not match raw wall samples")

    validate_validation(report.get("validation"), expected_workload, label, evidence, report)
    validate_context(report, label, evidence)

    hardware = report.get("hardware")
    report_chip = hardware.get("chip_or_cpu") if isinstance(hardware, dict) else None
    if evidence.chip is not None and report_chip != evidence.chip:
        evidence.fail(f"{label}: report chip {report_chip!r} differs from observed sysctl chip {evidence.chip!r}")


def observed_probe(environment: Any, name: str, evidence: ArchiveEvidence) -> str | None:
    probe = environment.get(name) if isinstance(environment, dict) else None
    if not isinstance(probe, dict) or probe.get("exit_code") != 0 or not nonempty_string(probe.get("stdout")):
        evidence.fail(f"environment.{name}: probe was not successfully observed")
        return None
    return probe["stdout"].strip()


def classify_chip(chip: str) -> str | None:
    match = re.fullmatch(r"Apple M([1-4])(?:\s+.*)?", chip.strip(), flags=re.IGNORECASE)
    if match is None:
        return None
    return "m1-m2" if match.group(1) in {"1", "2"} else "m3-m4"


def verify_archive(path: pathlib.Path) -> ArchiveEvidence:
    evidence = ArchiveEvidence(path=path)
    manifest = load_json(path / "manifest.json", evidence, "manifest")
    environment = load_json(path / "environment.json", evidence, "environment")
    info = load_json(path / "info.json", evidence, "info")
    if not isinstance(manifest, dict):
        return evidence

    expected_header = {
        "protocol_version": PROTOCOL_VERSION,
        "platform_verified": True,
        "profile": "full",
        "status": "passed",
        "unsupported_is_success": False,
    }
    for key, expected in expected_header.items():
        if manifest.get(key) != expected:
            evidence.fail(f"manifest.{key} must be {expected!r}, got {manifest.get(key)!r}")

    chip = observed_probe(environment, "chip", evidence)
    if chip is not None:
        evidence.chip = chip
        evidence.chip_class = classify_chip(chip)
        if evidence.chip_class is None:
            evidence.fail(f"environment.chip is not observed Apple M1/M2/M3/M4 evidence: {chip!r}")
    evidence.git_revision = observed_probe(environment, "git_revision", evidence)
    if evidence.git_revision is not None and re.fullmatch(r"[0-9a-fA-F]{40,64}", evidence.git_revision) is None:
        evidence.fail("environment.git_revision is not a full hexadecimal object id")
    uname = observed_probe(environment, "uname", evidence)
    if uname is not None and ("Darwin" not in uname or "arm64" not in uname):
        evidence.fail("environment.uname does not independently show Darwin arm64")
    observed_probe(environment, "macos", evidence)
    git_status = environment.get("git_status") if isinstance(environment, dict) else None
    if not isinstance(git_status, dict) or git_status.get("exit_code") != 0:
        evidence.fail("environment.git_status probe did not succeed")
    elif git_status.get("stdout") != "":
        evidence.fail("archive was produced from a dirty Git worktree")

    if not isinstance(info, dict):
        evidence.fail("info: root must be a structured hardware object")
    else:
        validate_context(info, "info", evidence)
        info_chip = info.get("chip_or_cpu")
        if evidence.chip is not None and info_chip != evidence.chip:
            evidence.fail(f"info chip {info_chip!r} differs from observed sysctl chip {evidence.chip!r}")
        if info.get("architecture") != "aarch64":
            evidence.fail("info: architecture is not aarch64")
        if not nonempty_string(info.get("operating_system")):
            evidence.fail("info: operating_system is absent")
        metal = info.get("metal")
        if not isinstance(metal, dict):
            evidence.fail("info: successful full archive has no Metal device evidence")
        else:
            if not nonempty_string(metal.get("name")):
                evidence.fail("info: Metal device has no name")
            if (not isinstance(metal.get("registry_id"), int)
                    or isinstance(metal.get("registry_id"), bool)
                    or metal.get("registry_id") < 0):
                evidence.fail("info: Metal device has no valid registry-id observation")
            families = metal.get("supported_families")
            if not isinstance(families, list) or not families or not all(nonempty_string(item) for item in families):
                evidence.fail("info: Metal device has no supported-family observations")
            bf16 = metal.get("bf16")
            if not isinstance(bf16, dict):
                evidence.fail("info: Metal device has no structured BF16 probe")
            else:
                for probe in ("shader_type", "native_matrix_arithmetic"):
                    observation = bf16.get(probe)
                    if (not isinstance(observation, dict)
                            or observation.get("status") not in ("supported", "unsupported", "unknown")
                            or not nonempty_string(observation.get("reason"))):
                        evidence.fail(f"info: BF16 {probe} observation is incomplete")

    cases_value = manifest.get("cases")
    if not isinstance(cases_value, list):
        evidence.fail("manifest.cases is not an array")
        return evidence
    indexed: dict[str, dict[str, Any]] = {}
    for case in cases_value:
        case_id = case.get("id") if isinstance(case, dict) else None
        if not nonempty_string(case_id):
            evidence.fail("manifest contains a case without a valid id")
        elif case_id in indexed:
            evidence.fail(f"manifest contains duplicate case {case_id!r}")
        else:
            indexed[case_id] = case

    required = required_cases()
    missing = sorted(set(required) - set(indexed))
    extra = sorted(set(indexed) - set(required))
    if missing:
        evidence.fail(f"manifest is missing required cases: {', '.join(missing)}")
    if extra:
        evidence.fail(f"manifest has cases outside protocol v2: {', '.join(extra)}")

    for case_id, (report_path, workload) in required.items():
        case = indexed.get(case_id)
        if case is None:
            continue
        if case.get("status") != "passed" or case.get("exit_code") != 0:
            evidence.fail(f"case {case_id}: must be passed with exit_code 0")
        if case.get("report") != report_path:
            evidence.fail(f"case {case_id}: report path does not match pinned protocol path")
        if case.get("expected_workload") != workload:
            evidence.fail(f"case {case_id}: expected_workload does not match pinned protocol")
        if report_path is not None and workload is not None:
            report = load_json(path / report_path, evidence, f"case {case_id}")
            if report is not None:
                validate_report(report, workload, f"case {case_id}", evidence)
                report_workload = report.get("workload", {})
                backend = report.get("backend", {})
                if case_id.startswith("odd-gemm-"):
                    expected_backend = case_id.removeprefix("odd-gemm-")
                    if [report_workload.get(key) for key in ("m", "n", "k")] != [7, 9, 35]:
                        evidence.fail(f"case {case_id}: report does not contain the required 7x9x35 odd shape")
                    if backend.get("requested") != expected_backend:
                        evidence.fail(f"case {case_id}: report backend does not match case id")
                elif case_id.startswith("smoke-4096-gemm-"):
                    expected_backend = case_id.removeprefix("smoke-4096-gemm-")
                    if [report_workload.get(key) for key in ("m", "n", "k")] != [4096, 4096, 4096]:
                        evidence.fail(f"case {case_id}: report does not contain the required 4096 square shape")
                    if backend.get("requested") != expected_backend:
                        evidence.fail(f"case {case_id}: report backend does not match case id")
                elif case_id == "odd-end-to-end-metal-fp32":
                    if [report_workload.get(key) for key in ("m", "n", "k")] != [7, 9, 35]:
                        evidence.fail(f"case {case_id}: report does not contain the required 7x9x35 odd shape")
                    if backend.get("requested") != "metal-fp32":
                        evidence.fail(f"case {case_id}: report backend is not metal-fp32")
                elif case_id.startswith("bandwidth-metal-"):
                    operation = case_id.removeprefix("bandwidth-metal-")
                    if report_workload.get("operation") != operation:
                        evidence.fail(f"case {case_id}: report operation does not match case id")
                    if not nonempty_string(backend.get("name")) or "metal" not in backend["name"].lower():
                        evidence.fail(f"case {case_id}: report does not identify a Metal backend")
                elif case_id.startswith("decode-"):
                    if report_workload.get("format") != case_id.removeprefix("decode-"):
                        evidence.fail(f"case {case_id}: report format does not match case id")
        elif case_id == "metal-standard-float-special-values":
            expected_command = [
                "cargo", "test", "--locked", "--release", "--all-features",
                "special_values_follow_ieee_policy_on_odd_shape", "--", "--nocapture",
            ]
            if case.get("command") != expected_command:
                evidence.fail(f"case {case_id}: command does not match the strict protocol-v2 gate")
            for suffix in ("stdout", "stderr"):
                log_path = path / "logs" / f"{case_id}.{suffix}"
                try:
                    text = log_path.read_text(encoding="utf-8")
                except OSError as error:
                    evidence.fail(f"case {case_id}: missing {suffix} log ({error})")
                    continue
                if re.search(r"unsupported|not supported|only available", text, re.IGNORECASE):
                    evidence.fail(f"case {case_id}: {suffix} log contains unsupported marker")
            stdout_path = path / "logs" / f"{case_id}.stdout"
            try:
                stdout = stdout_path.read_text(encoding="utf-8")
            except OSError:
                stdout = ""
            required_tests = (
                "fp32_special_values_follow_ieee_policy_on_odd_shape",
                "fp16_special_values_follow_ieee_policy_on_odd_shape",
                "bf16_conversion_special_values_follow_ieee_policy_on_odd_shape",
            )
            if (not all(test_name in stdout for test_name in required_tests)
                    or re.search(r"test result: ok\. 3 passed; 0 failed", stdout) is None):
                evidence.fail(f"case {case_id}: log does not prove all three filtered tests ran and passed")

    summary = manifest.get("summary")
    if not isinstance(summary, dict) or any(summary.get(name) != (len(required) if name == "passed" else 0)
                                            for name in ("passed", "unsupported", "failed", "not-run")):
        evidence.fail("manifest.summary does not describe exactly the passed full case set")
    for name, values in evidence.observed_context.items():
        if len(values) > 1:
            evidence.fail(f"execution context {name} changed within the archive")
    return evidence


def result_payload(archives: list[ArchiveEvidence]) -> dict[str, Any]:
    errors: list[str] = []
    for archive in archives:
        errors.extend(f"{archive.path}: {error}" for error in archive.errors)
    classes = [archive.chip_class for archive in archives]
    if sorted(value for value in classes if value is not None) != ["m1-m2", "m3-m4"]:
        errors.append("archive pair must contain exactly one observed M1/M2 and one observed M3/M4 machine")
    revisions = {archive.git_revision for archive in archives if archive.git_revision is not None}
    if len(revisions) != 1 or any(archive.git_revision is None for archive in archives):
        errors.append("archive pair must use the same successfully observed Git revision")
    versions = {archive.tool_version for archive in archives if archive.tool_version is not None}
    if len(versions) != 1 or any(archive.tool_version is None for archive in archives):
        errors.append("all reports in both archives must use one compatible tool version")
    for name in ("power_source", "low_power_mode"):
        pair_values = set().union(*(archive.observed_context[name] for archive in archives))
        if len(pair_values) > 1:
            errors.append(f"archive pair has incompatible observed execution context: {name}")
    return {
        "verifier_schema_version": 1,
        "protocol_version": PROTOCOL_VERSION,
        "passed": not errors,
        "archives": [
            {"path": str(item.path), "chip": item.chip, "chip_class": item.chip_class,
             "git_revision": item.git_revision, "tool_version": item.tool_version,
             "errors": item.errors}
            for item in archives
        ],
        "errors": errors,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs=2, type=pathlib.Path, metavar="ARCHIVE")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument("--export-json", type=pathlib.Path,
                        help="also write the verification result as JSON")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = result_payload([verify_archive(path) for path in args.archives])
    encoded = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.export_json is not None:
        args.export_json.write_text(encoded, encoding="utf-8")
    if args.json:
        print(encoded, end="")
    elif payload["passed"]:
        print("PASS: protocol-v2 full archives independently verified")
        for archive in payload["archives"]:
            print(f"  {archive['chip_class']}: {archive['chip']} ({archive['path']})")
        print(f"  git revision: {payload['archives'][0]['git_revision']}")
        print(f"  tool version: {payload['archives'][0]['tool_version']}")
    else:
        print(f"FAIL: {len(payload['errors'])} verification error(s)", file=sys.stderr)
        for error in payload["errors"]:
            print(f"  - {error}", file=sys.stderr)
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
