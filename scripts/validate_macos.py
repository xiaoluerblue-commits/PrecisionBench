#!/usr/bin/env python3
"""Run and archive the PrecisionBench Apple Silicon acceptance protocol."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import pathlib
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Sequence


GEMM_BACKENDS = (
    "cpu-w8a16",
    "accelerate",
    "mps",
    "metal",
    "metal-fp16",
    "metal-bf16-fp32",
    "metal-w4a16",
    "metal-w8a8",
    "metal-mxfp4",
    "metal-iq2-xxs",
    "metal-iq3-xxs",
)
DECODE_FORMATS = ("w4a16", "mxfp4", "iq2-xxs", "iq3-xxs")
BANDWIDTH_OPERATIONS = ("read", "write", "copy")
DECODE_GEMM_BACKENDS = {
    "cpu-w8a16", "metal-w4a16", "metal-mxfp4", "metal-iq2-xxs", "metal-iq3-xxs",
}


@dataclass(frozen=True)
class Case:
    case_id: str
    arguments: tuple[str, ...]
    report_name: str | None
    purpose: str
    expected_workload: str | None = None
    program: str = "precision-bench"
    classify_unsupported: bool = True


def cases(profile: str, bandwidth_bytes: int) -> list[Case]:
    result = [Case("info", ("info", "--json"), None, "hardware and BF16 capability probe")]
    common = ("--warmup", "1", "--min-runs", "2", "--min-duration", "0", "--max-runs", "2")
    for backend in GEMM_BACKENDS:
        result.append(Case(
            f"odd-gemm-{backend}",
            ("gemm", "--backend", backend, "--m", "7", "--n", "9", "--k", "35", *common),
            f"odd-gemm-{backend}.json",
            "odd/non-tile correctness and timing",
            "decode-gemm" if backend in DECODE_GEMM_BACKENDS else "dense-gemm",
        ))
    result.append(Case(
        "odd-end-to-end-metal-fp32",
        ("end-to-end", "--backend", "metal-fp32", "--m", "7", "--n", "9", "--k", "35", *common),
        "odd-end-to-end-metal-fp32.json",
        "fresh host/shared resources, synchronized execution, readback, and odd-shape validation",
        "end-to-end-metal-gemm",
    ))
    for operation in BANDWIDTH_OPERATIONS:
        result.append(Case(
            f"bandwidth-metal-{operation}",
            ("bandwidth", "--backend", "metal", "--operation", operation, "--bytes", str(bandwidth_bytes), *common),
            f"bandwidth-metal-{operation}.json",
            "Metal streaming counted-traffic validation",
            "streaming-bandwidth",
        ))
    for fmt in DECODE_FORMATS:
        result.append(Case(
            f"decode-{fmt}",
            ("decode", "--format", fmt, "--elements", "768", *common),
            f"decode-{fmt}.json",
            "CPU packed-format decode reference",
            "decode",
        ))
    if profile == "full":
        result.append(Case(
            "metal-standard-float-special-values",
            (
                "test", "--locked", "--release", "--all-features",
                "special_values_follow_ieee_policy_on_odd_shape", "--", "--nocapture",
            ),
            None,
            "strict out-of-band FP32/FP16/BF16 Metal IEEE special-value tests",
            program="cargo",
            classify_unsupported=False,
        ))
        smoke = ("--warmup", "0", "--min-runs", "1", "--min-duration", "0", "--max-runs", "1")
        for backend in GEMM_BACKENDS:
            result.append(Case(
                f"smoke-4096-gemm-{backend}",
                ("gemm", "--backend", backend, "--m", "4096", "--n", "4096", "--k", "4096", *smoke),
                f"smoke-4096-gemm-{backend}.json",
                "single-run 4096 square allocation/execution smoke",
                "decode-gemm" if backend in DECODE_GEMM_BACKENDS else "dense-gemm",
            ))
    return result


def command_output(command: Sequence[str]) -> dict[str, object]:
    try:
        completed = subprocess.run(command, text=True, capture_output=True, check=False)
        return {"command": list(command), "exit_code": completed.returncode,
                "stdout": completed.stdout.strip(), "stderr": completed.stderr.strip()}
    except OSError as error:
        return {"command": list(command), "exit_code": None, "stdout": "", "stderr": str(error)}


def environment(binary: pathlib.Path, repository: pathlib.Path) -> dict[str, object]:
    probes = {
        "uname": ("uname", "-a"),
        "macos": ("sw_vers",),
        "chip": ("sysctl", "-n", "machdep.cpu.brand_string"),
        "memory_bytes": ("sysctl", "-n", "hw.memsize"),
        "archive_start_power_snapshot": ("pmset", "-g", "batt"),
        "xcode": ("xcodebuild", "-version"),
        "sdk": ("xcrun", "--sdk", "macosx", "--show-sdk-version"),
        "rustc": ("rustc", "--version", "--verbose"),
        "cargo": ("cargo", "--version"),
        "git_revision": ("git", "-C", str(repository), "rev-parse", "HEAD"),
        "git_status": ("git", "-C", str(repository), "status", "--short"),
    }
    result: dict[str, object] = {name: command_output(command) for name, command in probes.items()}
    if binary.is_file():
        result["binary"] = {
            "path": str(binary.resolve()),
            "sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            "bytes": binary.stat().st_size,
        }
    return result


def unsupported_text(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in (
        "unsupported", "not supported", "only available", "no system-default metal device",
    ))


def validate_report(path: pathlib.Path, expected_workload: str | None = None) -> str | None:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return f"missing or invalid report JSON: {error}"
    samples = report.get("samples_ms")
    if not isinstance(samples, list) or not samples:
        return "report has no authoritative wall samples"
    metadata = report.get("metadata")
    if not isinstance(metadata, dict) or metadata.get("schema_version") != 8:
        return "report schema_version is not supported schema v8"
    context_problem = validate_execution_context(report)
    if context_problem:
        return context_problem
    workload = report.get("workload")
    if not isinstance(workload, dict):
        return "report workload is not an object"
    workload_kind = workload.get("kind")
    if workload_kind not in {
        "dense-gemm", "decode-gemm", "decode", "streaming-bandwidth",
        "end-to-end-cpu-gemm", "end-to-end-metal-gemm",
    }:
        return f"report workload kind is absent or unknown: {workload_kind!r}"
    if expected_workload is not None and workload_kind != expected_workload:
        return f"report workload kind {workload_kind!r} does not match expected {expected_workload!r}"
    if workload_kind in {"dense-gemm", "decode-gemm"}:
        semantics = workload.get("algorithmic_operation_semantics")
        unit = workload.get("operation_rate_unit")
        if not isinstance(semantics, str) or not semantics:
            return "GEMM report has no explicit operation semantics"
        if not isinstance(unit, str) or not unit:
            return "GEMM report has no explicit operation-rate unit"
        backend = report.get("backend")
        if not isinstance(backend, dict):
            return "GEMM report backend is not an object"
        activation = backend.get("activation_datatype")
        if not isinstance(activation, str) or not activation:
            return "GEMM report has no structural activation datatype"
    validation = report.get("validation")
    if not isinstance(validation, dict):
        return "report has no structured validation evidence"
    if workload_kind == "streaming-bandwidth":
        if validation.get("status") != "passed" or not isinstance(validation.get("method"), str) or not validation["method"]:
            return "streaming report has no successful validation status and method"
    else:
        for key in ("max_absolute_error", "max_relative_error", "rmse"):
            value = validation.get(key)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
                return f"validation field {key} is absent or non-numeric"
    return None


def validate_execution_context(payload: dict[str, object]) -> str | None:
    hardware = payload.get("hardware", payload)
    if not isinstance(hardware, dict):
        return "report has no hardware object"
    context = hardware.get("execution_context")
    if not isinstance(context, dict):
        return "report has no hardware.execution_context evidence"
    for name in ("power_source", "low_power_mode"):
        observation = context.get(name)
        if not isinstance(observation, dict):
            return f"execution context has no {name} observation"
        status = observation.get("status")
        if status not in ("observed", "unknown"):
            return f"execution context {name} has invalid status"
        if not isinstance(observation.get("source"), str) or not observation["source"]:
            return f"execution context {name} has no evidence source"
        if not isinstance(observation.get("reason"), str) or not observation["reason"]:
            return f"execution context {name} has no evidence reason"
        if status == "observed" and "value" not in observation:
            return f"observed execution context {name} has no value"
    return None


def write_json(path: pathlib.Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def case_command(case: Case, binary: pathlib.Path) -> list[str]:
    if case.program == "precision-bench":
        return [str(binary), *case.arguments]
    if case.program == "cargo":
        return ["cargo", *case.arguments]
    raise ValueError(f"unknown case program: {case.program}")


def run_case(
    case: Case,
    binary: pathlib.Path,
    repository: pathlib.Path,
    archive: pathlib.Path,
    dry_run: bool,
) -> dict[str, object]:
    report_path = archive / "reports" / case.report_name if case.report_name else None
    command = case_command(case, binary)
    if report_path is not None:
        if case.program != "precision-bench":
            raise ValueError("only precision-bench cases may export reports")
        command.extend(("--export-json", str(report_path)))
    record: dict[str, object] = {
        "id": case.case_id, "purpose": case.purpose, "command": command,
        "report": str(report_path.relative_to(archive)) if report_path else None,
        "expected_workload": case.expected_workload,
    }
    if dry_run:
        record.update(status="not-run", exit_code=None, reason="dry-run plan; no hardware claim")
        return record
    record["started_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    started = time.monotonic()
    completed = subprocess.run(
        command, cwd=repository, text=True, capture_output=True, check=False,
    )
    record["duration_seconds"] = time.monotonic() - started
    (archive / "logs" / f"{case.case_id}.stdout").write_text(completed.stdout, encoding="utf-8")
    (archive / "logs" / f"{case.case_id}.stderr").write_text(completed.stderr, encoding="utf-8")
    record["exit_code"] = completed.returncode
    if case.case_id == "info" and completed.returncode == 0:
        try:
            info = json.loads(completed.stdout)
            problem = validate_execution_context(info)
            if problem:
                record.update(status="failed", reason=problem)
            else:
                write_json(archive / "info.json", info)
                record.update(status="passed", reason="structured capability and execution-context record archived")
        except json.JSONDecodeError as error:
            record.update(status="failed", reason=f"info output is not JSON: {error}")
    elif completed.returncode != 0:
        combined = completed.stdout + "\n" + completed.stderr
        status = (
            "unsupported"
            if case.classify_unsupported and unsupported_text(combined)
            else "failed"
        )
        record.update(status=status, reason=combined.strip()[-2000:] or f"exit {completed.returncode}")
    elif report_path is None:
        record.update(status="passed", reason="command completed")
    else:
        problem = validate_report(report_path, case.expected_workload)
        record.update(status="failed" if problem else "passed",
                      reason=problem or "validated report and raw wall samples archived")
    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("quick", "full"), default="full")
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument("--binary", type=pathlib.Path)
    parser.add_argument("--bandwidth-bytes", type=int, default=268_435_456)
    parser.add_argument("--dry-run", action="store_true", help="write a plan without executing hardware")
    parser.add_argument("--allow-non-macos-dry-run", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repository = pathlib.Path(__file__).resolve().parents[1]
    is_apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
    if not is_apple_silicon and not (args.dry_run and args.allow_non_macos_dry_run):
        print("refusing to claim Apple Silicon validation: requires Darwin arm64", file=sys.stderr)
        return 64
    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive = args.output or repository / "validation-artifacts" / timestamp
    archive.mkdir(parents=True, exist_ok=False)
    (archive / "logs").mkdir()
    (archive / "reports").mkdir()
    binary = args.binary or repository / "target" / "release" / "precision-bench"
    write_json(archive / "environment.json", environment(binary, repository))
    if not args.dry_run and args.binary is None:
        build = subprocess.run(("cargo", "build", "--locked", "--release", "--all-features"), cwd=repository,
                               text=True, capture_output=True, check=False)
        (archive / "logs" / "build.stdout").write_text(build.stdout, encoding="utf-8")
        (archive / "logs" / "build.stderr").write_text(build.stderr, encoding="utf-8")
        if build.returncode != 0:
            write_json(archive / "manifest.json", {"platform_verified": True, "status": "failed",
                       "reason": "release build failed", "build_exit_code": build.returncode})
            print(f"FAILED: release build; archive={archive}")
            return 1
        write_json(archive / "environment.json", environment(binary, repository))
    records = [run_case(case, binary, repository, archive, args.dry_run)
               for case in cases(args.profile, args.bandwidth_bytes)]
    counts = {status: sum(record["status"] == status for record in records)
              for status in ("passed", "unsupported", "failed", "not-run")}
    if args.dry_run:
        overall, exit_code = "not-run", 0
    elif counts["failed"]:
        overall, exit_code = "failed", 1
    elif counts["unsupported"]:
        overall, exit_code = "incomplete-unsupported", 2
    else:
        overall, exit_code = "passed", 0
    manifest = {
        "protocol_version": 2,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "platform_verified": bool(is_apple_silicon and not args.dry_run),
        "profile": args.profile,
        "status": overall,
        "summary": counts,
        "unsupported_is_success": False,
        "cases": records,
    }
    write_json(archive / "manifest.json", manifest)
    print(f"status={overall} passed={counts['passed']} unsupported={counts['unsupported']} "
          f"failed={counts['failed']} not-run={counts['not-run']}")
    for record in records:
        if record["status"] in ("unsupported", "failed"):
            print(f"[{record['status'].upper()}] {record['id']}: {record['reason']}")
    print(f"archive={archive}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
