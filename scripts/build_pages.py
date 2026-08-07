#!/usr/bin/env python3
"""Build the PrecisionBench static GitHub Pages site from committed results."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
from typing import Any


ROOT = pathlib.Path(__file__).resolve().parents[1]
SITE = ROOT / "site"


def load_json(path: pathlib.Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def finite_positive(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def result_bundle(metadata_path: pathlib.Path, results_root: pathlib.Path) -> dict[str, Any]:
    bundle = metadata_path.parent
    metadata = load_json(metadata_path)
    report = load_json(bundle / "report.json")
    if metadata.get("public_schema_version") != 1:
        raise ValueError(f"{metadata_path}: unsupported public schema")
    if metadata.get("publication_consent") is not True:
        raise ValueError(f"{metadata_path}: publication consent is absent")
    if report.get("schema_version") != 1 or report.get("status") != "completed":
        raise ValueError(f"{bundle / 'report.json'}: assessment is not completed schema v1")
    cases = report.get("cases")
    if not isinstance(cases, list):
        raise ValueError(f"{bundle / 'report.json'}: cases must be an array")
    public_cases = []
    for case in cases:
        if not isinstance(case, dict) or case.get("status") != "completed":
            continue
        if not finite_positive(case.get("metric_value")) or not finite_positive(case.get("median_wall_ms")):
            raise ValueError(f"{bundle / 'report.json'}: completed case has invalid metrics")
        public_cases.append({key: case.get(key) for key in (
            "id", "category", "result_group", "backend", "workload", "workload_size",
            "device_group", "storage_datatype", "compute_datatype", "accumulator_datatype",
            "metric_value", "metric_unit", "median_wall_ms", "coefficient_of_variation",
            "samples", "stop_reason",
        )})
    if not public_cases:
        raise ValueError(f"{bundle / 'report.json'}: no completed cases")
    hardware = report.get("hardware", {})
    relative = bundle.relative_to(results_root).as_posix()
    return {
        "id": metadata.get("device_label"),
        "chip": metadata.get("chip_or_cpu"),
        "memory_bytes": metadata.get("memory_bytes"),
        "tool_version": metadata.get("precisionbench_tool_version"),
        "profile": metadata.get("profile"),
        "source_path": f"results/{relative}",
        "generated_unix_seconds": report.get("generated_unix_seconds"),
        "operating_system": hardware.get("operating_system"),
        "architecture": hardware.get("architecture"),
        "execution_context": hardware.get("execution_context"),
        "summary": report.get("summary"),
        "cases": public_cases,
    }


def build(output: pathlib.Path, results_root: pathlib.Path) -> dict[str, Any]:
    output = output.resolve()
    protected = {path.resolve() for path in (ROOT, SITE, results_root, pathlib.Path("/"))}
    if output in protected:
        raise ValueError(f"refusing to replace protected output path: {output}")
    if output.exists():
        shutil.rmtree(output)
    shutil.copytree(SITE, output)
    metadata_files = sorted(results_root.glob("**/metadata.json")) if results_root.is_dir() else []
    devices = [result_bundle(path, results_root) for path in metadata_files]
    if not devices:
        raise ValueError(f"{results_root}: no publishable benchmark results")
    payload = {
        "schema_version": 1,
        "release": os.environ.get("GITHUB_REF_NAME", "local-preview"),
        "revision": os.environ.get("GITHUB_SHA", "local"),
        "repository_url": "https://github.com/kingfs/PrecisionBench",
        "devices": devices,
    }
    (output / "data.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=pathlib.Path, default=ROOT / "public")
    parser.add_argument("--results", type=pathlib.Path, default=ROOT / "results")
    args = parser.parse_args()
    payload = build(args.output.resolve(), args.results.resolve())
    print(f"built {args.output}: {len(payload['devices'])} device result set(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
