#!/usr/bin/env python3
"""Build the PrecisionBench static GitHub Pages site from committed results."""

from __future__ import annotations

import argparse
import hashlib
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


def catalog_file(bundle: pathlib.Path, relative_path: str) -> dict[str, Any]:
    """Return integrity metadata for a safe, bundle-relative regular file."""
    relative = pathlib.PurePosixPath(relative_path)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError(f"{bundle}: unsafe catalog file path: {relative_path}")
    path = bundle.joinpath(*relative.parts)
    try:
        path.resolve(strict=True).relative_to(bundle.resolve())
    except (FileNotFoundError, ValueError) as error:
        raise ValueError(f"{bundle}: catalog file is missing or outside bundle: {relative_path}") from error
    if not path.is_file():
        raise ValueError(f"{bundle}: catalog path is not a file: {relative_path}")
    contents = path.read_bytes()
    return {
        "path": relative.as_posix(),
        "sha256": hashlib.sha256(contents).hexdigest(),
        "size_bytes": len(contents),
    }


def catalog_assessment(
    metadata_path: pathlib.Path, results_root: pathlib.Path
) -> dict[str, Any]:
    bundle = metadata_path.parent
    metadata = load_json(metadata_path)
    report = load_json(bundle / "report.json")
    relative = bundle.relative_to(results_root).as_posix()

    file_names = [
        name for name in ("metadata.json", "report.json", "environment.json", "summary.md")
        if (bundle / name).is_file()
    ]
    cases = report.get("cases")
    if not isinstance(cases, list):
        raise ValueError(f"{bundle / 'report.json'}: cases must be an array")
    for case in cases:
        if not isinstance(case, dict) or case.get("status") != "completed":
            continue
        raw_report = case.get("raw_report")
        if not isinstance(raw_report, str) or not raw_report:
            raise ValueError(f"{bundle / 'report.json'}: completed case has no raw_report")
        raw_path = pathlib.PurePosixPath(raw_report)
        if raw_path.is_absolute() or ".." in raw_path.parts:
            raise ValueError(f"{bundle / 'report.json'}: unsafe raw_report path: {raw_report}")
        file_names.append(raw_report)

    # Sorting and de-duplication make the catalog byte-stable across runs.
    files = [catalog_file(bundle, name) for name in sorted(set(file_names))]
    assessment_id = metadata.get("assessment_id")
    if not isinstance(assessment_id, str) or not assessment_id:
        assessment_id = hashlib.sha256(relative.encode("utf-8")).hexdigest()
    return {
        "assessment_id": assessment_id,
        "device_label": metadata.get("device_label"),
        "tool_version": metadata.get("precisionbench_tool_version"),
        "assessment_schema_version": report.get("schema_version"),
        "profile": metadata.get("profile"),
        "generated_unix_seconds": report.get("generated_unix_seconds"),
        "source_path": f"results/{relative}",
        "files": files,
    }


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
    assessments = [catalog_assessment(path, results_root) for path in metadata_files]
    catalog = {
        "catalog_schema_version": 1,
        "repository_revision": os.environ.get("GITHUB_SHA", "local"),
        "assessments": assessments,
    }
    (output / "catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    # Publish only the integrity-listed public assessment files. The CLI resolves
    # these paths relative to catalog.json and verifies every byte before use.
    for assessment in assessments:
        relative_source = pathlib.PurePosixPath(assessment["source_path"])
        source = results_root.joinpath(*relative_source.parts[1:])
        destination = output / assessment["source_path"]
        for file in assessment["files"]:
            target = destination / file["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / file["path"], target)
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
