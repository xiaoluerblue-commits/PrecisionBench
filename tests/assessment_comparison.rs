use std::{fs, path::Path, process::Command};

use sha2::{Digest, Sha256};

fn binary() -> Command {
    Command::new(env!("CARGO_BIN_EXE_precision-bench"))
}

fn assessment_with_context(
    root: &Path,
    chip: &str,
    memory_gib: u64,
    metric: f64,
    execution_context: serde_json::Value,
) {
    fs::create_dir_all(root.join("raw")).unwrap();
    let hardware = serde_json::json!({
        "operating_system": "macOS fixture",
        "architecture": "aarch64",
        "chip_or_cpu": chip,
        "memory_bytes": memory_gib * 1024 * 1024 * 1024,
        "metal": null,
        "execution_context": execution_context
    });
    let raw = serde_json::json!({
        "metadata": {"schema_version": 8},
        "samples_ms": [2.0, 2.0]
    });
    let report = serde_json::json!({
        "schema_version": 1,
        "tool_version": env!("CARGO_PKG_VERSION"),
        "generated_unix_seconds": 1,
        "profile": "standard",
        "language": "english",
        "status": "completed",
        "hardware": hardware,
        "summary": {"total": 1, "completed": 1, "unsupported": 0, "failed": 0},
        "cases": [{
            "id": "gemm-metal",
            "category": "gemm",
            "result_group": "standard-floating-gemm",
            "status": "completed",
            "backend": "custom-metal-fp32",
            "workload": "dense-gemm",
            "workload_size": "1024x1024x1024",
            "device_group": "gpu",
            "storage_datatype": "FP32",
            "compute_datatype": "FP32",
            "accumulator_datatype": "FP32",
            "metric_value": metric,
            "metric_unit": "GFLOP/s",
            "median_wall_ms": 2.0,
            "coefficient_of_variation": 0.01,
            "samples": 2,
            "raw_report": "raw/gemm-metal.json"
        }],
        "interpretation": {}
    });
    fs::write(
        root.join("environment.json"),
        serde_json::to_vec_pretty(&hardware).unwrap(),
    )
    .unwrap();
    fs::write(
        root.join("report.json"),
        serde_json::to_vec_pretty(&report).unwrap(),
    )
    .unwrap();
    fs::write(
        root.join("raw/gemm-metal.json"),
        serde_json::to_vec_pretty(&raw).unwrap(),
    )
    .unwrap();
}

fn assessment(root: &Path, chip: &str, memory_gib: u64, metric: f64) {
    assessment_with_context(root, chip, memory_gib, metric, serde_json::json!({}));
}

#[test]
fn compare_generates_machine_matrix_and_speedups() {
    let directory = tempfile::tempdir().unwrap();
    let m1 = directory.path().join("m1");
    let m4 = directory.path().join("m4");
    let output = directory.path().join("comparison");
    assessment(&m1, "Apple M1 Pro", 32, 100.0);
    assessment(&m4, "Apple M4 Pro", 48, 220.0);

    let result = binary()
        .arg("compare")
        .arg(&m1)
        .arg(&m4)
        .arg("--output")
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let comparison: serde_json::Value =
        serde_json::from_slice(&fs::read(output.join("comparison.json")).unwrap()).unwrap();
    assert_eq!(
        comparison["cases"][0]["measurements"][1]["speedup_vs_baseline"],
        2.2
    );
    assert_eq!(comparison["schema_version"], 3);
    assert_eq!(comparison["warnings"], serde_json::json!([]));
    assert!(output.join("comparison.csv").is_file());
    assert!(output.join("summary.md").is_file());
    let summary = fs::read_to_string(output.join("summary.md")).unwrap();
    assert!(summary.contains("## 分组对比结果"));
    assert!(summary.contains("### 标准浮点 GEMM"));
    assert!(summary.contains("## 指标与名词解释"));
    assert!(summary.contains("相对基准"));
}

#[test]
fn compare_warns_but_continues_when_execution_context_differs_or_is_unknown() {
    let directory = tempfile::tempdir().unwrap();
    let m1 = directory.path().join("m1");
    let m4 = directory.path().join("m4");
    let output = directory.path().join("comparison");
    assessment_with_context(
        &m1,
        "Apple M1 Pro",
        16,
        100.0,
        serde_json::json!({
            "power_source": {"status": "observed", "value": "AC Power"},
            "low_power_mode": {"status": "observed", "value": false}
        }),
    );
    assessment_with_context(
        &m4,
        "Apple M4 Pro",
        24,
        220.0,
        serde_json::json!({
            "power_source": {"status": "observed", "value": "Battery Power"},
            "low_power_mode": {"status": "unknown"}
        }),
    );

    let result = binary()
        .arg("compare")
        .arg(&m1)
        .arg(&m4)
        .arg("--output")
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains("warning: apple-m4-pro-24gb has power source=\"Battery Power\""));
    assert!(stderr.contains("Low Power Mode=unknown"));
    let comparison: serde_json::Value =
        serde_json::from_slice(&fs::read(output.join("comparison.json")).unwrap()).unwrap();
    assert_eq!(comparison["warnings"].as_array().unwrap().len(), 2);
    let summary = fs::read_to_string(output.join("summary.md")).unwrap();
    assert!(summary.contains("## 执行环境警告"));
}

#[test]
fn compare_resolves_a_single_profile_directory() {
    let directory = tempfile::tempdir().unwrap();
    let published = directory.path().join("published");
    let direct = directory.path().join("direct");
    let output = directory.path().join("comparison");
    assessment(&published.join("standard"), "Apple M1 Pro", 32, 100.0);
    assessment(&direct, "Apple M4 Pro", 48, 220.0);

    let result = binary()
        .arg("compare")
        .arg(&published)
        .arg(&direct)
        .arg("--output")
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(output.join("comparison.json").is_file());
}

#[test]
fn prepare_public_results_copies_only_assessment_evidence() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("input");
    let output = directory.path().join("public");
    assessment(&input, "Apple M3 Pro", 36, 150.0);

    let result = binary()
        .arg("prepare-public-results")
        .arg(&input)
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let metadata: serde_json::Value =
        serde_json::from_slice(&fs::read(output.join("metadata.json")).unwrap()).unwrap();
    assert_eq!(metadata["device_label"], "apple-m3-pro-36gb");
    assert_eq!(metadata["assessment_id"].as_str().unwrap().len(), 64);
    assert_eq!(metadata["binary_sha256"].as_str().unwrap().len(), 64);
    assert_eq!(metadata["publication_consent"], true);
    assert!(output.join("raw/gemm-metal.json").is_file());
}

#[test]
fn submit_dry_run_prepares_anonymous_versioned_destination_without_github() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("input");
    assessment(&input, "Apple M3 Pro", 18, 150.0);

    let result = binary()
        .arg("submit")
        .arg(&input)
        .arg("--dry-run")
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(stdout.contains(&format!(
        "results/apple-m3-pro/18gb/{}/standard/",
        env!("CARGO_PKG_VERSION")
    )));
    assert!(stdout.contains("Dry run complete; GitHub was not contacted"));
}

#[test]
fn compare_downloads_verified_published_assessment_from_catalog() {
    let directory = tempfile::tempdir().unwrap();
    let local = directory.path().join("local");
    let remote = directory.path().join("results/apple-m4-pro/run-id");
    let output = directory.path().join("comparison");
    assessment(&local, "Apple M1 Pro", 16, 100.0);
    assessment(&remote, "Apple M4 Pro", 24, 220.0);
    let files = ["environment.json", "report.json", "raw/gemm-metal.json"]
        .into_iter()
        .map(|path| {
            let bytes = fs::read(remote.join(path)).unwrap();
            serde_json::json!({
                "path": path,
                "sha256": format!("{:x}", Sha256::digest(&bytes)),
                "size_bytes": bytes.len()
            })
        })
        .collect::<Vec<_>>();
    let catalog = serde_json::json!({
        "catalog_schema_version": 1,
        "repository_revision": "fixture",
        "assessments": [{
            "assessment_id": "m4-fixture",
            "device_label": "apple-m4-pro-24gb",
            "tool_version": "0.1.3",
            "assessment_schema_version": 1,
            "profile": "standard",
            "generated_unix_seconds": 2,
            "source_path": "results/apple-m4-pro/run-id",
            "files": files
        }]
    });
    let catalog_path = directory.path().join("catalog.json");
    fs::write(&catalog_path, serde_json::to_vec(&catalog).unwrap()).unwrap();

    let result = binary()
        .arg("compare")
        .arg(&local)
        .arg("--published")
        .arg("apple-m4-pro-24gb")
        .arg("--catalog-url")
        .arg(format!("file://{}", catalog_path.display()))
        .arg("--cache-dir")
        .arg(directory.path().join("cache"))
        .arg("--output")
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let comparison: serde_json::Value =
        serde_json::from_slice(&fs::read(output.join("comparison.json")).unwrap()).unwrap();
    assert_eq!(comparison["machines"].as_array().unwrap().len(), 2);
    assert_eq!(
        comparison["cases"][0]["measurements"][1]["speedup_vs_baseline"],
        2.2
    );
}

#[test]
fn prepare_public_results_rejects_private_paths() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("input");
    assessment(&input, "Apple M3 Pro", 36, 150.0);
    let mut environment: serde_json::Value =
        serde_json::from_slice(&fs::read(input.join("environment.json")).unwrap()).unwrap();
    environment["leak"] = serde_json::json!("/Users/alice/PrecisionBench");
    fs::write(
        input.join("environment.json"),
        serde_json::to_vec_pretty(&environment).unwrap(),
    )
    .unwrap();

    let result = binary()
        .arg("prepare-public-results")
        .arg(&input)
        .arg(directory.path().join("public"))
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("absolute local path"));
}
