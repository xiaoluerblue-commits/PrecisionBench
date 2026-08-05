use std::process::Command;

fn binary() -> Command {
    Command::new(env!("CARGO_BIN_EXE_precision-bench"))
}

#[test]
fn fixed_sample_plan_exports_schema_v3_report() {
    let directory = tempfile::tempdir().unwrap();
    let report_path = directory.path().join("report.json");
    let output = binary()
        .args([
            "gemm",
            "--backend",
            "cpu-reference",
            "--m",
            "7",
            "--n",
            "9",
            "--k",
            "5",
            "--warmup",
            "0",
            "--min-runs",
            "3",
            "--min-duration",
            "0",
            "--max-runs",
            "3",
            "--export-json",
        ])
        .arg(&report_path)
        .output()
        .unwrap();
    assert_success(&output.status, &output.stderr);

    let report: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(report_path).unwrap()).unwrap();
    assert_eq!(report["metadata"]["schema_version"], 3);
    assert_eq!(report["workload"]["measured_runs"], 3);
    assert_eq!(
        report["workload"]["stop_reason"],
        "minimum-runs-and-duration-satisfied"
    );
    assert_eq!(report["samples_ms"].as_array().unwrap().len(), 3);
    assert!(report["device_samples_ms"].as_array().unwrap().is_empty());
}

#[test]
fn rejects_a_maximum_below_the_minimum() {
    let output = binary()
        .args([
            "gemm",
            "--min-runs",
            "4",
            "--max-runs",
            "3",
            "--min-duration",
            "0",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("max-runs (3)"));
}

#[cfg(not(target_os = "macos"))]
#[test]
fn explicit_accelerate_is_reported_as_unsupported_off_macos() {
    let output = binary()
        .args([
            "gemm",
            "--backend",
            "accelerate",
            "--min-runs",
            "1",
            "--min-duration",
            "0",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("only available on macOS"));
}

#[cfg(not(target_os = "macos"))]
#[test]
fn explicit_metal_is_reported_as_unsupported_off_macos() {
    let output = binary()
        .args([
            "gemm",
            "--backend",
            "metal",
            "--min-runs",
            "1",
            "--min-duration",
            "0",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("only available on macOS"));
}

fn assert_success(status: &std::process::ExitStatus, stderr: &[u8]) {
    assert!(status.success(), "{}", String::from_utf8_lossy(stderr));
}
