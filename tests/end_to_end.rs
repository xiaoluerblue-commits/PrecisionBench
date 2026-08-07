use std::process::Command;

fn binary() -> Command {
    Command::new(env!("CARGO_BIN_EXE_precision-bench"))
}

#[test]
fn exports_versioned_raw_samples_scope_validation_and_csv() {
    let directory = tempfile::tempdir().unwrap();
    let json = directory.path().join("end-to-end.json");
    let csv = directory.path().join("end-to-end.csv");
    let output = binary()
        .args([
            "end-to-end",
            "--backend",
            "cpu-reference",
            "--m",
            "3",
            "--n",
            "5",
            "--k",
            "7",
            "--warmup",
            "0",
            "--min-runs",
            "3",
            "--min-duration",
            "0",
            "--max-runs",
            "3",
            "--seed",
            "42",
            "--export-json",
        ])
        .arg(&json)
        .arg("--export-csv")
        .arg(&csv)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(json).unwrap()).unwrap();
    assert_eq!(report["metadata"]["schema_version"], 7);
    assert_eq!(report["backend"]["activation_datatype"], "FP32");
    assert_eq!(report["comparison_key"]["activation_datatype"], "FP32");
    assert_eq!(report["workload"]["kind"], "end-to-end-cpu-gemm");
    assert_eq!(report["comparison_key"]["workload"], "end-to-end-cpu-gemm");
    assert_eq!(report["workload"]["algorithmic_operations"], 210);
    assert_eq!(report["workload"]["allocated_input_bytes_per_run"], 224);
    assert_eq!(report["workload"]["allocated_output_bytes_per_run"], 60);
    assert_eq!(report["samples_ms"].as_array().unwrap().len(), 3);
    assert!(report["device_statistics"].is_null());
    assert_eq!(report["validation"]["checked_elements"], 15);
    assert_eq!(report["timing_components"]["allocation"]["included"], true);
    assert_eq!(
        report["timing_components"]["input_preparation"]["included"],
        true
    );
    assert_eq!(
        report["timing_components"]["host_to_device_transfer"]["included"],
        false
    );
    assert_eq!(
        report["timing_components"]["deallocation"]["included"],
        false
    );
    assert_eq!(report["timing_components"]["validation"]["included"], false);
    let csv = std::fs::read_to_string(csv).unwrap();
    assert!(csv.contains("end_to_end_wall_latency_ms"));
    assert_eq!(csv.lines().count(), 4);
}

#[test]
fn compare_rejects_end_to_end_as_kernel_gemm() {
    let directory = tempfile::tempdir().unwrap();
    let report = directory.path().join("end-to-end.json");
    let create = binary()
        .args([
            "end-to-end",
            "--m",
            "2",
            "--n",
            "3",
            "--k",
            "5",
            "--warmup",
            "0",
            "--min-runs",
            "1",
            "--min-duration",
            "0",
            "--max-runs",
            "1",
            "--export-json",
        ])
        .arg(&report)
        .output()
        .unwrap();
    assert!(create.status.success());
    let compare = binary()
        .arg("compare")
        .arg(&report)
        .arg(&report)
        .output()
        .unwrap();
    assert!(!compare.status.success());
    assert!(
        String::from_utf8_lossy(&compare.stderr).contains("accepts only dense-gemm or decode-gemm")
    );
}

#[test]
fn rejects_maximum_below_minimum() {
    let output = binary()
        .args([
            "end-to-end",
            "--min-runs",
            "3",
            "--max-runs",
            "2",
            "--min-duration",
            "0",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("max-runs"));
}

#[cfg(not(target_os = "macos"))]
#[test]
fn metal_backend_is_structurally_unsupported_off_macos() {
    let output = binary()
        .args([
            "end-to-end",
            "--backend",
            "metal-fp32",
            "--m",
            "3",
            "--n",
            "5",
            "--k",
            "7",
            "--min-runs",
            "1",
            "--min-duration",
            "0",
            "--max-runs",
            "1",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("end-to-end backend MetalFp32 is unsupported"));
    assert!(stderr.contains("only available on macOS"));
}
