use std::process::Command;

fn binary() -> Command {
    Command::new(env!("CARGO_BIN_EXE_precision-bench"))
}

#[test]
fn quick_assessment_exports_english_markdown_aggregate_and_raw_reports() {
    let directory = tempfile::tempdir().unwrap();
    let output_directory = directory.path().join("assessment");
    let output = binary()
        .args([
            "assess",
            "--profile",
            "quick",
            "--language",
            "english",
            "--output",
        ])
        .arg(&output_directory)
        .output()
        .unwrap();
    assert_success(&output.status, &output.stderr);

    let report: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(output_directory.join("report.json")).unwrap())
            .unwrap();
    assert_eq!(report["schema_version"], 1);
    assert_eq!(report["language"], "english");
    assert!(report["summary"]["completed"].as_u64().unwrap() > 0);
    assert_eq!(report["summary"]["failed"], 0);
    let markdown = std::fs::read_to_string(output_directory.join("summary.md")).unwrap();
    assert!(markdown.contains("# PrecisionBench Compute Assessment"));
    assert!(markdown.contains("Standard floating-point GEMM"));
    assert!(markdown.contains("Integer and low-bit GEMM"));
    assert!(markdown.contains("Workload guide"));
    assert!(markdown.contains("Backends in this report"));
    assert!(markdown.contains("cpu-reference-end-to-end"));
    assert!(markdown.contains("Portable scalar FP32 GEMM reference"));
    assert!(markdown.contains("Metric and unit glossary"));
    assert!(markdown.contains("equivalent GFLOP/s"));
    assert!(markdown.contains("Interpretation boundaries"));
    assert!(
        std::fs::read_dir(output_directory.join("raw"))
            .unwrap()
            .next()
            .is_some()
    );
}

#[test]
fn info_json_exposes_structured_capabilities() {
    let output = binary().args(["info", "--json"]).output().unwrap();
    assert_success(&output.status, &output.stderr);
    let info: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(info["operating_system"].is_string());
    #[cfg(not(target_os = "macos"))]
    assert!(info["metal"].is_null());
    #[cfg(target_os = "macos")]
    {
        let shader_status = info["metal"]["bf16"]["shader_type"]["status"]
            .as_str()
            .unwrap();
        assert!(matches!(shader_status, "supported" | "unsupported"));
        assert!(info["metal"]["bf16"]["shader_type"]["reason"].is_string());
        assert_eq!(
            info["metal"]["bf16"]["native_matrix_arithmetic"]["status"],
            "unknown"
        );
    }
}

#[test]
fn fixed_sample_plan_exports_schema_v8_report() {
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
    assert_eq!(report["metadata"]["schema_version"], 8);
    assert_eq!(report["backend"]["activation_datatype"], "FP32");
    assert_eq!(report["workload"]["measured_runs"], 3);
    assert_eq!(
        report["workload"]["stop_reason"],
        "minimum-runs-and-duration-satisfied"
    );
    assert_eq!(report["samples_ms"].as_array().unwrap().len(), 3);
    let power = &report["hardware"]["execution_context"]["power_source"];
    assert!(matches!(
        power["status"].as_str(),
        Some("observed" | "unknown")
    ));
    assert!(power["source"].is_string());
    assert!(report["hardware"]["execution_context"]["low_power_mode"]["reason"].is_string());
    assert!(report["backend"]["accelerate_execution_context"].is_null());
    assert!(report["device_samples_ms"].as_array().unwrap().is_empty());
    assert_eq!(
        report["workload"]["algorithmic_operation_semantics"],
        "2*M*N*K logical floating-point operations"
    );
}

#[test]
fn bandwidth_copy_exports_strict_traffic_semantics_and_png() {
    let directory = tempfile::tempdir().unwrap();
    let report_path = directory.path().join("bandwidth.json");
    let csv_path = directory.path().join("bandwidth.csv");
    let png_path = directory.path().join("bandwidth.png");
    let output = binary()
        .args([
            "bandwidth",
            "--operation",
            "copy",
            "--bytes",
            "103",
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
        .arg("--export-csv")
        .arg(&csv_path)
        .arg("--export-png")
        .arg(&png_path)
        .output()
        .unwrap();
    assert_success(&output.status, &output.stderr);

    let report: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(report_path).unwrap()).unwrap();
    assert_eq!(report["metadata"]["schema_version"], 8);
    assert_eq!(report["workload"]["kind"], "streaming-bandwidth");
    assert_eq!(report["workload"]["requested_working_set_bytes"], 103);
    assert_eq!(report["workload"]["allocated_working_set_bytes"], 104);
    assert_eq!(report["workload"]["measured_bytes_per_run"], 208);
    assert_eq!(report["validation"]["status"], "passed");
    assert!(
        report["validation"]["method"]
            .as_str()
            .unwrap()
            .contains("post-sample")
    );
    assert_eq!(report["samples_ms"].as_array().unwrap().len(), 3);
    assert!(
        report["backend"]["traffic_scope"]
            .as_str()
            .unwrap()
            .contains("not hardware-counter DRAM")
    );
    assert!(std::fs::metadata(csv_path).unwrap().len() > 0);
    assert!(std::fs::metadata(png_path).unwrap().len() > 0);
}

#[test]
fn decode_exports_raw_samples_and_separate_element_byte_semantics() {
    for (format, elements) in [
        ("w4a16", "35"),
        ("mxfp4", "35"),
        ("iq2-xxs", "768"),
        ("iq3-xxs", "768"),
    ] {
        let directory = tempfile::tempdir().unwrap();
        let report_path = directory.path().join(format!("{format}.json"));
        let output = binary()
            .args([
                "decode",
                "--format",
                format,
                "--elements",
                elements,
                "--group-size",
                "7",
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
        assert_eq!(report["workload"]["kind"], "decode");
        let elements: usize = elements.parse().unwrap();
        assert_eq!(report["workload"]["logical_elements"], elements);
        assert_eq!(
            report["workload"]["decoded_output_bytes_per_run"],
            elements * 4
        );
        assert_eq!(report["workload"]["measured_runs"], 3);
        assert_eq!(report["samples_ms"].as_array().unwrap().len(), 3);
        assert_eq!(report["validation"]["max_absolute_error"], 0.0);
        assert!(
            report["workload"]["byte_semantics"]
                .as_str()
                .unwrap()
                .contains("no DRAM-bandwidth claim")
        );
        assert!(
            report["backend"]["execution_mode"]
                .as_str()
                .unwrap()
                .starts_with("software-")
        );
    }
}

#[test]
fn iq2_xxs_reports_complete_block_storage_and_rejects_partial_blocks() {
    let directory = tempfile::tempdir().unwrap();
    let report_path = directory.path().join("iq2-xxs.json");
    let output = binary()
        .args([
            "decode",
            "--format",
            "iq2-xxs",
            "--elements",
            "768",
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
        .arg(&report_path)
        .output()
        .unwrap();
    assert_success(&output.status, &output.stderr);
    let report: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(report_path).unwrap()).unwrap();
    assert_eq!(report["workload"]["packed_element_bytes"], 198);
    assert_eq!(report["workload"]["scale_metadata_bytes"], 0);
    assert_eq!(report["workload"]["total_encoded_bytes"], 198);
    assert!(
        report["backend"]["storage_datatype"]
            .as_str()
            .unwrap()
            .contains("IQ2_XXS")
    );
    assert!(
        report["backend"]["scale_layout"]
            .as_str()
            .unwrap()
            .contains("embedded")
    );

    let rejected = binary()
        .args(["decode", "--format", "iq2-xxs", "--elements", "257"])
        .output()
        .unwrap();
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("256-element block"));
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
fn bf16_metal_is_explicitly_unsupported_off_macos() {
    let output = binary()
        .args([
            "gemm",
            "--backend",
            "metal-bf16-fp32",
            "--m",
            "3",
            "--n",
            "5",
            "--k",
            "7",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("unsupported"));
    assert!(stderr.contains("MSL 3.1 BF16 storage"));
}

#[cfg(not(target_os = "macos"))]
#[test]
fn suite_rotates_and_keeps_unsupported_results() {
    let directory = tempfile::tempdir().unwrap();
    let report_path = directory.path().join("suite.json");
    let output = binary()
        .args([
            "suite",
            "--backends",
            "cpu-reference,metal",
            "--rounds",
            "2",
            "--m",
            "3",
            "--n",
            "5",
            "--k",
            "7",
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
        .arg(&report_path)
        .output()
        .unwrap();
    assert_success(&output.status, &output.stderr);
    let report: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(report_path).unwrap()).unwrap();
    assert_eq!(report["protocol"]["ordering"], "cyclic-rotation");
    assert_eq!(report["thermal_observation"]["temperature"], "unknown");
    assert_eq!(
        report["execution_order"][0]["backend"]["name"],
        "cpu-reference"
    );
    assert_eq!(report["execution_order"][1]["backend"]["name"], "metal");
    assert_eq!(report["execution_order"][2]["backend"]["name"], "metal");
    assert_eq!(
        report["execution_order"][3]["backend"]["name"],
        "cpu-reference"
    );
    assert_eq!(report["results"][1]["status"], "unsupported");
    assert_eq!(report["results"][3]["status"], "gemm-completed");
}

#[test]
fn suite_rotates_distinct_workloads_without_cross_ranking() {
    let directory = tempfile::tempdir().unwrap();
    let report_path = directory.path().join("workloads.json");
    let output = binary()
        .args([
            "suite",
            "--backends",
            "cpu-reference",
            "--workloads",
            "gemm,bandwidth-read",
            "--bandwidth-backends",
            "cpu-reference",
            "--rounds",
            "2",
            "--m",
            "3",
            "--n",
            "5",
            "--k",
            "7",
            "--bandwidth-bytes",
            "64",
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
        .arg(&report_path)
        .output()
        .unwrap();
    assert_success(&output.status, &output.stderr);
    let report: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(report_path).unwrap()).unwrap();
    assert_eq!(report["execution_order"][0]["workload"], "gemm");
    assert_eq!(report["execution_order"][1]["workload"], "bandwidth-read");
    assert_eq!(report["execution_order"][2]["workload"], "bandwidth-read");
    assert_eq!(report["execution_order"][3]["workload"], "gemm");
    // Bandwidth is never inserted into the GEMM throughput trend/ranking collection.
    assert_eq!(report["trends"].as_array().unwrap().len(), 1);
    assert_eq!(report["trends"][0]["operation_rate_unit"], "GFLOP/s");
    assert_eq!(
        report["trends"][0]["comparison_key"]["activation_datatype"],
        "FP32"
    );
    assert!(report["trends"][0]["first_giga_operations_per_second"].is_number());
    assert!(report["trends"][0].get("first_gflops").is_none());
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

#[test]
fn mlx_backend_is_discoverable_and_structurally_unsupported() {
    let output = binary()
        .args([
            "gemm",
            "--backend",
            "mlx",
            "--m",
            "2",
            "--n",
            "3",
            "--k",
            "5",
            "--min-runs",
            "1",
            "--min-duration",
            "0",
            "--max-runs",
            "1",
        ])
        .output()
        .expect("run precision-bench");

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("backend Mlx is unsupported"), "{stderr}");
    assert!(stderr.contains("MLX") || stderr.contains("mlx"), "{stderr}");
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

#[cfg(not(target_os = "macos"))]
#[test]
fn explicit_mps_is_reported_as_unsupported_off_macos() {
    let output = binary()
        .args([
            "gemm",
            "--backend",
            "mps",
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
    assert!(String::from_utf8_lossy(&output.stderr).contains("only available on macOS"));
}

#[cfg(not(target_os = "macos"))]
#[test]
fn explicit_mxfp4_metal_is_structurally_unsupported_off_macos() {
    let output = binary()
        .args([
            "gemm",
            "--backend",
            "metal-mxfp4",
            "--m",
            "7",
            "--n",
            "9",
            "--k",
            "35",
            "--min-runs",
            "1",
            "--min-duration",
            "0",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("MXFP4 decode-compute is only available on macOS"));
}

#[cfg(not(target_os = "macos"))]
#[test]
fn explicit_iq2_xxs_metal_is_structurally_unsupported_off_macos() {
    let output = binary()
        .args([
            "gemm",
            "--backend",
            "metal-iq2-xxs",
            "--m",
            "7",
            "--n",
            "9",
            "--k",
            "35",
            "--min-runs",
            "1",
            "--min-duration",
            "0",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("GGML IQ2_XXS decode-compute is only available on macOS"));
}

#[cfg(not(target_os = "macos"))]
#[test]
fn explicit_iq3_xxs_metal_is_structurally_unsupported_off_macos() {
    let output = binary()
        .args([
            "gemm",
            "--backend",
            "metal-iq3-xxs",
            "--m",
            "7",
            "--n",
            "9",
            "--k",
            "35",
            "--min-runs",
            "1",
            "--min-duration",
            "0",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("GGML IQ3_XXS decode-compute is only available on macOS")
    );
}

#[cfg(not(target_os = "macos"))]
#[test]
fn explicit_metal_fp16_is_reported_as_unsupported_off_macos() {
    let output = binary()
        .args([
            "gemm",
            "--backend",
            "metal-fp16",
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
fn explicit_metal_w4a16_is_reported_as_unsupported_off_macos() {
    let output = Command::new(env!("CARGO_BIN_EXE_precision-bench"))
        .args([
            "gemm",
            "--backend",
            "metal-w4a16",
            "--m",
            "3",
            "--n",
            "5",
            "--k",
            "7",
            "--group-size",
            "4",
            "--min-runs",
            "1",
            "--max-runs",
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
fn explicit_metal_w8a8_is_reported_as_unsupported_off_macos() {
    let output = binary()
        .args([
            "gemm",
            "--backend",
            "metal-w8a8",
            "--m",
            "3",
            "--n",
            "5",
            "--k",
            "7",
            "--min-runs",
            "1",
            "--max-runs",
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
fn explicit_metal_bandwidth_is_reported_as_unsupported_off_macos() {
    let output = binary()
        .args([
            "bandwidth",
            "--backend",
            "metal",
            "--operation",
            "copy",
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
