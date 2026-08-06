use std::process::Command;

fn binary() -> Command {
    Command::new(env!("CARGO_BIN_EXE_precision-bench"))
}

#[test]
fn odd_partial_group_gemm_exports_explicit_software_semantics() {
    let directory = tempfile::tempdir().unwrap();
    let json = directory.path().join("w8a16.json");
    let csv = directory.path().join("w8a16.csv");
    let output = binary()
        .args([
            "gemm",
            "--backend",
            "cpu-w8a16",
            "--m",
            "3",
            "--n",
            "5",
            "--k",
            "7",
            "--group-size",
            "4",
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
    assert_eq!(report["metadata"]["schema_version"], 5);
    assert_eq!(report["workload"]["kind"], "decode-gemm");
    assert_eq!(
        report["workload"]["operation_rate_unit"],
        "equivalent GFLOP/s"
    );
    assert_eq!(report["workload"]["measured_runs"], 3);
    assert_eq!(report["samples_ms"].as_array().unwrap().len(), 3);
    assert_eq!(report["validation"]["checked_elements"], 15);
    assert_eq!(
        report["backend"]["name"],
        "cpu-reference-w8a16-decode-compute"
    );
    assert!(
        report["backend"]["storage_datatype"]
            .as_str()
            .unwrap()
            .contains("signed INT8")
    );
    assert!(
        report["backend"]["storage_datatype"]
            .as_str()
            .unwrap()
            .contains("FP16 activations")
    );
    assert!(
        report["backend"]["compute_datatype"]
            .as_str()
            .unwrap()
            .contains("FP32")
    );
    assert!(
        report["backend"]["execution_mode"]
            .as_str()
            .unwrap()
            .contains("not native INT8")
    );
    assert!(
        report["backend"]["timing_scope"]
            .as_str()
            .unwrap()
            .contains("quantization and allocation excluded")
    );
    assert_eq!(report["backend"]["quantization"]["weight_bits"], 8);
    assert_eq!(report["backend"]["quantization"]["activation_bits"], 16);
    assert_eq!(report["backend"]["quantization"]["group_size"], 4);
    assert_eq!(report["backend"]["quantization"]["scale_datatype"], "FP32");
    assert_eq!(report["backend"]["quantization"]["zero_point"], 0);
    assert!(
        report["workload"]["algorithmic_operation_semantics"]
            .as_str()
            .unwrap()
            .contains("equivalent floating operations")
    );
    assert!(
        std::fs::read_to_string(csv)
            .unwrap()
            .contains("cpu-reference-w8a16-decode-compute")
    );
}

#[test]
fn zero_group_size_is_structured_error() {
    let output = binary()
        .args([
            "gemm",
            "--backend",
            "cpu-w8a16",
            "--m",
            "1",
            "--n",
            "1",
            "--k",
            "1",
            "--group-size",
            "0",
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
    assert!(String::from_utf8_lossy(&output.stderr).contains("greater than zero"));
}
