use std::{path::Path, process::Command};

fn binary() -> Command {
    Command::new(env!("CARGO_BIN_EXE_precision-bench"))
}

fn gemm_report(path: &Path, png: Option<&Path>) {
    let mut command = binary();
    command
        .args([
            "gemm",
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
            "--export-json",
        ])
        .arg(path);
    if let Some(png) = png {
        command
            .arg("--export-png")
            .arg(png)
            .args(["--png-metric", "operation-rate"]);
    }
    let output = command.output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn decode_gemm_report(path: &Path, group_size: &str) {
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
            group_size,
            "--warmup",
            "0",
            "--min-runs",
            "2",
            "--min-duration",
            "0",
            "--max-runs",
            "2",
            "--export-json",
        ])
        .arg(path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn gemm_png_is_a_nonempty_derived_view() {
    let directory = tempfile::tempdir().unwrap();
    let json = directory.path().join("report.json");
    let png = directory.path().join("report.png");
    gemm_report(&json, Some(&png));
    assert!(std::fs::metadata(json).unwrap().len() > 100);
    assert!(std::fs::metadata(png).unwrap().len() > 100);
}

#[test]
fn compare_accepts_compatible_gemm_and_emits_json_deltas() {
    let directory = tempfile::tempdir().unwrap();
    let baseline = directory.path().join("baseline.json");
    let candidate = directory.path().join("candidate.json");
    gemm_report(&baseline, None);
    gemm_report(&candidate, None);
    let output = binary()
        .arg("compare")
        .arg(&baseline)
        .arg(&candidate)
        .arg("--json")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(value["schema_version"], 1);
    assert_eq!(value["comparison_key"]["workload"], "dense-gemm");
    assert_eq!(value["comparison_key"]["activation_datatype"], "FP32");
    assert!(value["wall"]["latency_delta_percent"].is_number());
    assert!(value["wall"]["operation_rate_delta_percent"].is_number());
}

#[test]
fn compare_accepts_decode_gemm_but_rejects_different_quantization_identity() {
    let directory = tempfile::tempdir().unwrap();
    let baseline = directory.path().join("w8-g4.json");
    let same = directory.path().join("w8-g4-again.json");
    let different = directory.path().join("w8-g3.json");
    decode_gemm_report(&baseline, "4");
    decode_gemm_report(&same, "4");
    decode_gemm_report(&different, "3");
    let accepted = binary()
        .arg("compare")
        .arg(&baseline)
        .arg(&same)
        .arg("--json")
        .output()
        .unwrap();
    assert!(
        accepted.status.success(),
        "{}",
        String::from_utf8_lossy(&accepted.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&accepted.stdout).unwrap();
    assert_eq!(value["comparison_key"]["workload"], "decode-gemm");
    assert_eq!(
        value["comparison_key"]["operation_rate_unit"],
        "equivalent GFLOP/s"
    );
    assert_eq!(value["comparison_key"]["quantization"]["group_size"], 4);

    let rejected = binary()
        .arg("compare")
        .arg(&baseline)
        .arg(&different)
        .output()
        .unwrap();
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("incompatible results"));
}

#[test]
fn compare_rejects_incompatible_inputs() {
    let directory = tempfile::tempdir().unwrap();
    let baseline = directory.path().join("baseline.json");
    gemm_report(&baseline, None);
    for (name, pointer, replacement, expected) in [
        (
            "schema",
            "/metadata/schema_version",
            serde_json::json!(5),
            "unsupported report schema",
        ),
        (
            "workload",
            "/workload/kind",
            serde_json::json!("decode"),
            "accepts only dense-gemm",
        ),
        (
            "validation",
            "/validation/checked_elements",
            serde_json::json!(0),
            "valid passed validation",
        ),
        (
            "key",
            "/backend/compute_datatype",
            serde_json::json!("FP16"),
            "incompatible results",
        ),
        (
            "activation",
            "/backend/activation_datatype",
            serde_json::json!("FP16"),
            "incompatible results",
        ),
    ] {
        let path = directory.path().join(format!("{name}.json"));
        let mut value: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(&baseline).unwrap()).unwrap();
        *value.pointer_mut(pointer).unwrap() = replacement;
        serde_json::to_writer(std::fs::File::create(&path).unwrap(), &value).unwrap();
        let output = binary()
            .arg("compare")
            .arg(&baseline)
            .arg(path)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains(expected));
    }
}
