use std::process::Command;

#[test]
fn dry_run_is_an_explicit_non_hardware_plan_with_complete_case_matrix() {
    let directory = tempfile::tempdir().unwrap();
    let archive = directory.path().join("archive");
    let output = Command::new("python3")
        .args([
            "scripts/validate_macos.py",
            "--profile",
            "full",
            "--dry-run",
            "--allow-non-macos-dry-run",
            "--output",
        ])
        .arg(&archive)
        .output()
        .expect("python3 is required by the documented macOS validation protocol");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let manifest: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(archive.join("manifest.json")).unwrap())
            .unwrap();
    assert_eq!(manifest["protocol_version"], 2);
    assert_eq!(manifest["platform_verified"], false);
    assert_eq!(manifest["status"], "not-run");
    assert_eq!(manifest["unsupported_is_success"], false);
    let cases = manifest["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 32);
    assert!(cases.iter().all(|case| case["status"] == "not-run"));
    assert_eq!(
        cases
            .iter()
            .find(|case| case["id"] == "odd-gemm-metal-w8a8")
            .unwrap()["expected_workload"],
        "dense-gemm"
    );
    assert_eq!(
        cases
            .iter()
            .find(|case| case["id"] == "odd-gemm-metal-w4a16")
            .unwrap()["expected_workload"],
        "decode-gemm"
    );
    for required in [
        "info",
        "odd-gemm-accelerate",
        "odd-gemm-mps",
        "odd-gemm-metal-bf16-fp32",
        "odd-gemm-metal-w4a16",
        "odd-gemm-metal-w8a8",
        "odd-gemm-metal-mxfp4",
        "odd-gemm-metal-iq2-xxs",
        "odd-gemm-metal-iq3-xxs",
        "odd-gemm-cpu-w8a16",
        "odd-end-to-end-metal-fp32",
        "bandwidth-metal-read",
        "bandwidth-metal-write",
        "bandwidth-metal-copy",
        "metal-standard-float-special-values",
        "smoke-4096-gemm-accelerate",
        "smoke-4096-gemm-metal-iq2-xxs",
        "smoke-4096-gemm-metal-iq3-xxs",
        "smoke-4096-gemm-cpu-w8a16",
    ] {
        assert!(
            cases.iter().any(|case| case["id"] == required),
            "missing {required}"
        );
    }
    assert!(archive.join("environment.json").is_file());
    assert!(archive.join("logs").is_dir());
    assert!(archive.join("reports").is_dir());
    let special = cases
        .iter()
        .find(|case| case["id"] == "metal-standard-float-special-values")
        .unwrap();
    assert_eq!(special["report"], serde_json::Value::Null);
    assert_eq!(
        special["command"],
        serde_json::json!([
            "cargo",
            "test",
            "--locked",
            "--release",
            "--all-features",
            "special_values_follow_ieee_policy_on_odd_shape",
            "--",
            "--nocapture"
        ])
    );
    assert!(
        !special["command"]
            .as_array()
            .unwrap()
            .iter()
            .any(|argument| argument == "--export-json")
    );
}

#[test]
fn non_macos_execution_refuses_to_create_a_validation_claim() {
    if cfg!(target_os = "macos") {
        return;
    }
    let output = Command::new("python3")
        .args(["scripts/validate_macos.py", "--profile", "quick"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(64));
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("refusing to claim Apple Silicon validation")
    );
}

#[test]
fn unsupported_classifier_is_explicit_and_does_not_hide_other_failures() {
    let script = r#"
import importlib.util
import sys
spec = importlib.util.spec_from_file_location('validation', 'scripts/validate_macos.py')
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
assert module.unsupported_text('backend is unsupported: BF16 pipeline unavailable')
assert module.unsupported_text('Metal is only available on macOS')
assert not module.unsupported_text('validation mismatch: max absolute error')
strict = module.Case('strict-test', ('test',), None, 'test', program='cargo', classify_unsupported=False)
ordinary = module.Case('ordinary', ('gemm',), None, 'test')
text = 'backend is unsupported: shader test did not run'
assert ('unsupported' if ordinary.classify_unsupported and module.unsupported_text(text) else 'failed') == 'unsupported'
assert ('unsupported' if strict.classify_unsupported and module.unsupported_text(text) else 'failed') == 'failed'
"#;
    let output = Command::new("python3")
        .args(["-c", script])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn report_validator_requires_schema_v8_context_activation_and_explicit_gemm_taxonomy() {
    let script = r#"
import importlib.util
import json
import pathlib
import sys
import tempfile
spec = importlib.util.spec_from_file_location('validation', 'scripts/validate_macos.py')
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
base = {
    'metadata': {'schema_version': 8},
    'hardware': {'execution_context': {
        'power_source': {'status': 'unknown', 'source': 'test', 'reason': 'not observed'},
        'low_power_mode': {'status': 'observed', 'value': False, 'source': 'test', 'reason': 'observed'},
    }},
    'samples_ms': [1.0],
    'validation': {'max_absolute_error': 0.0, 'max_relative_error': 0.0, 'rmse': 0.0},
    'workload': {
        'kind': 'dense-gemm',
        'algorithmic_operation_semantics': '2*M*N*K logical scalar integer multiply/add operations',
        'operation_rate_unit': 'G integer op/s',
    },
    'backend': {'activation_datatype': 'signed INT8'},
}

with tempfile.TemporaryDirectory() as directory:
    path = pathlib.Path(directory) / 'report.json'
    path.write_text(json.dumps(base), encoding='utf-8')
    assert module.validate_report(path) is None
    assert module.validate_report(path, 'dense-gemm') is None
    assert 'does not match expected' in module.validate_report(path, 'decode-gemm')
    base['metadata']['schema_version'] = 7
    path.write_text(json.dumps(base), encoding='utf-8')
    assert 'schema v8' in module.validate_report(path)
    base['metadata']['schema_version'] = 8
    del base['hardware']['execution_context']['power_source']['source']
    path.write_text(json.dumps(base), encoding='utf-8')
    assert 'evidence source' in module.validate_report(path)
    base['hardware']['execution_context']['power_source']['source'] = 'test'
    base['workload']['kind'] = 'decode-gemm'
    del base['workload']['operation_rate_unit']
    path.write_text(json.dumps(base), encoding='utf-8')
    assert 'operation-rate unit' in module.validate_report(path)
    base['workload']['operation_rate_unit'] = 'equivalent GFLOP/s'
    del base['backend']['activation_datatype']
    path.write_text(json.dumps(base), encoding='utf-8')
    assert 'activation datatype' in module.validate_report(path)
"#;
    let output = Command::new("python3")
        .args(["-c", script])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn info_validator_accepts_the_actual_hardware_info_root_shape() {
    let script = r#"
import importlib.util
import sys
spec = importlib.util.spec_from_file_location('validation', 'scripts/validate_macos.py')
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
info = {'execution_context': {
    'power_source': {'status': 'unknown', 'source': 'test', 'reason': 'not observed'},
    'low_power_mode': {'status': 'observed', 'value': False, 'source': 'test', 'reason': 'observed'},
}}
assert module.validate_execution_context(info) is None
"#;
    let output = Command::new("python3")
        .args(["-c", script])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
