#[path = "../src/published.rs"]
mod published;

use std::{fs, path::Path};

use published::{PublishedCatalog, download_assessment, read_catalog};
use sha2::{Digest, Sha256};

fn write_catalog(root: &Path, file_path: &str, contents: &[u8], hash: Option<String>) -> String {
    let source = root.join("results/device/run");
    fs::create_dir_all(source.join(Path::new(file_path).parent().unwrap_or(Path::new(""))))
        .unwrap();
    fs::write(source.join(file_path), contents).unwrap();
    let digest = hash.unwrap_or_else(|| format!("{:x}", Sha256::digest(contents)));
    let catalog = serde_json::json!({
        "catalog_schema_version": 1,
        "repository_revision": "abc123",
        "assessments": [{
            "assessment_id": "old-id",
            "device_label": "apple-m4-pro-24gb",
            "tool_version": "0.1.3",
            "assessment_schema_version": 1,
            "profile": "standard",
            "generated_unix_seconds": 10,
            "source_path": "results/device/run",
            "files": [{"path": file_path, "sha256": digest, "size_bytes": contents.len()}]
        }, {
            "assessment_id": "new-id",
            "device_label": "apple-m4-pro-24gb",
            "tool_version": "0.1.4",
            "assessment_schema_version": 1,
            "profile": "standard",
            "generated_unix_seconds": 20,
            "source_path": "results/device/run",
            "files": [{"path": file_path, "sha256": digest, "size_bytes": contents.len()}]
        }]
    });
    let path = root.join("catalog.json");
    fs::write(&path, serde_json::to_vec(&catalog).unwrap()).unwrap();
    path.to_string_lossy().into_owned()
}

#[test]
fn selects_exact_id_or_latest_device_entry() {
    let directory = tempfile::tempdir().unwrap();
    let source = write_catalog(directory.path(), "report.json", b"report", None);
    let catalog = read_catalog(&source).unwrap();
    assert_eq!(catalog.entries().len(), 2);
    assert_eq!(
        catalog
            .select_compatible("old-id", "standard", 1)
            .unwrap()
            .assessment_id,
        "old-id"
    );
    assert_eq!(
        catalog
            .select_compatible("apple-m4-pro-24gb", "standard", 1)
            .unwrap()
            .assessment_id,
        "new-id"
    );
    assert_eq!(
        catalog
            .select_compatible("apple-m4-pro-24gb", "standard", 1)
            .unwrap()
            .assessment_id,
        "new-id"
    );
}

#[test]
fn downloads_and_verifies_all_files_into_cache() {
    let directory = tempfile::tempdir().unwrap();
    let source = write_catalog(directory.path(), "raw/report.json", b"trusted", None);
    let catalog = read_catalog(&format!("file://{source}")).unwrap();
    let destination = download_assessment(
        &format!("file://{source}"),
        catalog.select_compatible("new-id", "standard", 1).unwrap(),
        &directory.path().join("cache"),
    )
    .unwrap();
    assert_eq!(
        fs::read(destination.join("raw/report.json")).unwrap(),
        b"trusted"
    );
}

#[test]
fn rejects_hash_mismatch() {
    let directory = tempfile::tempdir().unwrap();
    let source = write_catalog(
        directory.path(),
        "report.json",
        b"tampered",
        Some("0".repeat(64)),
    );
    let catalog = read_catalog(&source).unwrap();
    let error = download_assessment(
        &source,
        catalog.select_compatible("new-id", "standard", 1).unwrap(),
        &directory.path().join("cache"),
    )
    .unwrap_err();
    assert!(error.to_string().contains("SHA-256"));
}

#[test]
fn rejects_path_traversal() {
    let catalog: PublishedCatalog = serde_json::from_value(serde_json::json!({
        "catalog_schema_version": 1,
        "assessments": [{
            "assessment_id": "safe-id",
            "device_label": "device",
            "tool_version": "0.1.3",
            "assessment_schema_version": 1,
            "profile": "standard",
            "generated_unix_seconds": 1,
            "source_path": "../private",
            "files": [{"path": "report.json", "sha256": "0".repeat(64), "size_bytes": 1}]
        }]
    }))
    .unwrap();
    let directory = tempfile::tempdir().unwrap();
    let error =
        download_assessment("catalog.json", &catalog.assessments[0], directory.path()).unwrap_err();
    assert!(error.to_string().contains("unsafe source_path"));
}
