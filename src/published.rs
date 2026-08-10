use std::{
    fs,
    path::{Component, Path, PathBuf},
    process::Command,
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const CATALOG_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct PublishedCatalog {
    pub catalog_schema_version: u32,
    #[serde(default)]
    pub repository_revision: Option<String>,
    pub assessments: Vec<PublishedAssessment>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct PublishedAssessment {
    pub assessment_id: String,
    pub device_label: String,
    pub tool_version: String,
    pub assessment_schema_version: u32,
    pub profile: String,
    pub generated_unix_seconds: u64,
    pub source_path: String,
    pub files: Vec<PublishedFile>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct PublishedFile {
    pub path: String,
    pub sha256: String,
    pub size_bytes: u64,
}

#[derive(Debug, thiserror::Error)]
pub enum PublishedError {
    #[error("published catalog I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("published catalog JSON is invalid: {0}")]
    Json(#[from] serde_json::Error),
    #[error("published catalog is invalid: {0}")]
    InvalidCatalog(String),
    #[error("published assessment not found: {0}")]
    NotFound(String),
    #[error("published download failed: {0}")]
    Download(String),
    #[error("published file verification failed: {0}")]
    Verification(String),
}

pub type Result<T> = std::result::Result<T, PublishedError>;

impl PublishedCatalog {
    pub fn entries(&self) -> &[PublishedAssessment] {
        &self.assessments
    }

    pub fn select_compatible(
        &self,
        selector: &str,
        profile: &str,
        assessment_schema_version: u32,
    ) -> Result<&PublishedAssessment> {
        let matches_selector = |entry: &&PublishedAssessment| {
            entry.assessment_id == selector || entry.device_label == selector
        };
        self.assessments
            .iter()
            .filter(matches_selector)
            .filter(|entry| {
                entry.profile == profile
                    && entry.assessment_schema_version == assessment_schema_version
            })
            .max_by_key(|entry| {
                (
                    u8::from(entry.assessment_id == selector),
                    entry.generated_unix_seconds,
                )
            })
            .ok_or_else(|| {
                PublishedError::NotFound(format!(
                    "{selector} with profile {profile:?} and assessment schema {assessment_schema_version}"
                ))
            })
    }
}

pub fn read_catalog(source: &str) -> Result<PublishedCatalog> {
    let bytes = read_source(source)?;
    let catalog: PublishedCatalog = serde_json::from_slice(&bytes)?;
    validate_catalog(&catalog)?;
    Ok(catalog)
}

pub fn download_assessment(
    catalog_source: &str,
    assessment: &PublishedAssessment,
    cache_directory: &Path,
) -> Result<PathBuf> {
    validate_entry(assessment)?;
    let destination = cache_directory.join(&assessment.assessment_id);
    for file in &assessment.files {
        let relative = safe_relative_path(&file.path, "file path")?;
        let target = destination.join(&relative);
        let bytes = if target.is_file() {
            let cached = fs::read(&target)?;
            if verify_bytes(file, &cached).is_ok() {
                continue;
            }
            fetch_file(catalog_source, assessment, &file.path)?
        } else {
            fetch_file(catalog_source, assessment, &file.path)?
        };
        verify_bytes(file, &bytes)?;
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(target, bytes)?;
    }
    Ok(destination)
}

fn validate_catalog(catalog: &PublishedCatalog) -> Result<()> {
    if catalog.catalog_schema_version != CATALOG_SCHEMA_VERSION {
        return Err(PublishedError::InvalidCatalog(format!(
            "unsupported schema {}, expected {CATALOG_SCHEMA_VERSION}",
            catalog.catalog_schema_version
        )));
    }
    for entry in &catalog.assessments {
        validate_entry(entry)?;
    }
    Ok(())
}

fn validate_entry(entry: &PublishedAssessment) -> Result<()> {
    safe_cache_component(&entry.assessment_id)?;
    safe_relative_path(&entry.source_path, "source_path")?;
    if entry.files.is_empty() {
        return Err(PublishedError::InvalidCatalog(format!(
            "assessment {} has no files",
            entry.assessment_id
        )));
    }
    for file in &entry.files {
        safe_relative_path(&file.path, "file path")?;
        if file.sha256.len() != 64 || !file.sha256.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(PublishedError::InvalidCatalog(format!(
                "invalid SHA-256 for {}",
                file.path
            )));
        }
    }
    Ok(())
}

fn safe_cache_component(value: &str) -> Result<()> {
    let path = safe_relative_path(value, "assessment_id")?;
    if path.components().count() != 1 {
        return Err(PublishedError::InvalidCatalog(format!(
            "assessment_id must be a single path component: {value}"
        )));
    }
    Ok(())
}

fn safe_relative_path(value: &str, field: &str) -> Result<PathBuf> {
    let path = Path::new(value);
    if value.is_empty()
        || path.is_absolute()
        || path
            .components()
            .any(|part| !matches!(part, Component::Normal(_)))
    {
        return Err(PublishedError::InvalidCatalog(format!(
            "unsafe {field}: {value}"
        )));
    }
    Ok(path.to_owned())
}

fn fetch_file(
    catalog_source: &str,
    assessment: &PublishedAssessment,
    file_path: &str,
) -> Result<Vec<u8>> {
    if catalog_source.starts_with("https://") {
        let base = catalog_source
            .rsplit_once('/')
            .map(|(base, _)| base)
            .ok_or_else(|| PublishedError::Download("catalog URL has no parent".to_owned()))?;
        return read_source(&format!("{base}/{}/{}", assessment.source_path, file_path));
    }
    if catalog_source.contains("://") && !catalog_source.starts_with("file://") {
        return Err(PublishedError::Download(
            "remote published sources must use HTTPS".to_owned(),
        ));
    }
    let catalog_path = local_path(catalog_source)?;
    let parent = catalog_path
        .parent()
        .ok_or_else(|| PublishedError::Download("local catalog path has no parent".to_owned()))?;
    fs::read(parent.join(&assessment.source_path).join(file_path)).map_err(Into::into)
}

fn read_source(source: &str) -> Result<Vec<u8>> {
    if source.starts_with("https://") {
        let curl = std::env::var_os("PRECISIONBENCH_CURL_BIN").unwrap_or_else(|| "curl".into());
        let output = Command::new(curl)
            .args(["--fail", "--location", "--silent", "--show-error", source])
            .output()?;
        if !output.status.success() {
            return Err(PublishedError::Download(
                String::from_utf8_lossy(&output.stderr).trim().to_owned(),
            ));
        }
        return Ok(output.stdout);
    }
    if source.contains("://") && !source.starts_with("file://") {
        return Err(PublishedError::Download(
            "remote published sources must use HTTPS".to_owned(),
        ));
    }
    fs::read(local_path(source)?).map_err(Into::into)
}

fn local_path(source: &str) -> Result<PathBuf> {
    if let Some(path) = source.strip_prefix("file://") {
        if path.is_empty() {
            return Err(PublishedError::Download("empty file URL".to_owned()));
        }
        Ok(PathBuf::from(path))
    } else {
        Ok(PathBuf::from(source))
    }
}

fn verify_bytes(file: &PublishedFile, bytes: &[u8]) -> Result<()> {
    if bytes.len() as u64 != file.size_bytes {
        return Err(PublishedError::Verification(format!(
            "{} has size {}, expected {}",
            file.path,
            bytes.len(),
            file.size_bytes
        )));
    }
    let actual = format!("{:x}", Sha256::digest(bytes));
    if !actual.eq_ignore_ascii_case(&file.sha256) {
        return Err(PublishedError::Verification(format!(
            "{} has SHA-256 {actual}, expected {}",
            file.path, file.sha256
        )));
    }
    Ok(())
}
