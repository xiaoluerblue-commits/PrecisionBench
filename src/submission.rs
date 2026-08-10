use serde_json::{Value, json};
use std::env;
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone)]
pub(crate) struct SubmissionConfig {
    pub source_dir: PathBuf,
    pub repository: String,
    pub base_branch: String,
    pub destination: PathBuf,
    pub dry_run: bool,
    pub github_token: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SubmissionFile {
    pub relative_path: PathBuf,
    pub repository_path: String,
    pub size: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SubmissionPlan {
    pub repository: String,
    pub base_branch: String,
    pub destination: String,
    pub files: Vec<SubmissionFile>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SubmissionOutcome {
    pub plan: SubmissionPlan,
    pub pull_request_url: Option<String>,
}

#[derive(Debug)]
pub(crate) struct SubmissionError(String);

impl fmt::Display for SubmissionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for SubmissionError {}

pub(crate) fn submit(config: &SubmissionConfig) -> Result<SubmissionOutcome, SubmissionError> {
    let plan = build_plan(config)?;
    if config.dry_run {
        return Ok(SubmissionOutcome {
            plan,
            pull_request_url: None,
        });
    }

    let runner = GhRunner::from_environment(config.github_token.as_deref());
    let login = runner
        .run_read(&["api", "user", "--jq", ".login"])
        .map_err(|error| {
            SubmissionError(format!(
                "GitHub authentication failed: {error}; run `gh auth login`, set GH_TOKEN, or pass --github-token (GH_TOKEN is recommended for automation)"
            ))
        })?;
    let login = required_line("GitHub login", &login)?;
    let (repository_owner, repository_name) = split_repository(&config.repository)?;
    let submission_repository = if login == repository_owner {
        config.repository.clone()
    } else {
        format!("{login}/{repository_name}")
    };

    let existing_endpoint = format!(
        "repos/{}/contents/{}/metadata.json?ref={}",
        config.repository, plan.destination, config.base_branch
    );
    if runner.exists(&existing_endpoint)? {
        return Err(SubmissionError(format!(
            "assessment destination already exists in {}: {}",
            config.repository, plan.destination
        )));
    }

    if login != repository_owner {
        let fork_endpoint = format!("repos/{submission_repository}");
        if runner.exists(&fork_endpoint)? {
            let parent = runner.run_read(&["api", &fork_endpoint, "--jq", ".parent.full_name"])?;
            if required_line("fork parent", &parent)? != config.repository {
                return Err(SubmissionError(format!(
                    "{submission_repository} exists but is not a fork of {}",
                    config.repository
                )));
            }
        } else {
            runner.run(&["repo", "fork", &config.repository, "--clone=false"], None)?;
        }
    }

    let base_endpoint = format!(
        "repos/{}/git/ref/heads/{}",
        config.repository, config.base_branch
    );
    let base_sha = runner.run_read(&["api", &base_endpoint, "--jq", ".object.sha"])?;
    let base_sha = required_line("upstream base SHA", &base_sha)?;
    let commit_endpoint = format!("repos/{}/git/commits/{base_sha}", config.repository);
    let base_tree = runner.run_read(&["api", &commit_endpoint, "--jq", ".tree.sha"])?;
    let base_tree = required_line("upstream base tree SHA", &base_tree)?;

    let mut tree_entries = Vec::with_capacity(plan.files.len());
    for file in &plan.files {
        let bytes = fs::read(config.source_dir.join(&file.relative_path)).map_err(|error| {
            SubmissionError(format!(
                "failed to read submission file {}: {error}",
                file.relative_path.display()
            ))
        })?;
        let payload = json!({"content": encode_base64(&bytes), "encoding": "base64"});
        let endpoint = format!("repos/{submission_repository}/git/blobs");
        let sha = runner.run_idempotent(
            &[
                "api", &endpoint, "--method", "POST", "--input", "-", "--jq", ".sha",
            ],
            Some(&payload),
        )?;
        tree_entries.push(json!({
            "path": file.repository_path,
            "mode": "100644",
            "type": "blob",
            "sha": required_line("blob SHA", &sha)?,
        }));
    }

    let tree_payload = json!({"base_tree": base_tree, "tree": tree_entries});
    let tree_endpoint = format!("repos/{submission_repository}/git/trees");
    let tree_sha = runner.run_idempotent(
        &[
            "api",
            &tree_endpoint,
            "--method",
            "POST",
            "--input",
            "-",
            "--jq",
            ".sha",
        ],
        Some(&tree_payload),
    )?;
    let tree_sha = required_line("tree SHA", &tree_sha)?;

    let commit_payload = json!({
        "message": "data: submit PrecisionBench assessment",
        "tree": tree_sha,
        "parents": [base_sha],
    });
    let commit_endpoint = format!("repos/{submission_repository}/git/commits");
    let commit_sha = runner.run_idempotent(
        &[
            "api",
            &commit_endpoint,
            "--method",
            "POST",
            "--input",
            "-",
            "--jq",
            ".sha",
        ],
        Some(&commit_payload),
    )?;
    let commit_sha = required_line("commit SHA", &commit_sha)?;
    let branch = submission_branch()?;

    let ref_payload = json!({"ref": format!("refs/heads/{branch}"), "sha": commit_sha});
    let ref_endpoint = format!("repos/{submission_repository}/git/refs");
    runner.run(
        &["api", &ref_endpoint, "--method", "POST", "--input", "-"],
        Some(&ref_payload),
    )?;

    let pr_payload = json!({
        "title": "data: submit PrecisionBench assessment",
        "head": format!("{login}:{branch}"),
        "base": config.base_branch,
        "body": "Submitted by `precision-bench submit` after public-results validation.",
    });
    let pr_endpoint = format!("repos/{}/pulls", config.repository);
    let pr_url = runner.run(
        &[
            "api",
            &pr_endpoint,
            "--method",
            "POST",
            "--input",
            "-",
            "--jq",
            ".html_url",
        ],
        Some(&pr_payload),
    )?;

    Ok(SubmissionOutcome {
        plan,
        pull_request_url: Some(required_line("pull request URL", &pr_url)?.to_owned()),
    })
}

pub(crate) fn build_plan(config: &SubmissionConfig) -> Result<SubmissionPlan, SubmissionError> {
    validate_repository(&config.repository)?;
    validate_segment("base branch", &config.base_branch)?;
    let destination = safe_relative_path(&config.destination, "results destination")?;
    if !destination.starts_with("results/") {
        return Err(SubmissionError(
            "results destination must be inside the repository results/ directory".into(),
        ));
    }
    let metadata = fs::symlink_metadata(&config.source_dir).map_err(|error| {
        SubmissionError(format!(
            "cannot inspect submission directory {}: {error}",
            config.source_dir.display()
        ))
    })?;
    if metadata.file_type().is_symlink() {
        return Err(SubmissionError(format!(
            "submission source cannot be a symlink: {}",
            config.source_dir.display()
        )));
    }
    if !metadata.is_dir() {
        return Err(SubmissionError(format!(
            "submission source is not a directory: {}",
            config.source_dir.display()
        )));
    }

    let mut files = Vec::new();
    enumerate_files(&config.source_dir, Path::new(""), &destination, &mut files)?;
    if files.is_empty() {
        return Err(SubmissionError(
            "submission directory contains no files".into(),
        ));
    }
    files.sort_by(|left, right| left.repository_path.cmp(&right.repository_path));
    Ok(SubmissionPlan {
        repository: config.repository.clone(),
        base_branch: config.base_branch.clone(),
        destination: destination.clone(),
        files,
    })
}

fn enumerate_files(
    root: &Path,
    relative: &Path,
    destination: &str,
    files: &mut Vec<SubmissionFile>,
) -> Result<(), SubmissionError> {
    let directory = root.join(relative);
    let entries = fs::read_dir(&directory).map_err(|error| {
        SubmissionError(format!(
            "cannot read directory {}: {error}",
            directory.display()
        ))
    })?;
    for entry in entries {
        let entry = entry.map_err(|error| {
            SubmissionError(format!(
                "cannot read entry in {}: {error}",
                directory.display()
            ))
        })?;
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path).map_err(|error| {
            SubmissionError(format!("cannot inspect {}: {error}", path.display()))
        })?;
        let child_relative = relative.join(entry.file_name());
        let child = safe_relative_path(&child_relative, "submission file")?;
        if metadata.file_type().is_symlink() {
            return Err(SubmissionError(format!(
                "submission directory contains a symlink: {}",
                child_relative.display()
            )));
        }
        if metadata.is_dir() {
            enumerate_files(root, &child_relative, destination, files)?;
        } else if metadata.is_file() {
            files.push(SubmissionFile {
                relative_path: child_relative,
                repository_path: format!("{destination}/{child}"),
                size: metadata.len(),
            });
        } else {
            return Err(SubmissionError(format!(
                "submission directory contains a non-regular file: {}",
                child_relative.display()
            )));
        }
    }
    Ok(())
}

fn safe_relative_path(path: &Path, label: &str) -> Result<String, SubmissionError> {
    if path.as_os_str().is_empty() || path.is_absolute() {
        return Err(SubmissionError(format!(
            "{label} must be a non-empty relative path"
        )));
    }
    let mut parts = Vec::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => parts.push(
                part.to_str()
                    .ok_or_else(|| SubmissionError(format!("{label} must contain valid UTF-8")))?,
            ),
            _ => {
                return Err(SubmissionError(format!(
                    "{label} cannot contain '.', '..', a root, or a path prefix"
                )));
            }
        }
    }
    if parts.is_empty() {
        return Err(SubmissionError(format!("{label} must not be empty")));
    }
    Ok(parts.join("/"))
}

fn validate_repository(repository: &str) -> Result<(), SubmissionError> {
    let (owner, name) = split_repository(repository)?;
    validate_segment("repository owner", owner)?;
    validate_segment("repository name", name)
}

fn split_repository(repository: &str) -> Result<(&str, &str), SubmissionError> {
    let mut parts = repository.split('/');
    match (parts.next(), parts.next(), parts.next()) {
        (Some(owner), Some(name), None) if !owner.is_empty() && !name.is_empty() => {
            Ok((owner, name))
        }
        _ => Err(SubmissionError(
            "GitHub repository must use the owner/name form".into(),
        )),
    }
}

fn validate_segment(label: &str, value: &str) -> Result<(), SubmissionError> {
    if value.is_empty()
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'/'))
        || value.contains("..")
        || value.starts_with('/')
    {
        return Err(SubmissionError(format!("invalid {label}: {value:?}")));
    }
    Ok(())
}

fn required_line<'a>(label: &str, output: &'a str) -> Result<&'a str, SubmissionError> {
    let value = output.trim();
    if value.is_empty() || value.lines().count() != 1 {
        Err(SubmissionError(format!("gh returned an invalid {label}")))
    } else {
        Ok(value)
    }
}

fn submission_branch() -> Result<String, SubmissionError> {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| SubmissionError(format!("system clock is before Unix epoch: {error}")))?
        .as_millis();
    Ok(format!(
        "precisionbench-submit-{timestamp}-{}",
        std::process::id()
    ))
}

struct GhRunner {
    executable: String,
    github_token: Option<String>,
}

impl GhRunner {
    fn from_environment(github_token: Option<&str>) -> Self {
        Self {
            executable: env::var("PRECISIONBENCH_GH_BIN").unwrap_or_else(|_| "gh".into()),
            github_token: github_token.map(str::to_owned),
        }
    }

    fn command(&self) -> Command {
        let mut command = Command::new(&self.executable);
        if env::var_os("GH_HTTP_TIMEOUT").is_none() {
            command.env("GH_HTTP_TIMEOUT", "60");
        }
        if let Some(token) = &self.github_token {
            command.env("GH_TOKEN", token);
        }
        command
    }

    fn run(&self, arguments: &[&str], payload: Option<&Value>) -> Result<String, SubmissionError> {
        let mut command = self.command();
        command
            .args(arguments)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if payload.is_some() {
            command.stdin(Stdio::piped());
        } else {
            command.stdin(Stdio::null());
        }
        let mut child = command.spawn().map_err(|error| {
            SubmissionError(format!(
                "failed to start GitHub CLI {:?}: {error}; install gh and authenticate with `gh auth login`",
                self.executable
            ))
        })?;
        let mut input_error = None;
        if let Some(payload) = payload {
            let bytes = serde_json::to_vec(payload).map_err(|error| {
                SubmissionError(format!("cannot encode GitHub request: {error}"))
            })?;
            match child.stdin.take() {
                Some(mut stdin) => {
                    if let Err(error) = stdin.write_all(&bytes) {
                        input_error = Some(format!("failed to send request to gh: {error}"));
                    }
                }
                None => input_error = Some("failed to open gh standard input".into()),
            }
        }
        let output = child
            .wait_with_output()
            .map_err(|error| SubmissionError(format!("failed while waiting for gh: {error}")))?;
        if let Some(input_error) = input_error {
            let detail = String::from_utf8_lossy(&output.stderr).trim().to_owned();
            return Err(SubmissionError(if detail.is_empty() {
                input_error
            } else {
                format!("{input_error}: {detail}")
            }));
        }
        if !output.status.success() {
            let detail = String::from_utf8_lossy(&output.stderr).trim().to_owned();
            return Err(SubmissionError(format!(
                "GitHub CLI command failed ({}): {}",
                arguments.join(" "),
                if detail.is_empty() {
                    "no error details"
                } else {
                    &detail
                }
            )));
        }
        String::from_utf8(output.stdout)
            .map_err(|_| SubmissionError("GitHub CLI returned non-UTF-8 output".into()))
    }

    fn run_read(&self, arguments: &[&str]) -> Result<String, SubmissionError> {
        self.run_idempotent(arguments, None)
    }

    fn run_idempotent(
        &self,
        arguments: &[&str],
        payload: Option<&Value>,
    ) -> Result<String, SubmissionError> {
        let mut last_error = None;
        for attempt in 0..5 {
            match self.run(arguments, payload) {
                Ok(output) => return Ok(output),
                Err(error) if is_transient_network_error(&error.0) => {
                    last_error = Some(error);
                    if attempt < 4 {
                        thread::sleep(Duration::from_millis(500 * (attempt + 1)));
                    }
                }
                Err(error) => return Err(error),
            }
        }
        Err(last_error.expect("read retry loop always records an error"))
    }

    fn exists(&self, endpoint: &str) -> Result<bool, SubmissionError> {
        match self.run_read(&["api", endpoint, "--silent"]) {
            Ok(_) => Ok(true),
            Err(error) if error.0.contains("HTTP 404") => Ok(false),
            Err(error) => Err(error),
        }
    }
}

fn is_transient_network_error(message: &str) -> bool {
    [
        "TLS handshake timeout",
        "unexpected EOF",
        "connection reset by peer",
        "connection refused",
        "i/o timeout",
        "context deadline exceeded",
        "Broken pipe",
    ]
    .iter()
    .any(|needle| message.contains(needle))
}

fn encode_base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut encoded = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let bits = (u32::from(chunk[0]) << 16)
            | (u32::from(*chunk.get(1).unwrap_or(&0)) << 8)
            | u32::from(*chunk.get(2).unwrap_or(&0));
        encoded.push(ALPHABET[((bits >> 18) & 0x3f) as usize] as char);
        encoded.push(ALPHABET[((bits >> 12) & 0x3f) as usize] as char);
        encoded.push(if chunk.len() > 1 {
            ALPHABET[((bits >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        encoded.push(if chunk.len() > 2 {
            ALPHABET[(bits & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    encoded
}
