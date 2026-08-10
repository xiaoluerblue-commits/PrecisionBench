use std::{
    fs,
    io::{self, IsTerminal, Write},
    path::{Path, PathBuf},
    process,
    time::{SystemTime, UNIX_EPOCH},
};

use crate::{
    cli::SubmitArgs,
    compare_results::prepare_public_bundle,
    error::{Error, Result},
    submission::{SubmissionConfig, submit},
};

pub(crate) fn run(args: SubmitArgs) -> Result<()> {
    submit_assessment(
        &args.input,
        &args.repository,
        &args.base,
        args.source_revision.as_deref(),
        args.yes,
        args.dry_run,
        args.github_token.as_deref(),
    )
}

pub(crate) fn submit_assessment(
    input: &Path,
    repository: &str,
    base: &str,
    source_revision: Option<&str>,
    yes: bool,
    dry_run: bool,
    github_token: Option<&str>,
) -> Result<()> {
    let temporary = TemporaryDirectory::new()?;
    let public = temporary.path.join("bundle");
    let prepared = prepare_public_bundle(input, &public, source_revision)?;
    let destination = PathBuf::from("results").join(&prepared.relative_result_path);

    println!("Publication plan:");
    println!("  assessment: {}", prepared.assessment_id);
    println!("  device: {}", prepared.device_label);
    println!("  repository: {repository}");
    println!("  destination: {}", destination.display());
    println!("  public files only; local paths and private fields were rejected");

    if !dry_run && !yes {
        confirm_publication()?;
    }

    let outcome = submit(&SubmissionConfig {
        source_dir: public,
        repository: repository.to_owned(),
        base_branch: base.to_owned(),
        destination,
        dry_run,
        github_token: github_token.map(str::to_owned),
    })
    .map_err(|error| Error::InvalidConfiguration(error.to_string()))?;

    println!("Prepared {} public file(s)", outcome.plan.files.len());
    if let Some(url) = outcome.pull_request_url {
        println!("Pull request: {url}");
    } else {
        println!("Dry run complete; GitHub was not contacted");
    }
    Ok(())
}

fn confirm_publication() -> Result<()> {
    if !io::stdin().is_terminal() {
        return Err(Error::InvalidConfiguration(
            "submission requires publication consent; rerun with --yes in non-interactive environments"
                .to_owned(),
        ));
    }
    print!("Publish this hardware assessment in a public GitHub pull request? [y/N] ");
    io::stdout().flush()?;
    let mut answer = String::new();
    io::stdin().read_line(&mut answer)?;
    if !matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
        return Err(Error::InvalidConfiguration(
            "publication was not confirmed".to_owned(),
        ));
    }
    Ok(())
}

struct TemporaryDirectory {
    path: PathBuf,
}

impl TemporaryDirectory {
    fn new() -> Result<Self> {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("precisionbench-submit-{}-{nonce}", process::id()));
        fs::create_dir(&path)?;
        Ok(Self { path })
    }
}

impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}
