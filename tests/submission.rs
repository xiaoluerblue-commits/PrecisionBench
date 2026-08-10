#[path = "../src/submission.rs"]
mod submission;

use std::fs;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use submission::{SubmissionConfig, build_plan, submit};

fn environment_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(())).lock().unwrap()
}

fn config(source_dir: PathBuf) -> SubmissionConfig {
    SubmissionConfig {
        source_dir,
        repository: "kingfs/PrecisionBench".into(),
        base_branch: "main".into(),
        destination: "results/apple-m4-pro/24gb/0.1.3/standard/run-id".into(),
        dry_run: true,
        github_token: None,
    }
}

#[test]
fn dry_run_enumerates_files_without_invoking_gh() {
    let _guard = environment_lock();
    let directory = tempfile::tempdir().unwrap();
    fs::create_dir(directory.path().join("raw")).unwrap();
    fs::write(directory.path().join("report.json"), b"report").unwrap();
    fs::write(directory.path().join("raw/case.json"), b"raw").unwrap();
    let previous = std::env::var_os("PRECISIONBENCH_GH_BIN");
    unsafe { std::env::set_var("PRECISIONBENCH_GH_BIN", "/definitely/not/a/program") };

    let outcome = submit(&config(directory.path().to_owned())).unwrap();

    match previous {
        Some(value) => unsafe { std::env::set_var("PRECISIONBENCH_GH_BIN", value) },
        None => unsafe { std::env::remove_var("PRECISIONBENCH_GH_BIN") },
    }
    assert_eq!(outcome.pull_request_url, None);
    assert_eq!(outcome.plan.files.len(), 2);
    assert_eq!(
        outcome.plan.files[0].repository_path,
        "results/apple-m4-pro/24gb/0.1.3/standard/run-id/raw/case.json"
    );
    assert_eq!(outcome.plan.files[1].size, 6);
}

#[cfg(unix)]
#[test]
fn creates_git_objects_and_returns_pull_request_url_with_fake_gh() {
    use std::os::unix::fs::PermissionsExt;

    let _guard = environment_lock();
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("public");
    fs::create_dir(&source).unwrap();
    fs::write(source.join("report.json"), b"{}\n").unwrap();
    let fake_gh = directory.path().join("fake-gh");
    let log = directory.path().join("calls.log");
    fs::write(
        &fake_gh,
        r#"#!/bin/sh
printf '%s\n' "$*" >> "$PRECISIONBENCH_FAKE_GH_LOG"
if [ "$GH_TOKEN" = "test-token" ]; then printf 'TOKEN_SET\n' >> "$PRECISIONBENCH_FAKE_GH_LOG"; fi
if [ "$HTTPS_PROXY" = "http://proxy.test:8080" ]; then printf 'PROXY_SET\n' >> "$PRECISIONBENCH_FAKE_GH_LOG"; fi
if [ "$GH_HTTP_TIMEOUT" = "60" ]; then printf 'TIMEOUT_SET\n' >> "$PRECISIONBENCH_FAKE_GH_LOG"; fi
case "$*" in
  "api user --jq .login") printf 'friend\n' ;;
  *"/contents/"*) printf 'gh: Not Found (HTTP 404)\n' >&2; exit 1 ;;
  "api repos/friend/PrecisionBench --silent") printf 'gh: Not Found (HTTP 404)\n' >&2; exit 1 ;;
  *"git/ref/heads/main"*) printf 'base-sha\n' ;;
  *"git/commits/base-sha"*) printf 'base-tree-sha\n' ;;
  *"git/blobs"*) cat >/dev/null; printf 'blob-sha\n' ;;
  *"git/trees"*) cat >/dev/null; printf 'tree-sha\n' ;;
  *"git/commits"*) cat >/dev/null; printf 'commit-sha\n' ;;
  *"git/refs"*) cat >/dev/null ;;
  *"/pulls"*) cat >/dev/null; printf 'https://github.com/kingfs/PrecisionBench/pull/42\n' ;;
esac
"#,
    )
    .unwrap();
    let mut permissions = fs::metadata(&fake_gh).unwrap().permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(&fake_gh, permissions).unwrap();
    let previous_bin = std::env::var_os("PRECISIONBENCH_GH_BIN");
    let previous_log = std::env::var_os("PRECISIONBENCH_FAKE_GH_LOG");
    let previous_proxy = std::env::var_os("HTTPS_PROXY");
    unsafe {
        std::env::set_var("PRECISIONBENCH_GH_BIN", &fake_gh);
        std::env::set_var("PRECISIONBENCH_FAKE_GH_LOG", &log);
        std::env::set_var("HTTPS_PROXY", "http://proxy.test:8080");
    }

    let mut input = config(source);
    input.dry_run = false;
    input.github_token = Some("test-token".into());
    let outcome = submit(&input).unwrap();

    match previous_bin {
        Some(value) => unsafe { std::env::set_var("PRECISIONBENCH_GH_BIN", value) },
        None => unsafe { std::env::remove_var("PRECISIONBENCH_GH_BIN") },
    }
    match previous_log {
        Some(value) => unsafe { std::env::set_var("PRECISIONBENCH_FAKE_GH_LOG", value) },
        None => unsafe { std::env::remove_var("PRECISIONBENCH_FAKE_GH_LOG") },
    }
    match previous_proxy {
        Some(value) => unsafe { std::env::set_var("HTTPS_PROXY", value) },
        None => unsafe { std::env::remove_var("HTTPS_PROXY") },
    }

    assert_eq!(
        outcome.pull_request_url.as_deref(),
        Some("https://github.com/kingfs/PrecisionBench/pull/42")
    );
    let calls = fs::read_to_string(log).unwrap();
    assert!(calls.contains("TOKEN_SET"));
    assert!(calls.contains("PROXY_SET"));
    assert!(calls.contains("TIMEOUT_SET"));
    assert!(!calls.contains("test-token"));
    let expected = [
        "api user --jq .login",
        "repo fork kingfs/PrecisionBench --clone=false",
        "git/ref/heads/main",
        "git/commits/base-sha",
        "git/blobs",
        "git/trees",
        "git/commits",
        "git/refs",
        "/pulls",
    ];
    let mut position = 0;
    for needle in expected {
        let found = calls[position..]
            .find(needle)
            .unwrap_or_else(|| panic!("missing {needle:?} in fake-gh calls:\n{calls}"));
        position += found + needle.len();
    }
}

#[cfg(unix)]
#[test]
fn repository_owner_submits_directly_without_forking() {
    use std::os::unix::fs::PermissionsExt;

    let _guard = environment_lock();
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("public");
    fs::create_dir(&source).unwrap();
    fs::write(source.join("report.json"), b"{}\n").unwrap();
    let fake_gh = directory.path().join("fake-gh");
    let log = directory.path().join("calls.log");
    fs::write(
        &fake_gh,
        r#"#!/bin/sh
printf '%s\n' "$*" >> "$PRECISIONBENCH_FAKE_GH_LOG"
case "$*" in
  "api user --jq .login") printf 'kingfs\n' ;;
  *"/contents/"*) printf 'gh: Not Found (HTTP 404)\n' >&2; exit 1 ;;
  *"git/ref/heads/main"*) printf 'base-sha\n' ;;
  *"git/commits/base-sha"*) printf 'base-tree-sha\n' ;;
  *"git/blobs"*) cat >/dev/null; printf 'blob-sha\n' ;;
  *"git/trees"*) cat >/dev/null; printf 'tree-sha\n' ;;
  *"git/commits"*) cat >/dev/null; printf 'commit-sha\n' ;;
  *"git/refs"*) cat >/dev/null ;;
  *"/pulls"*) cat >/dev/null; printf 'https://github.com/kingfs/PrecisionBench/pull/43\n' ;;
esac
"#,
    )
    .unwrap();
    let mut permissions = fs::metadata(&fake_gh).unwrap().permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(&fake_gh, permissions).unwrap();
    let previous_bin = std::env::var_os("PRECISIONBENCH_GH_BIN");
    let previous_log = std::env::var_os("PRECISIONBENCH_FAKE_GH_LOG");
    unsafe {
        std::env::set_var("PRECISIONBENCH_GH_BIN", &fake_gh);
        std::env::set_var("PRECISIONBENCH_FAKE_GH_LOG", &log);
    }

    let mut input = config(source);
    input.dry_run = false;
    let outcome = submit(&input).unwrap();

    match previous_bin {
        Some(value) => unsafe { std::env::set_var("PRECISIONBENCH_GH_BIN", value) },
        None => unsafe { std::env::remove_var("PRECISIONBENCH_GH_BIN") },
    }
    match previous_log {
        Some(value) => unsafe { std::env::set_var("PRECISIONBENCH_FAKE_GH_LOG", value) },
        None => unsafe { std::env::remove_var("PRECISIONBENCH_FAKE_GH_LOG") },
    }

    assert_eq!(
        outcome.pull_request_url.as_deref(),
        Some("https://github.com/kingfs/PrecisionBench/pull/43")
    );
    let calls = fs::read_to_string(log).unwrap();
    assert!(!calls.contains("repo fork"));
    assert!(calls.contains("repos/kingfs/PrecisionBench/git/blobs"));
}

#[test]
fn rejects_unsafe_destination_paths() {
    let directory = tempfile::tempdir().unwrap();
    fs::write(directory.path().join("report.json"), b"{}").unwrap();
    for unsafe_path in ["/results/run", "results/../private", "./results"] {
        let mut input = config(directory.path().to_owned());
        input.destination = unsafe_path.into();
        assert!(
            build_plan(&input)
                .unwrap_err()
                .to_string()
                .contains("destination")
        );
    }
}

#[cfg(unix)]
#[test]
fn rejects_symlinks_in_submission_directory() {
    use std::os::unix::fs::symlink;

    let directory = tempfile::tempdir().unwrap();
    fs::write(directory.path().join("report.json"), b"{}").unwrap();
    symlink(
        directory.path().join("report.json"),
        directory.path().join("alias.json"),
    )
    .unwrap();

    let error = build_plan(&config(directory.path().to_owned())).unwrap_err();
    assert!(error.to_string().contains("symlink"));
}
