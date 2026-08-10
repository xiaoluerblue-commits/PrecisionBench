mod assessment;
mod backend;
mod bandwidth;
mod benchmark;
mod cli;
mod compare;
mod compare_results;
mod decode;
mod end_to_end;
mod error;
pub mod format;
mod hardware;
mod publish_workflow;
mod published;
mod report;
mod report_plot;
mod submission;
mod suite;

use std::process::ExitCode;

use clap::Parser;
use cli::{Cli, Command};
use error::Result;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Assess(args) => {
            let submit = args.submit;
            let yes = args.yes;
            let dry_run = args.submit_dry_run;
            let output = args.output.clone();
            let github_token = args.github_token.clone();
            assessment::run(args)?;
            if submit {
                publish_workflow::submit_assessment(
                    &output,
                    "kingfs/PrecisionBench",
                    "master",
                    None,
                    yes,
                    dry_run,
                    github_token.as_deref(),
                )?;
            }
            Ok(())
        }
        Command::Info(args) => {
            let hardware = hardware::HardwareInfo::detect();
            if args.json {
                println!("{}", serde_json::to_string_pretty(&hardware)?);
            } else {
                println!("{hardware}");
            }
            Ok(())
        }
        Command::Gemm(args) => benchmark::run_gemm(args),
        Command::Bandwidth(args) => bandwidth::run(args),
        Command::Decode(args) => decode::run(args),
        Command::Suite(args) => suite::run(args),
        Command::Compare(args) => compare::run(args),
        Command::PreparePublicResults(args) => compare_results::prepare_public(args),
        Command::Submit(args) => publish_workflow::run(args),
        Command::EndToEnd(args) => end_to_end::run(args),
    }
}
