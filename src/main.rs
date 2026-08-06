mod backend;
mod bandwidth;
mod benchmark;
mod cli;
mod decode;
mod error;
pub mod format;
mod hardware;
mod report;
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
        Command::Info => {
            println!("{}", hardware::HardwareInfo::detect());
            Ok(())
        }
        Command::Gemm(args) => benchmark::run_gemm(args),
        Command::Bandwidth(args) => bandwidth::run(args),
        Command::Decode(args) => decode::run(args),
        Command::Suite(args) => suite::run(args),
    }
}
