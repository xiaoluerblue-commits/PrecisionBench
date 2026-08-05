use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(name = "precision-bench", version, about)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Print facts that can be detected without guessing SKU specifications.
    Info,
    /// Run a dense matrix multiplication benchmark.
    Gemm(GemmArgs),
}

#[derive(Clone, Debug, Args)]
pub struct GemmArgs {
    #[arg(long, default_value_t = 256, value_parser = positive_usize)]
    pub m: usize,
    #[arg(long, default_value_t = 256, value_parser = positive_usize)]
    pub n: usize,
    #[arg(long, default_value_t = 256, value_parser = positive_usize)]
    pub k: usize,
    /// Number of recorded samples. Percentiles are computed from all samples.
    #[arg(long, default_value_t = 20, value_parser = positive_usize)]
    pub runs: usize,
    /// Unrecorded iterations used to initialize code and data paths.
    #[arg(long, default_value_t = 3)]
    pub warmup: usize,
    /// Deterministic input seed recorded in the report.
    #[arg(long, default_value_t = 0x5eed_u64)]
    pub seed: u64,
    #[arg(long)]
    pub export_json: Option<PathBuf>,
    #[arg(long)]
    pub export_csv: Option<PathBuf>,
}

fn positive_usize(value: &str) -> std::result::Result<usize, String> {
    let parsed = value
        .parse::<usize>()
        .map_err(|_| format!("{value:?} is not a positive integer"))?;
    if parsed == 0 {
        Err("value must be greater than zero".into())
    } else {
        Ok(parsed)
    }
}
