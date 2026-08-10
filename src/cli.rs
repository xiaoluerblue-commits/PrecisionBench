use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};

#[derive(Debug, Parser)]
#[command(name = "precision-bench", version, about)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Automatically detect supported capabilities and generate an assessment bundle.
    Assess(AssessArgs),
    /// Print facts that can be detected without guessing SKU specifications.
    Info(InfoArgs),
    /// Run a dense matrix multiplication benchmark.
    Gemm(GemmArgs),
    /// Measure explicit streaming CPU memory traffic (not hardware-counter DRAM traffic).
    Bandwidth(BandwidthArgs),
    /// Measure CPU unpack/dequantization separately from GEMM.
    Decode(DecodeArgs),
    /// Run a reproducible, rotated multi-backend/workload experiment.
    Suite(SuiteArgs),
    /// Compare raw GEMM JSON reports or assessment result directories.
    Compare(CompareArgs),
    /// Validate and copy an assessment bundle into a public-safe directory.
    PreparePublicResults(PreparePublicResultsArgs),
    /// Publish a completed assessment as a GitHub pull request without cloning the repository.
    Submit(SubmitArgs),
    /// Measure an explicitly scoped allocation-to-result GEMM scenario.
    EndToEnd(EndToEndArgs),
}

#[derive(Clone, Debug, Args)]
pub struct AssessArgs {
    /// Assessment duration and coverage preset.
    #[arg(long, value_enum, default_value_t = AssessProfile::Standard)]
    pub profile: AssessProfile,
    /// Human-readable report language. JSON field names remain stable English identifiers.
    #[arg(long, value_enum, default_value_t = ReportLanguage::Chinese)]
    pub language: ReportLanguage,
    /// Directory receiving summary.md, report.json, environment.json, and raw reports.
    #[arg(long, default_value = "precisionbench-results")]
    pub output: PathBuf,
    /// Deterministic input seed recorded in every report.
    #[arg(long, default_value_t = 0x5eed_u64)]
    pub seed: u64,
    /// Prepare the completed assessment and open a GitHub pull request.
    #[arg(long)]
    pub submit: bool,
    /// Confirm publication consent without an interactive prompt (requires --submit).
    #[arg(long, requires = "submit")]
    pub yes: bool,
    /// Validate and show the publication plan without contacting GitHub (requires --submit).
    #[arg(long = "dry-run", requires = "submit")]
    pub submit_dry_run: bool,
    /// GitHub token used only for submission (prefer GH_TOKEN to avoid shell history).
    #[arg(long, requires = "submit", value_name = "TOKEN")]
    pub github_token: Option<String>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum AssessProfile {
    Quick,
    Standard,
    Full,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReportLanguage {
    Chinese,
    English,
}

#[derive(Clone, Debug, Args)]
pub struct EndToEndArgs {
    /// Execution path. Metal FP32 includes shared-resource upload and readback copies.
    #[arg(long, value_enum, default_value_t = EndToEndBackendKind::CpuReference)]
    pub backend: EndToEndBackendKind,
    #[arg(long, default_value_t = 256, value_parser = positive_usize)]
    pub m: usize,
    #[arg(long, default_value_t = 256, value_parser = positive_usize)]
    pub n: usize,
    #[arg(long, default_value_t = 256, value_parser = positive_usize)]
    pub k: usize,
    #[arg(long = "min-runs", alias = "runs", default_value_t = 20, value_parser = positive_usize)]
    pub min_runs: usize,
    #[arg(long, default_value_t = 1.0, value_parser = non_negative_f64)]
    pub min_duration: f64,
    #[arg(long, default_value_t = 1000, value_parser = positive_usize)]
    pub max_runs: usize,
    #[arg(long, default_value_t = 3)]
    pub warmup: usize,
    #[arg(long, default_value_t = 0x5eed_u64)]
    pub seed: u64,
    #[arg(long)]
    pub export_json: Option<PathBuf>,
    #[arg(long)]
    pub export_csv: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum EndToEndBackendKind {
    CpuReference,
    MetalFp32,
}

#[derive(Clone, Debug, Args)]
pub struct CompareArgs {
    /// Two raw reports/directories, or one local assessment with --published.
    #[arg(num_args = 0..)]
    pub inputs: Vec<PathBuf>,
    /// Compare against a merged assessment ID or device label from the published catalog.
    #[arg(long = "published")]
    pub published: Vec<String>,
    /// List assessments in the published catalog and exit.
    #[arg(long)]
    pub list_published: bool,
    /// Published catalog URL (HTTPS, or file:// for offline use).
    #[arg(
        long,
        default_value = "https://kingfs.github.io/PrecisionBench/catalog.json"
    )]
    pub catalog_url: String,
    /// Cache directory for verified published assessments.
    #[arg(long)]
    pub cache_dir: Option<PathBuf>,
    /// Print the comparison as JSON instead of human-readable text.
    #[arg(long)]
    pub json: bool,
    /// Also write the structured comparison to this JSON file.
    #[arg(long)]
    pub export_json: Option<PathBuf>,
    /// Directory receiving comparison.json, comparison.csv, and summary.md.
    #[arg(long, default_value = "precisionbench-comparison")]
    pub output: PathBuf,
    /// Zero-based input index used as the speedup baseline.
    #[arg(long, default_value_t = 0)]
    pub baseline: usize,
}

#[derive(Clone, Debug, Args)]
pub struct PreparePublicResultsArgs {
    /// A PrecisionBench assessment directory.
    pub input: PathBuf,
    /// New directory receiving the validated public copy.
    pub output: PathBuf,
}

#[derive(Clone, Debug, Args)]
pub struct SubmitArgs {
    /// Completed PrecisionBench assessment directory.
    pub input: PathBuf,
    /// Confirm publication consent without an interactive prompt.
    #[arg(long)]
    pub yes: bool,
    /// Validate and show the publication plan without contacting GitHub.
    #[arg(long)]
    pub dry_run: bool,
    /// GitHub repository receiving the pull request.
    #[arg(long, default_value = "kingfs/PrecisionBench")]
    pub repository: String,
    /// Upstream base branch.
    #[arg(long, default_value = "master")]
    pub base: String,
    /// Optional source revision recorded as provenance in metadata.json.
    #[arg(long)]
    pub source_revision: Option<String>,
    /// GitHub token used for this submission (prefer GH_TOKEN to avoid shell history).
    #[arg(long, value_name = "TOKEN")]
    pub github_token: Option<String>,
}

#[derive(Clone, Debug, Args)]
pub struct DecodeArgs {
    /// Packed storage format to decode into FP32 values.
    #[arg(long, value_enum)]
    pub format: DecodeFormat,
    /// Number of logical scalar weights (metadata bytes are reported separately).
    #[arg(long, default_value_t = 16_777_216, value_parser = positive_usize)]
    pub elements: usize,
    /// K-axis weights sharing one scale. Used by W4A16.
    #[arg(long, default_value_t = 32, value_parser = positive_usize)]
    pub group_size: usize,
    #[arg(long = "min-runs", alias = "runs", default_value_t = 20, value_parser = positive_usize)]
    pub min_runs: usize,
    #[arg(long, default_value_t = 1.0, value_parser = non_negative_f64)]
    pub min_duration: f64,
    #[arg(long, default_value_t = 1000, value_parser = positive_usize)]
    pub max_runs: usize,
    #[arg(long, default_value_t = 3)]
    pub warmup: usize,
    #[arg(long, default_value_t = 0x5eed_u64)]
    pub seed: u64,
    #[arg(long)]
    pub export_json: Option<PathBuf>,
    #[arg(long)]
    pub export_csv: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum DecodeFormat {
    W4a16,
    Mxfp4,
    Iq2Xxs,
    Iq3Xxs,
}

#[derive(Clone, Debug, Args)]
pub struct InfoArgs {
    /// Emit the detected facts and structured capability observations as JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Clone, Debug, Args)]
pub struct SuiteArgs {
    /// GEMM backends to rotate. The order is the first round's order.
    #[arg(long, value_enum, value_delimiter = ',', default_values_t = [BackendKind::CpuReference, BackendKind::Accelerate, BackendKind::Metal])]
    pub backends: Vec<BackendKind>,
    /// Bandwidth backends to rotate independently from GEMM implementations.
    #[arg(long, value_enum, value_delimiter = ',', default_values_t = [BandwidthBackendKind::CpuReference, BandwidthBackendKind::Metal])]
    pub bandwidth_backends: Vec<BandwidthBackendKind>,
    /// Workloads included in each rotated round.
    #[arg(long, value_enum, value_delimiter = ',', default_values_t = [SuiteWorkload::Gemm])]
    pub workloads: Vec<SuiteWorkload>,
    /// Number of rotated rounds. Each configured case is attempted once per round.
    #[arg(long, default_value_t = 3, value_parser = positive_usize)]
    pub rounds: usize,
    #[arg(long, default_value_t = 256, value_parser = positive_usize)]
    pub m: usize,
    #[arg(long, default_value_t = 256, value_parser = positive_usize)]
    pub n: usize,
    #[arg(long, default_value_t = 256, value_parser = positive_usize)]
    pub k: usize,
    /// K-axis weights per scale when a W4A16 backend is included.
    #[arg(long, default_value_t = 32, value_parser = positive_usize)]
    pub group_size: usize,
    /// Working-set bytes for bandwidth workload cases.
    #[arg(long, default_value_t = 268_435_456, value_parser = positive_usize)]
    pub bandwidth_bytes: usize,
    #[arg(long = "min-runs", default_value_t = 20, value_parser = positive_usize)]
    pub min_runs: usize,
    #[arg(long, default_value_t = 1.0, value_parser = non_negative_f64)]
    pub min_duration: f64,
    #[arg(long, default_value_t = 1000, value_parser = positive_usize)]
    pub max_runs: usize,
    #[arg(long, default_value_t = 3)]
    pub warmup: usize,
    #[arg(long, default_value_t = 0x5eed_u64)]
    pub seed: u64,
    #[arg(long)]
    pub export_json: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum SuiteWorkload {
    Gemm,
    BandwidthRead,
    BandwidthWrite,
    BandwidthCopy,
}

#[derive(Clone, Debug, Args)]
pub struct BandwidthArgs {
    /// Execution implementation. `auto` selects Metal on macOS and CPU elsewhere.
    #[arg(long, value_enum, default_value_t = BandwidthBackendKind::Auto)]
    pub backend: BandwidthBackendKind,
    /// Streaming access pattern and the bytes counted for each iteration.
    #[arg(long, value_enum, default_value_t = BandwidthOperation::Copy)]
    pub operation: BandwidthOperation,
    /// Requested working-set size in bytes (allocation is rounded to whole u64 elements).
    #[arg(long, default_value_t = 268_435_456, value_parser = positive_usize)]
    pub bytes: usize,
    #[arg(long = "min-runs", alias = "runs", default_value_t = 20, value_parser = positive_usize)]
    pub min_runs: usize,
    #[arg(long, default_value_t = 1.0, value_parser = non_negative_f64)]
    pub min_duration: f64,
    #[arg(long, default_value_t = 1000, value_parser = positive_usize)]
    pub max_runs: usize,
    #[arg(long, default_value_t = 3)]
    pub warmup: usize,
    #[arg(long, default_value_t = 0x5eed_u64)]
    pub seed: u64,
    #[arg(long)]
    pub export_json: Option<PathBuf>,
    #[arg(long)]
    pub export_csv: Option<PathBuf>,
    #[arg(long)]
    pub export_png: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum BandwidthOperation {
    /// Read every element and consume a checksum; counted traffic is one working set.
    Read,
    /// Write every element; counted traffic is one working set.
    Write,
    /// Copy source to destination; counted traffic is source read plus destination write.
    Copy,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum BandwidthBackendKind {
    Auto,
    CpuReference,
    /// Metal compute read/write and blit copy (macOS only).
    Metal,
}

#[derive(Clone, Debug, Args)]
pub struct GemmArgs {
    /// Execution implementation. Accelerate is available only on macOS.
    #[arg(long, value_enum, default_value_t = BackendKind::Auto)]
    pub backend: BackendKind,
    #[arg(long, default_value_t = 256, value_parser = positive_usize)]
    pub m: usize,
    #[arg(long, default_value_t = 256, value_parser = positive_usize)]
    pub n: usize,
    #[arg(long, default_value_t = 256, value_parser = positive_usize)]
    pub k: usize,
    /// K-axis weights per FP32 scale for group-wise W4A16 or CPU W8A16.
    #[arg(long, default_value_t = 32, value_parser = positive_usize)]
    pub group_size: usize,
    /// Minimum recorded samples. `--runs` is retained as an alias.
    #[arg(long = "min-runs", alias = "runs", default_value_t = 20, value_parser = positive_usize)]
    pub min_runs: usize,
    /// Minimum accumulated measured time in seconds (0 disables this condition).
    #[arg(long, default_value_t = 1.0, value_parser = non_negative_f64)]
    pub min_duration: f64,
    /// Safety cap even when the minimum duration has not been reached.
    #[arg(long, default_value_t = 1000, value_parser = positive_usize)]
    pub max_runs: usize,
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
    /// Derived PNG trend view. Raw JSON samples remain authoritative.
    #[arg(long)]
    pub export_png: Option<PathBuf>,
    /// Quantity plotted by `--export-png`.
    #[arg(long, value_enum, default_value_t = GemmPlotMetric::OperationRate)]
    pub png_metric: GemmPlotMetric,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum GemmPlotMetric {
    Latency,
    OperationRate,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum BackendKind {
    /// Accelerate on macOS, otherwise the portable reference backend.
    Auto,
    /// Deliberately simple, portable correctness baseline.
    CpuReference,
    /// CPU software W8 storage decode + FP16 activation + FP32 GEMM reference.
    CpuW8a16,
    /// Apple's Accelerate framework using CBLAS SGEMM.
    Accelerate,
    /// Apple's MPSMatrixMultiplication FP32 system-library GPU path.
    Mps,
    /// Auditable custom Metal FP32 compute kernel (macOS only).
    Metal,
    /// Auditable custom Metal GEMM with FP16 operands and FP32 accumulation.
    MetalFp16,
    /// BF16 storage converted explicitly to FP32 multiplication and accumulation.
    MetalBf16Fp32,
    /// Fused packed signed INT4 weight decode + FP16 activation + FP32 accumulation.
    MetalW4a16,
    /// Signed INT8 operands, scalar integer multiply and exact INT32 accumulation.
    MetalW8a8,
    /// OCP MXFP4 packed weight decode + FP16 activation + FP32 accumulation.
    MetalMxfp4,
    /// Pinned GGML IQ2_XXS decode + FP16 activation + FP32 accumulation.
    MetalIq2Xxs,
    /// Pinned GGML IQ3_XXS decode + FP16 activation + FP32 accumulation.
    MetalIq3Xxs,
    /// Optional MLX framework reference (currently unavailable; see ADR 0001).
    Mlx,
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

fn non_negative_f64(value: &str) -> std::result::Result<f64, String> {
    let parsed = value
        .parse::<f64>()
        .map_err(|_| format!("{value:?} is not a non-negative finite number"))?;
    if parsed.is_finite() && parsed >= 0.0 {
        Ok(parsed)
    } else {
        Err("value must be finite and non-negative".into())
    }
}
