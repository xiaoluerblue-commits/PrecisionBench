use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    cli::{CompareResultsArgs, PreparePublicResultsArgs},
    error::{Error, Result},
};

const ASSESSMENT_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Deserialize)]
struct AssessmentInput {
    schema_version: u32,
    tool_version: String,
    profile: String,
    status: String,
    hardware: HardwareInput,
    cases: Vec<CaseInput>,
}

#[derive(Debug, Deserialize)]
struct HardwareInput {
    chip_or_cpu: String,
    memory_bytes: Option<u64>,
    execution_context: Value,
}

#[derive(Clone, Debug, Deserialize)]
struct CaseInput {
    id: String,
    category: String,
    result_group: String,
    status: String,
    backend: Option<String>,
    workload: Option<String>,
    workload_size: Option<String>,
    device_group: Option<String>,
    storage_datatype: Option<String>,
    compute_datatype: Option<String>,
    accumulator_datatype: Option<String>,
    metric_value: Option<f64>,
    metric_unit: Option<String>,
    median_wall_ms: Option<f64>,
    coefficient_of_variation: Option<f64>,
    samples: Option<u64>,
    raw_report: Option<String>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
struct CaseIdentity {
    id: String,
    category: String,
    result_group: String,
    backend: Option<String>,
    workload: Option<String>,
    workload_size: Option<String>,
    device_group: Option<String>,
    storage_datatype: Option<String>,
    compute_datatype: Option<String>,
    accumulator_datatype: Option<String>,
    metric_unit: String,
}

#[derive(Debug, Serialize)]
struct ComparisonOutput {
    schema_version: u32,
    assessment_schema_version: u32,
    tool_version: String,
    profile: String,
    baseline_machine: String,
    machines: Vec<MachineOutput>,
    cases: Vec<ComparedCase>,
}

#[derive(Debug, Serialize)]
struct MachineOutput {
    label: String,
    chip_or_cpu: String,
    memory_bytes: Option<u64>,
    execution_context: Value,
    source: PathBuf,
}

#[derive(Debug, Serialize)]
struct ComparedCase {
    identity: CaseIdentity,
    measurements: Vec<Measurement>,
}

#[derive(Debug, Serialize)]
struct Measurement {
    machine: String,
    metric_value: f64,
    speedup_vs_baseline: f64,
    median_wall_ms: f64,
    coefficient_of_variation: f64,
    samples: u64,
}

struct LoadedAssessment {
    path: PathBuf,
    input: AssessmentInput,
    label: String,
    completed: BTreeMap<String, CaseInput>,
}

pub(crate) fn run(args: CompareResultsArgs) -> Result<()> {
    if args.baseline >= args.inputs.len() {
        return Err(invalid(format!(
            "baseline index {} is outside {} inputs",
            args.baseline,
            args.inputs.len()
        )));
    }
    let loaded = args
        .inputs
        .iter()
        .map(|path| load_assessment(path))
        .collect::<Result<Vec<_>>>()?;
    ensure_unique_labels(&loaded)?;
    let output = compare_assessments(&loaded, args.baseline)?;
    if args.output.exists() {
        return Err(invalid(format!(
            "output directory already exists: {}",
            args.output.display()
        )));
    }
    fs::create_dir_all(&args.output)?;
    write_json(&args.output.join("comparison.json"), &output)?;
    write_csv(&args.output.join("comparison.csv"), &output)?;
    write_markdown(&args.output.join("summary.md"), &output)?;
    println!(
        "Compared {} machines across {} compatible cases",
        output.machines.len(),
        output.cases.len()
    );
    println!("Comparison: {}/summary.md", args.output.display());
    Ok(())
}

pub(crate) fn prepare_public(args: PreparePublicResultsArgs) -> Result<()> {
    let loaded = load_assessment(&args.input)?;
    if args.output.exists() {
        return Err(invalid(format!(
            "output directory already exists: {}",
            args.output.display()
        )));
    }
    let report = read_json(&args.input.join("report.json"))?;
    let environment = read_json(&args.input.join("environment.json"))?;
    reject_private_data(&report, "report.json")?;
    reject_private_data(&environment, "environment.json")?;
    fs::create_dir_all(args.output.join("raw"))?;
    fs::copy(
        args.input.join("report.json"),
        args.output.join("report.json"),
    )?;
    fs::copy(
        args.input.join("environment.json"),
        args.output.join("environment.json"),
    )?;
    if args.input.join("summary.md").is_file() {
        fs::copy(
            args.input.join("summary.md"),
            args.output.join("summary.md"),
        )?;
    }
    for case in loaded.completed.values() {
        let relative = case
            .raw_report
            .as_deref()
            .ok_or_else(|| invalid(format!("completed case {} has no raw report", case.id)))?;
        validate_relative_raw_path(relative)?;
        let source = args.input.join(relative);
        let raw = read_json(&source)?;
        reject_private_data(&raw, relative)?;
        fs::copy(source, args.output.join(relative))?;
    }
    let metadata = serde_json::json!({
        "public_schema_version": 1,
        "device_label": loaded.label,
        "chip_or_cpu": loaded.input.hardware.chip_or_cpu,
        "memory_bytes": loaded.input.hardware.memory_bytes,
        "precisionbench_tool_version": loaded.input.tool_version,
        "profile": loaded.input.profile,
        "publication_consent": true,
        "source_kind": "assessment"
    });
    write_json(&args.output.join("metadata.json"), &metadata)?;
    println!("Public-safe assessment copy: {}", args.output.display());
    Ok(())
}

fn load_assessment(path: &Path) -> Result<LoadedAssessment> {
    let report_path = path.join("report.json");
    let input: AssessmentInput = serde_json::from_reader(File::open(&report_path)?)?;
    if input.schema_version != ASSESSMENT_SCHEMA_VERSION {
        return Err(invalid(format!(
            "{} uses assessment schema {}; expected {}",
            report_path.display(),
            input.schema_version,
            ASSESSMENT_SCHEMA_VERSION
        )));
    }
    if input.status != "completed" {
        return Err(invalid(format!(
            "{} assessment status is {:?}",
            report_path.display(),
            input.status
        )));
    }
    if input.hardware.chip_or_cpu.trim().is_empty() || input.hardware.chip_or_cpu == "unknown" {
        return Err(invalid(format!(
            "{} has no observed chip identity",
            report_path.display()
        )));
    }
    let mut completed = BTreeMap::new();
    for case in &input.cases {
        if case.status == "completed" {
            validate_case(path, case)?;
            if completed.insert(case.id.clone(), case.clone()).is_some() {
                return Err(invalid(format!(
                    "{} contains duplicate case {}",
                    report_path.display(),
                    case.id
                )));
            }
        }
    }
    if completed.is_empty() {
        return Err(invalid(format!(
            "{} contains no completed cases",
            report_path.display()
        )));
    }
    let label = machine_label(&input.hardware);
    Ok(LoadedAssessment {
        path: path.to_owned(),
        input,
        label,
        completed,
    })
}

fn validate_case(root: &Path, case: &CaseInput) -> Result<()> {
    let metric = case
        .metric_value
        .ok_or_else(|| invalid(format!("case {} has no metric", case.id)))?;
    let latency = case
        .median_wall_ms
        .ok_or_else(|| invalid(format!("case {} has no wall median", case.id)))?;
    let cv = case
        .coefficient_of_variation
        .ok_or_else(|| invalid(format!("case {} has no CV", case.id)))?;
    let samples = case
        .samples
        .ok_or_else(|| invalid(format!("case {} has no sample count", case.id)))?;
    if !metric.is_finite()
        || metric <= 0.0
        || !latency.is_finite()
        || latency <= 0.0
        || !cv.is_finite()
        || cv < 0.0
        || samples == 0
    {
        return Err(invalid(format!(
            "case {} has invalid summary metrics",
            case.id
        )));
    }
    let relative = case
        .raw_report
        .as_deref()
        .ok_or_else(|| invalid(format!("case {} has no raw report", case.id)))?;
    validate_relative_raw_path(relative)?;
    let raw = read_json(&root.join(relative))?;
    if raw
        .pointer("/metadata/schema_version")
        .and_then(Value::as_u64)
        != Some(8)
    {
        return Err(invalid(format!(
            "case {} raw report is not schema v8",
            case.id
        )));
    }
    let raw_samples = raw
        .get("samples_ms")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid(format!("case {} raw report has no samples_ms", case.id)))?;
    if raw_samples.len() != samples as usize
        || raw_samples
            .iter()
            .any(|v| v.as_f64().is_none_or(|n| !n.is_finite() || n <= 0.0))
    {
        return Err(invalid(format!(
            "case {} raw samples are invalid or disagree with the assessment",
            case.id
        )));
    }
    Ok(())
}

fn compare_assessments(inputs: &[LoadedAssessment], baseline: usize) -> Result<ComparisonOutput> {
    let reference = &inputs[baseline];
    for input in inputs {
        if input.input.tool_version != reference.input.tool_version
            || input.input.profile != reference.input.profile
        {
            return Err(invalid(format!(
                "{} uses tool/profile {}/{} but baseline uses {}/{}",
                input.path.display(),
                input.input.tool_version,
                input.input.profile,
                reference.input.tool_version,
                reference.input.profile
            )));
        }
        if input.input.hardware.execution_context != reference.input.hardware.execution_context {
            return Err(invalid(format!(
                "{} has execution context incompatible with the baseline (power source or Low Power Mode differs)",
                input.path.display()
            )));
        }
    }
    let mut cases = Vec::new();
    for (id, baseline_case) in &reference.completed {
        let case_identity = identity(baseline_case)?;
        let baseline_metric = baseline_case.metric_value.unwrap_or_default();
        let mut measurements = Vec::new();
        for input in inputs {
            let case = input.completed.get(id).ok_or_else(|| {
                invalid(format!(
                    "{} is missing completed case {}",
                    input.path.display(),
                    id
                ))
            })?;
            let candidate_identity = identity(case)?;
            if candidate_identity != case_identity {
                return Err(invalid(format!(
                    "case {} is semantically incompatible between {} and {}",
                    id,
                    reference.path.display(),
                    input.path.display()
                )));
            }
            let metric = case.metric_value.unwrap_or_default();
            measurements.push(Measurement {
                machine: input.label.clone(),
                metric_value: metric,
                speedup_vs_baseline: metric / baseline_metric,
                median_wall_ms: case.median_wall_ms.unwrap_or_default(),
                coefficient_of_variation: case.coefficient_of_variation.unwrap_or_default(),
                samples: case.samples.unwrap_or_default(),
            });
        }
        cases.push(ComparedCase {
            identity: case_identity,
            measurements,
        });
    }
    for input in inputs {
        if input.completed.len() != reference.completed.len() {
            return Err(invalid(format!(
                "{} has a different completed case set",
                input.path.display()
            )));
        }
    }
    Ok(ComparisonOutput {
        schema_version: 1,
        assessment_schema_version: ASSESSMENT_SCHEMA_VERSION,
        tool_version: reference.input.tool_version.clone(),
        profile: reference.input.profile.clone(),
        baseline_machine: reference.label.clone(),
        machines: inputs
            .iter()
            .map(|input| MachineOutput {
                label: input.label.clone(),
                chip_or_cpu: input.input.hardware.chip_or_cpu.clone(),
                memory_bytes: input.input.hardware.memory_bytes,
                execution_context: input.input.hardware.execution_context.clone(),
                source: input.path.clone(),
            })
            .collect(),
        cases,
    })
}

fn identity(case: &CaseInput) -> Result<CaseIdentity> {
    Ok(CaseIdentity {
        id: case.id.clone(),
        category: case.category.clone(),
        result_group: case.result_group.clone(),
        backend: case.backend.clone(),
        workload: case.workload.clone(),
        workload_size: case.workload_size.clone(),
        device_group: case.device_group.clone(),
        storage_datatype: case.storage_datatype.clone(),
        compute_datatype: case.compute_datatype.clone(),
        accumulator_datatype: case.accumulator_datatype.clone(),
        metric_unit: case
            .metric_unit
            .clone()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| invalid(format!("case {} has no metric unit", case.id)))?,
    })
}

fn machine_label(hardware: &HardwareInput) -> String {
    let chip = hardware
        .chip_or_cpu
        .to_ascii_lowercase()
        .replace([' ', '_'], "-");
    match hardware.memory_bytes {
        Some(bytes) => format!("{}-{}gb", chip, bytes / 1024 / 1024 / 1024),
        None => chip,
    }
}

fn ensure_unique_labels(inputs: &[LoadedAssessment]) -> Result<()> {
    let mut labels = BTreeMap::new();
    for input in inputs {
        if let Some(previous) = labels.insert(input.label.clone(), input.path.clone()) {
            return Err(invalid(format!(
                "machine label {} is ambiguous for {} and {}; use distinct memory configurations or compare one run per configuration",
                input.label,
                previous.display(),
                input.path.display()
            )));
        }
    }
    Ok(())
}

fn validate_relative_raw_path(path: &str) -> Result<()> {
    let value = Path::new(path);
    if value.is_absolute()
        || value
            .components()
            .any(|part| matches!(part, std::path::Component::ParentDir))
        || !path.starts_with("raw/")
    {
        return Err(invalid(format!("unsafe raw report path {path:?}")));
    }
    Ok(())
}

fn reject_private_data(value: &Value, source: &str) -> Result<()> {
    const PRIVATE_KEYS: &[&str] = &[
        "hostname",
        "host_name",
        "username",
        "user_name",
        "serial_number",
        "machine_uuid",
        "binary_path",
        "repository_path",
    ];
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                if PRIVATE_KEYS.contains(&key.as_str()) {
                    return Err(invalid(format!("{source} contains private field {key:?}")));
                }
                reject_private_data(child, source)?;
            }
        }
        Value::Array(items) => {
            for child in items {
                reject_private_data(child, source)?;
            }
        }
        Value::String(text)
            if text.starts_with('/') || text.contains("/Users/") || text.contains("\\Users\\") =>
        {
            return Err(invalid(format!("{source} contains an absolute local path")));
        }
        _ => {}
    }
    Ok(())
}

fn read_json(path: &Path) -> Result<Value> {
    Ok(serde_json::from_reader(File::open(path)?)?)
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    serde_json::to_writer_pretty(&mut writer, value)?;
    writer.write_all(b"\n")?;
    Ok(())
}

fn write_csv(path: &Path, output: &ComparisonOutput) -> Result<()> {
    let mut writer = csv::Writer::from_path(path)?;
    writer.write_record([
        "case",
        "category",
        "machine",
        "metric_value",
        "metric_unit",
        "speedup_vs_baseline",
        "median_wall_ms",
        "coefficient_of_variation",
        "samples",
    ])?;
    for case in &output.cases {
        for measurement in &case.measurements {
            writer.serialize((
                &case.identity.id,
                &case.identity.category,
                &measurement.machine,
                measurement.metric_value,
                &case.identity.metric_unit,
                measurement.speedup_vs_baseline,
                measurement.median_wall_ms,
                measurement.coefficient_of_variation,
                measurement.samples,
            ))?;
        }
    }
    writer.flush()?;
    Ok(())
}

fn write_markdown(path: &Path, output: &ComparisonOutput) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(writer, "# PrecisionBench machine comparison\n")?;
    writeln!(
        writer,
        "Baseline: `{}` · profile: `{}` · tool: `{}`\n",
        output.baseline_machine, output.profile, output.tool_version
    )?;
    write!(writer, "| Case | Unit")?;
    for machine in &output.machines {
        write!(writer, " | {} | vs baseline", machine.label)?;
    }
    writeln!(
        writer,
        " |\n|---|---{}|",
        "|---:|---:".repeat(output.machines.len())
    )?;
    for case in &output.cases {
        write!(
            writer,
            "| {} | {}",
            case.identity.id, case.identity.metric_unit
        )?;
        for measurement in &case.measurements {
            write!(
                writer,
                " | {:.3} | {:.3}×",
                measurement.metric_value, measurement.speedup_vs_baseline
            )?;
        }
        writeln!(writer, " |")?;
    }
    writeln!(
        writer,
        "\nRaw JSON samples remain authoritative. Rates compare only identical assessment cases and execution semantics. Counted bandwidth is not physical DRAM bandwidth; low-bit rates are decode-compute equivalents, not native TOPS."
    )?;
    Ok(())
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidConfiguration(message.into())
}
