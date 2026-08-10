use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::{
    cli::{CompareArgs, PreparePublicResultsArgs},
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
    tool_versions: Vec<String>,
    profile: String,
    baseline_machine: String,
    warnings: Vec<String>,
    machines: Vec<MachineOutput>,
    cases: Vec<ComparedCase>,
}

#[derive(Debug, Serialize)]
struct MachineOutput {
    label: String,
    tool_version: String,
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

#[derive(Debug)]
pub(crate) struct PreparedPublicBundle {
    pub assessment_id: String,
    pub device_label: String,
    pub relative_result_path: PathBuf,
}

pub(crate) fn run(args: CompareArgs) -> Result<()> {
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
        .map(|path| resolve_assessment(path).and_then(|root| load_assessment(&root)))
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
    for warning in &output.warnings {
        eprintln!("warning: {warning}");
    }
    println!("Comparison: {}/summary.md", args.output.display());
    Ok(())
}

fn resolve_assessment(path: &Path) -> Result<PathBuf> {
    if path.join("report.json").is_file() && path.join("raw").is_dir() {
        return Ok(path.to_owned());
    }
    let mut candidates = fs::read_dir(path)?
        .filter_map(std::result::Result::ok)
        .map(|entry| entry.path())
        .filter(|child| child.join("report.json").is_file() && child.join("raw").is_dir())
        .collect::<Vec<_>>();
    candidates.sort();
    match candidates.as_slice() {
        [only] => Ok(only.clone()),
        [] => Err(invalid(format!(
            "{} is not an assessment directory: expected report.json and raw/, either directly or in one profile subdirectory",
            path.display()
        ))),
        _ => Err(invalid(format!(
            "{} contains multiple assessment profile directories; pass one explicitly",
            path.display()
        ))),
    }
}

pub(crate) fn prepare_public(args: PreparePublicResultsArgs) -> Result<()> {
    prepare_public_bundle(&args.input, &args.output, None)?;
    Ok(())
}

pub(crate) fn prepare_public_bundle(
    input: &Path,
    output: &Path,
    source_revision: Option<&str>,
) -> Result<PreparedPublicBundle> {
    if let Some(revision) = source_revision.filter(|value| !value.trim().is_empty())
        && (!(7..=64).contains(&revision.len())
            || !revision.bytes().all(|byte| byte.is_ascii_hexdigit()))
    {
        return Err(invalid(
            "source revision must be a 7-to-64 character hexadecimal commit ID",
        ));
    }
    let loaded = load_assessment(input)?;
    if output.exists() {
        return Err(invalid(format!(
            "output directory already exists: {}",
            output.display()
        )));
    }
    let report_path = input.join("report.json");
    let report_bytes = fs::read(&report_path)?;
    let assessment_id = hex_digest(&report_bytes);
    let report: Value = serde_json::from_slice(&report_bytes)?;
    let environment = read_json(&input.join("environment.json"))?;
    reject_private_data(&report, "report.json")?;
    reject_private_data(&environment, "environment.json")?;
    fs::create_dir_all(output.join("raw"))?;
    fs::copy(input.join("report.json"), output.join("report.json"))?;
    fs::copy(
        input.join("environment.json"),
        output.join("environment.json"),
    )?;
    if input.join("summary.md").is_file() {
        fs::copy(input.join("summary.md"), output.join("summary.md"))?;
    }
    for case in loaded.completed.values() {
        let relative = case
            .raw_report
            .as_deref()
            .ok_or_else(|| invalid(format!("completed case {} has no raw report", case.id)))?;
        validate_relative_raw_path(relative)?;
        let source = input.join(relative);
        let raw = read_json(&source)?;
        reject_private_data(&raw, relative)?;
        fs::copy(source, output.join(relative))?;
    }
    let mut metadata = serde_json::json!({
        "public_schema_version": 1,
        "assessment_id": assessment_id,
        "device_label": loaded.label,
        "chip_or_cpu": loaded.input.hardware.chip_or_cpu,
        "memory_bytes": loaded.input.hardware.memory_bytes,
        "precisionbench_tool_version": loaded.input.tool_version,
        "profile": loaded.input.profile,
        "publication_consent": true,
        "source_kind": "assessment"
    });
    if let Some(revision) = source_revision.filter(|value| !value.trim().is_empty()) {
        metadata["source_revision"] = Value::String(revision.to_owned());
    }
    if let Ok(executable) = std::env::current_exe()
        && let Ok(bytes) = fs::read(executable)
    {
        metadata["binary_sha256"] = Value::String(hex_digest(&bytes));
    }
    write_json(&output.join("metadata.json"), &metadata)?;
    let relative_result_path = publication_path(&loaded, &assessment_id)?;
    println!("Public-safe assessment copy: {}", output.display());
    Ok(PreparedPublicBundle {
        assessment_id,
        device_label: loaded.label,
        relative_result_path,
    })
}

fn publication_path(loaded: &LoadedAssessment, assessment_id: &str) -> Result<PathBuf> {
    let chip = loaded
        .input
        .hardware
        .chip_or_cpu
        .to_ascii_lowercase()
        .replace([' ', '_'], "-");
    let memory = loaded
        .input
        .hardware
        .memory_bytes
        .map(|bytes| format!("{}gb", bytes / 1024 / 1024 / 1024))
        .unwrap_or_else(|| "unknown-memory".to_owned());
    let values = [
        chip.as_str(),
        memory.as_str(),
        loaded.input.tool_version.as_str(),
        loaded.input.profile.as_str(),
        assessment_id,
    ];
    if values.iter().any(|value| {
        value.is_empty() || *value == "." || *value == ".." || value.contains(['/', '\\'])
    }) {
        return Err(invalid(
            "assessment metadata cannot form a safe publication path",
        ));
    }
    Ok(values.iter().collect())
}

fn hex_digest(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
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
        if input.input.profile != reference.input.profile {
            return Err(invalid(format!(
                "{} uses profile {} but baseline uses {}",
                input.path.display(),
                input.input.profile,
                reference.input.profile
            )));
        }
    }
    let warnings = execution_context_warnings(inputs, baseline);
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
        schema_version: 3,
        assessment_schema_version: ASSESSMENT_SCHEMA_VERSION,
        tool_versions: inputs.iter().fold(Vec::new(), |mut versions, input| {
            if !versions.contains(&input.input.tool_version) {
                versions.push(input.input.tool_version.clone());
            }
            versions
        }),
        profile: reference.input.profile.clone(),
        baseline_machine: reference.label.clone(),
        warnings,
        machines: inputs
            .iter()
            .map(|input| MachineOutput {
                label: input.label.clone(),
                tool_version: input.input.tool_version.clone(),
                chip_or_cpu: input.input.hardware.chip_or_cpu.clone(),
                memory_bytes: input.input.hardware.memory_bytes,
                execution_context: input.input.hardware.execution_context.clone(),
                source: input.path.clone(),
            })
            .collect(),
        cases,
    })
}

fn execution_context_warnings(inputs: &[LoadedAssessment], baseline: usize) -> Vec<String> {
    let reference = &inputs[baseline];
    [
        ("power source", "/power_source/value"),
        ("Low Power Mode", "/low_power_mode/value"),
    ]
    .into_iter()
    .flat_map(|(label, pointer)| {
        let baseline_value = reference
            .input
            .hardware
            .execution_context
            .pointer(pointer);
        inputs.iter().filter_map(move |input| {
            let value = input.input.hardware.execution_context.pointer(pointer);
            (value != baseline_value).then(|| {
                format!(
                    "{} has {}={}, while baseline {} has {}={}; comparison continues because execution context is evidence, not part of the assessment algorithm compatibility key",
                    input.label,
                    label,
                    context_value(value),
                    reference.label,
                    label,
                    context_value(baseline_value)
                )
            })
        })
    })
    .collect()
}

fn context_value(value: Option<&Value>) -> String {
    value.map_or_else(|| "unknown".to_owned(), Value::to_string)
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
    writeln!(writer, "# PrecisionBench 算力对比报告\n")?;
    writeln!(
        writer,
        "基准机器： `{}`  \n评估配置： `{}`  \n工具版本： `{}`\n",
        output.baseline_machine,
        output.profile,
        output.tool_versions.join(", ")
    )?;

    writeln!(writer, "## 对比机器\n")?;
    writeln!(writer, "| 标签 | 芯片/CPU | 内存 | 工具版本 | 角色 |")?;
    writeln!(writer, "|---|---|---:|---|---|")?;
    for machine in &output.machines {
        let memory = machine
            .memory_bytes
            .map(|bytes| format!("{} GiB", bytes / 1024 / 1024 / 1024))
            .unwrap_or_else(|| "未知".to_owned());
        let role = if machine.label == output.baseline_machine {
            "baseline"
        } else {
            "candidate"
        };
        writeln!(
            writer,
            "| {} | {} | {} | {} | {} |",
            machine.label, machine.chip_or_cpu, memory, machine.tool_version, role
        )?;
    }

    if !output.warnings.is_empty() {
        writeln!(writer, "\n## 执行环境警告\n")?;
        for warning in &output.warnings {
            writeln!(writer, "- {warning}")?;
        }
    }

    writeln!(writer, "\n## 分组对比结果\n")?;
    for (group, title, note) in comparison_sections() {
        let cases = output
            .cases
            .iter()
            .filter(|case| comparison_group_matches(group, &case.identity.result_group))
            .collect::<Vec<_>>();
        if cases.is_empty() {
            continue;
        }
        writeln!(writer, "### {title}\n\n{note}\n")?;
        write!(writer, "| 测试项 | 单位")?;
        for machine in &output.machines {
            write!(writer, " | {} | 相对基准", machine.label)?;
        }
        writeln!(
            writer,
            " |\n|---|---{}|",
            "|---:|---:".repeat(output.machines.len())
        )?;
        for case in cases {
            write!(
                writer,
                "| {} | {}",
                comparison_case_label(&case.identity.id),
                case.identity.metric_unit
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
        writeln!(writer)?;
    }

    writeln!(
        writer,
        "## 如何阅读相对基准\n\n表中的 `相对基准` 为当前机器指标除以 baseline 指标。`1.20×` 表示该指标高 20%，`0.80×` 表示该指标为基准的 80%。这里比较的是吞吐/速率指标，因此数值越高通常越好；它不是延迟倍数。只有完整语义兼容的 case 才会进入表格。\n\n## 指标与名词解释\n\n| 术语 | 含义 |\n|---|---|\n| baseline | 由输入顺序或 `--baseline` 指定的基准机器，所有倍数均相对它计算。 |\n| Wall 中位延迟 | 正式样本的同步主机墙钟时间中位数；GPU 路径包含提交与等待完成。比较 JSON/CSV 中仍保留该值。 |\n| CV | 变异系数，用于观察样本相对抖动；越低通常越稳定，应结合 raw samples 判断。 |\n| GFLOP/s | 每秒十亿次逻辑浮点操作，是指定路径在当前规模下的 achieved throughput，不是理论峰值。 |\n| equivalent GFLOP/s | 按逻辑 GEMM 工作量换算的 decode-compute 等效速率，不表示原生 INT4、FP4 或 IQ 硬件指令。 |\n| G integer op/s | 每秒十亿次逻辑整数操作，用于 W8A8/INT32，不能与 FLOP/s 混称。 |\n| Gelement/s | 每秒解码的十亿个逻辑元素；decode-only 不包含 GEMM。 |\n| GB/s | 显式算法计数流量，不是 memory-controller 测得的物理 DRAM 带宽。 |\n| storage / compute / accumulator | 数据存储格式、实际计算类型与累加类型，三者必须分别理解。 |\n\n## 解释边界\n\n- 表中结果来自记录的 API 或 kernel 路径，不代表硬件理论峰值。\n- 低比特 equivalent rate 是软件 decode-compute 指标，不是原生低比特 TOPS。\n- End-to-end 包含的工作多于 kernel-only GEMM，不能跨分组直接排名。\n- `comparison.json` 和各输入目录 `raw/` 中的原始样本是权威数据；Markdown 用于阅读。\n- 工具版本可以不同；assessment schema、profile、case identity 和 raw schema 决定算法兼容性。供电状态和 Low Power Mode 作为环境证据保留，差异会明确警告但不会阻止比较。"
    )?;
    Ok(())
}

fn comparison_sections() -> [(&'static str, &'static str, &'static str); 5] {
    [
        (
            "standard-float-gemm",
            "标准浮点 GEMM",
            "稠密矩阵乘法是神经网络线性层与科学计算的核心算子。本节比较 FP32、FP16-product/FP32-accumulate 和 BF16-storage/FP32-compute 的 achieved throughput；系统库与自定义 kernel 是不同执行路径。",
        ),
        (
            "integer-low-bit-gemm",
            "整数与低比特 GEMM",
            "本节观察量化 GEMM 的解码与计算成本。W8A16、W4A16、MXFP4 与 IQ 是软件 decode-compute；W8A8 使用整数运算单位。不同单位和算术语义不能只按显示数值直接排名。",
        ),
        (
            "bandwidth",
            "显式流量带宽",
            "本节比较大工作集 read、write 与 copy 的显式内存访问吞吐。字节数来自算法访问计数，是 counted traffic，不是物理 DRAM 流量。",
        ),
        (
            "decode",
            "CPU Decode-only",
            "本节隔离观察 packed/码本/scale 格式解码到预分配 FP32 输出的成本；量化、分配和 GEMM 不在计时范围内。",
        ),
        (
            "end-to-end",
            "End-to-end",
            "本节包含报告声明的资源分配、输入准备、执行、同步与结果消费，更接近完整调用；不能与 kernel-only GEMM 吞吐混排。",
        ),
    ]
}

fn comparison_group_matches(section: &str, actual: &str) -> bool {
    section == actual
        || matches!(
            (section, actual),
            ("standard-float-gemm", "standard-floating-gemm")
                | ("integer-low-bit-gemm", "quantized-gemm")
        )
}

fn comparison_case_label(id: &str) -> &str {
    match id {
        "gemm-cpu-reference" => "FP32 · CPU reference",
        "gemm-accelerate" => "FP32 · Accelerate SGEMM",
        "gemm-mps" => "FP32 · MPS",
        "gemm-metal" => "FP32 · custom Metal",
        "gemm-metal-fp16" => "FP16 product / FP32 accumulate",
        "gemm-metal-bf16-fp32" => "BF16 storage / FP32 compute",
        "gemm-cpu-w8a16" => "W8A16 / FP32 accumulate · CPU",
        "gemm-metal-w8a8" => "W8A8 / INT32 accumulate · GPU",
        "gemm-metal-w4a16" => "W4A16 / FP32 accumulate · GPU",
        "gemm-metal-mxfp4" => "OCP MXFP4 / FP32 accumulate · GPU",
        "gemm-metal-iq2-xxs" => "GGML IQ2_XXS / FP32 accumulate · GPU",
        "gemm-metal-iq3-xxs" => "GGML IQ3_XXS / FP32 accumulate · GPU",
        "bandwidth-cpu-reference-read" => "read · CPU",
        "bandwidth-metal-read" => "read · GPU",
        "bandwidth-cpu-reference-write" => "write · CPU",
        "bandwidth-metal-write" => "write · GPU",
        "bandwidth-cpu-reference-copy" => "copy · CPU",
        "bandwidth-metal-copy" => "copy · GPU",
        "decode-w4a16" => "W4A16 decode",
        "decode-mxfp4" => "OCP MXFP4 decode",
        "decode-iq2-xxs" => "GGML IQ2_XXS decode",
        "decode-iq3-xxs" => "GGML IQ3_XXS decode",
        "end-to-end-cpu-reference" => "FP32 allocation-to-result · CPU",
        "end-to-end-metal-fp32" => "FP32 allocation-to-result · GPU",
        _ => id,
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidConfiguration(message.into())
}
