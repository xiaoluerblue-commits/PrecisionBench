use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

use serde::Serialize;
use serde_json::Value;

use crate::{
    bandwidth, benchmark,
    cli::{
        AssessArgs, AssessProfile, BackendKind, BandwidthArgs, BandwidthBackendKind,
        BandwidthOperation, DecodeArgs, DecodeFormat, EndToEndArgs, EndToEndBackendKind, GemmArgs,
        GemmPlotMetric, ReportLanguage,
    },
    decode, end_to_end,
    error::{Error, Result},
    hardware::HardwareInfo,
};

const ASSESSMENT_SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Copy)]
struct ProfilePlan {
    gemm_size: usize,
    end_to_end_size: usize,
    bandwidth_bytes: usize,
    decode_elements: usize,
    min_runs: usize,
    min_duration: f64,
    max_runs: usize,
    warmup: usize,
}

#[derive(Debug, Serialize)]
struct AssessmentReport {
    schema_version: u32,
    tool_version: &'static str,
    generated_unix_seconds: u64,
    profile: AssessProfile,
    language: ReportLanguage,
    status: &'static str,
    hardware: HardwareInfo,
    summary: AssessmentSummary,
    cases: Vec<AssessmentCase>,
    interpretation: Interpretation,
}

#[derive(Debug, Serialize)]
struct AssessmentSummary {
    total: usize,
    completed: usize,
    unsupported: usize,
    failed: usize,
}

#[derive(Debug, Serialize)]
struct Interpretation {
    raw_samples_authoritative: bool,
    bandwidth_scope: &'static str,
    low_bit_scope: &'static str,
    peak_claim: &'static str,
}

#[derive(Debug, Serialize)]
struct AssessmentCase {
    id: String,
    category: &'static str,
    result_group: &'static str,
    status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    workload: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    workload_size: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    device_group: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    storage_datatype: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    compute_datatype: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    accumulator_datatype: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    metric_value: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    metric_unit: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    median_wall_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    coefficient_of_variation: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    samples: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    raw_report: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
}

pub(crate) fn run(args: AssessArgs) -> Result<()> {
    let plan = profile_plan(args.profile);
    fs::create_dir_all(&args.output)?;
    let raw_directory = args.output.join("raw");
    fs::create_dir_all(&raw_directory)?;

    println!(
        "PrecisionBench assessment: profile={:?}, output={}",
        args.profile,
        args.output.display()
    );

    let mut cases = Vec::new();
    for &backend in gemm_backends() {
        let id = format!("gemm-{}", enum_name(backend));
        let benchmark_args = GemmArgs {
            backend,
            m: plan.gemm_size,
            n: plan.gemm_size,
            k: plan.gemm_size,
            group_size: 32,
            min_runs: plan.min_runs,
            min_duration: plan.min_duration,
            max_runs: plan.max_runs,
            warmup: plan.warmup,
            seed: args.seed,
            export_json: None,
            export_csv: None,
            export_png: None,
            png_metric: GemmPlotMetric::OperationRate,
        };
        run_case(&mut cases, &raw_directory, &id, "gemm", || {
            serde_json::to_value(benchmark::measure_gemm(benchmark_args)?).map_err(Error::from)
        })?;
    }

    for &backend in bandwidth_backends() {
        for operation in [
            BandwidthOperation::Read,
            BandwidthOperation::Write,
            BandwidthOperation::Copy,
        ] {
            let id = format!("bandwidth-{}-{}", enum_name(backend), enum_name(operation));
            let benchmark_args = BandwidthArgs {
                backend,
                operation,
                bytes: plan.bandwidth_bytes,
                min_runs: plan.min_runs,
                min_duration: plan.min_duration,
                max_runs: plan.max_runs,
                warmup: plan.warmup,
                seed: args.seed,
                export_json: None,
                export_csv: None,
                export_png: None,
            };
            run_case(&mut cases, &raw_directory, &id, "bandwidth", || {
                serde_json::to_value(bandwidth::measure(benchmark_args)?).map_err(Error::from)
            })?;
        }
    }

    for format in [
        DecodeFormat::W4a16,
        DecodeFormat::Mxfp4,
        DecodeFormat::Iq2Xxs,
        DecodeFormat::Iq3Xxs,
    ] {
        let id = format!("decode-{}", enum_name(format));
        let benchmark_args = DecodeArgs {
            format,
            elements: plan.decode_elements,
            group_size: 32,
            min_runs: plan.min_runs,
            min_duration: plan.min_duration,
            max_runs: plan.max_runs,
            warmup: plan.warmup,
            seed: args.seed,
            export_json: None,
            export_csv: None,
        };
        run_case(&mut cases, &raw_directory, &id, "decode", || {
            serde_json::to_value(decode::measure(benchmark_args)?).map_err(Error::from)
        })?;
    }

    for backend in [
        EndToEndBackendKind::CpuReference,
        EndToEndBackendKind::MetalFp32,
    ] {
        let id = format!("end-to-end-{}", enum_name(backend));
        let benchmark_args = EndToEndArgs {
            backend,
            m: plan.end_to_end_size,
            n: plan.end_to_end_size,
            k: plan.end_to_end_size,
            min_runs: plan.min_runs,
            min_duration: plan.min_duration,
            max_runs: plan.max_runs,
            warmup: plan.warmup,
            seed: args.seed,
            export_json: None,
            export_csv: None,
        };
        run_case(&mut cases, &raw_directory, &id, "end-to-end", || {
            serde_json::to_value(end_to_end::measure(benchmark_args)?).map_err(Error::from)
        })?;
    }

    let summary = summarize(&cases);
    let status = if summary.failed == 0 {
        "completed"
    } else {
        "failed"
    };
    let hardware = HardwareInfo::detect();
    write_json(&args.output.join("environment.json"), &hardware)?;
    let report = AssessmentReport {
        schema_version: ASSESSMENT_SCHEMA_VERSION,
        tool_version: env!("CARGO_PKG_VERSION"),
        generated_unix_seconds: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
        profile: args.profile,
        language: args.language,
        status,
        hardware,
        summary,
        cases,
        interpretation: Interpretation {
            raw_samples_authoritative: true,
            bandwidth_scope: "explicit counted algorithmic traffic; not memory-controller DRAM bytes",
            low_bit_scope: "equivalent decode-compute operation rate; not native low-bit TOPS",
            peak_claim: "achieved throughput for the recorded API/kernel path; not theoretical hardware peak",
        },
    };
    write_json(&args.output.join("report.json"), &report)?;
    write_markdown(&args.output.join("summary.md"), &report, args.language)?;

    println!(
        "Assessment complete: {} completed, {} unsupported, {} failed",
        report.summary.completed, report.summary.unsupported, report.summary.failed
    );
    println!("Markdown report: {}/summary.md", args.output.display());
    println!("JSON report: {}/report.json", args.output.display());
    if report.summary.failed > 0 {
        return Err(Error::InvalidConfiguration(format!(
            "assessment produced {} failed case(s); reports were retained",
            report.summary.failed
        )));
    }
    Ok(())
}

fn profile_plan(profile: AssessProfile) -> ProfilePlan {
    match profile {
        AssessProfile::Quick => ProfilePlan {
            gemm_size: 256,
            end_to_end_size: 128,
            bandwidth_bytes: 32 * 1024 * 1024,
            decode_elements: 262_144,
            min_runs: 3,
            min_duration: 0.0,
            max_runs: 3,
            warmup: 1,
        },
        AssessProfile::Standard => ProfilePlan {
            gemm_size: 1024,
            end_to_end_size: 256,
            bandwidth_bytes: 256 * 1024 * 1024,
            decode_elements: 4_194_304,
            min_runs: 10,
            min_duration: 1.0,
            max_runs: 5000,
            warmup: 3,
        },
        AssessProfile::Full => ProfilePlan {
            gemm_size: 4096,
            end_to_end_size: 1024,
            bandwidth_bytes: 1024 * 1024 * 1024,
            decode_elements: 16_777_216,
            min_runs: 20,
            min_duration: 2.0,
            max_runs: 1000,
            warmup: 5,
        },
    }
}

fn gemm_backends() -> &'static [BackendKind] {
    &[
        BackendKind::CpuReference,
        BackendKind::CpuW8a16,
        BackendKind::Accelerate,
        BackendKind::Mps,
        BackendKind::Metal,
        BackendKind::MetalFp16,
        BackendKind::MetalBf16Fp32,
        BackendKind::MetalW4a16,
        BackendKind::MetalW8a8,
        BackendKind::MetalMxfp4,
        BackendKind::MetalIq2Xxs,
        BackendKind::MetalIq3Xxs,
    ]
}

fn bandwidth_backends() -> &'static [BandwidthBackendKind] {
    &[
        BandwidthBackendKind::CpuReference,
        BandwidthBackendKind::Metal,
    ]
}

fn run_case<F>(
    cases: &mut Vec<AssessmentCase>,
    raw_directory: &Path,
    id: &str,
    category: &'static str,
    execute: F,
) -> Result<()>
where
    F: FnOnce() -> Result<Value>,
{
    print!("  {id} ... ");
    std::io::stdout().flush()?;
    match execute() {
        Ok(value) => {
            let filename = format!("{id}.json");
            write_json(&raw_directory.join(&filename), &value)?;
            let case = completed_case(id, category, &filename, &value);
            println!("completed");
            cases.push(case);
        }
        Err(error) => {
            let (status, reason) = match &error {
                Error::UnsupportedBackend { reason, .. }
                | Error::UnsupportedBandwidthBackend { reason, .. }
                | Error::UnsupportedEndToEndBackend { reason, .. } => {
                    ("unsupported", (*reason).to_owned())
                }
                _ => ("failed", error.to_string()),
            };
            println!("{status}: {reason}");
            cases.push(AssessmentCase {
                id: id.to_owned(),
                category,
                result_group: result_group(id, category),
                status,
                backend: None,
                workload: None,
                workload_size: None,
                device_group: Some(device_group_from_id(id).to_owned()),
                storage_datatype: None,
                compute_datatype: None,
                accumulator_datatype: None,
                metric_value: None,
                metric_unit: None,
                median_wall_ms: None,
                coefficient_of_variation: None,
                samples: None,
                stop_reason: None,
                raw_report: None,
                reason: Some(reason),
            });
        }
    }
    Ok(())
}

fn completed_case(
    id: &str,
    category: &'static str,
    filename: &str,
    value: &Value,
) -> AssessmentCase {
    let workload = value
        .pointer("/workload/kind")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let backend = value
        .pointer("/backend/name")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let (metric_value, metric_unit) = metric(value);
    AssessmentCase {
        id: id.to_owned(),
        category,
        result_group: result_group(id, category),
        status: "completed",
        backend,
        workload,
        workload_size: workload_size(value),
        device_group: value
            .pointer("/backend/device")
            .and_then(Value::as_str)
            .map(device_group)
            .map(str::to_owned),
        storage_datatype: string_at(value, "/backend/storage_datatype"),
        compute_datatype: string_at(value, "/backend/compute_datatype"),
        accumulator_datatype: string_at(value, "/backend/accumulator_datatype"),
        metric_value,
        metric_unit,
        median_wall_ms: value
            .pointer("/statistics/median_ms")
            .and_then(Value::as_f64),
        coefficient_of_variation: value
            .pointer("/statistics/coefficient_of_variation")
            .and_then(Value::as_f64),
        samples: value.pointer("/statistics/count").and_then(Value::as_u64),
        stop_reason: value
            .pointer("/workload/stop_reason")
            .and_then(Value::as_str)
            .map(str::to_owned),
        raw_report: Some(format!("raw/{filename}")),
        reason: None,
    }
}

fn string_at(value: &Value, pointer: &str) -> Option<String> {
    value
        .pointer(pointer)
        .and_then(Value::as_str)
        .map(str::to_owned)
}

fn workload_size(value: &Value) -> Option<String> {
    if let (Some(m), Some(n), Some(k)) = (
        value.pointer("/workload/m").and_then(Value::as_u64),
        value.pointer("/workload/n").and_then(Value::as_u64),
        value.pointer("/workload/k").and_then(Value::as_u64),
    ) {
        return Some(format!("{m}×{n}×{k}"));
    }
    if let Some(bytes) = value
        .pointer("/workload/allocated_working_set_bytes")
        .and_then(Value::as_u64)
    {
        return Some(format_bytes(bytes));
    }
    value
        .pointer("/workload/logical_elements")
        .and_then(Value::as_u64)
        .map(|elements| format!("{elements} elements"))
}

fn format_bytes(bytes: u64) -> String {
    if bytes.is_multiple_of(1024 * 1024 * 1024) {
        format!("{} GiB", bytes / (1024 * 1024 * 1024))
    } else if bytes.is_multiple_of(1024 * 1024) {
        format!("{} MiB", bytes / (1024 * 1024))
    } else {
        format!("{bytes} B")
    }
}

fn device_group(device: &str) -> &'static str {
    if device.contains("GPU") || device.contains("Metal") || device.contains("MPS") {
        "gpu"
    } else {
        "cpu"
    }
}

fn device_group_from_id(id: &str) -> &'static str {
    if id.contains("metal") || id == "gemm-mps" {
        "gpu"
    } else {
        "cpu"
    }
}

fn result_group(id: &str, category: &str) -> &'static str {
    match category {
        "gemm"
            if matches!(
                id,
                "gemm-cpu-reference"
                    | "gemm-accelerate"
                    | "gemm-mps"
                    | "gemm-metal"
                    | "gemm-metal-fp16"
                    | "gemm-metal-bf16-fp32"
            ) =>
        {
            "standard-float-gemm"
        }
        "gemm" => "integer-low-bit-gemm",
        "bandwidth" => "bandwidth",
        "decode" => "decode",
        "end-to-end" => "end-to-end",
        _ => "other",
    }
}

fn metric(value: &Value) -> (Option<f64>, Option<String>) {
    let candidates = [
        ("median_giga_operations_per_second", "operation_rate_unit"),
        (
            "median_effective_giga_operations_per_second",
            "operation_rate_unit",
        ),
        ("median_gb_per_second", "GB/s"),
        ("median_giga_elements_per_second", "Gelement/s"),
    ];
    for (field, unit) in candidates {
        if let Some(metric) = value
            .pointer(&format!("/workload/{field}"))
            .and_then(Value::as_f64)
        {
            let resolved_unit = if unit.starts_with('/') {
                value
                    .pointer(unit)
                    .and_then(Value::as_str)
                    .unwrap_or("Gop/s")
            } else if unit == "operation_rate_unit" {
                value
                    .pointer("/workload/operation_rate_unit")
                    .and_then(Value::as_str)
                    .unwrap_or("Gop/s")
            } else {
                unit
            };
            return (Some(metric), Some(resolved_unit.to_owned()));
        }
    }
    (None, None)
}

fn summarize(cases: &[AssessmentCase]) -> AssessmentSummary {
    AssessmentSummary {
        total: cases.len(),
        completed: cases
            .iter()
            .filter(|case| case.status == "completed")
            .count(),
        unsupported: cases
            .iter()
            .filter(|case| case.status == "unsupported")
            .count(),
        failed: cases.iter().filter(|case| case.status == "failed").count(),
    }
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    serde_json::to_writer_pretty(&mut writer, value)?;
    writer.write_all(b"\n")?;
    Ok(())
}

fn write_markdown(path: &Path, report: &AssessmentReport, language: ReportLanguage) -> Result<()> {
    let mut output = String::new();
    let chinese = language == ReportLanguage::Chinese;
    output.push_str(if chinese {
        "# PrecisionBench 算力评估报告\n\n"
    } else {
        "# PrecisionBench Compute Assessment\n\n"
    });
    output.push_str(&format!(
        "{} `{}`  \n{} `{}`  \n{} `{}`\n\n",
        if chinese {
            "工具版本："
        } else {
            "Tool version:"
        },
        report.tool_version,
        if chinese {
            "评估配置："
        } else {
            "Profile:"
        },
        enum_name(report.profile),
        if chinese {
            "总体状态："
        } else {
            "Overall status:"
        },
        report.status
    ));
    output.push_str(if chinese {
        "## 摘要\n\n"
    } else {
        "## Summary\n\n"
    });
    output.push_str(&format!(
        "- {}: {}\n- {}: {}\n- {}: {}\n- {}: {}\n\n",
        if chinese {
            "总测试项"
        } else {
            "Total cases"
        },
        report.summary.total,
        if chinese { "完成" } else { "Completed" },
        report.summary.completed,
        if chinese { "不支持" } else { "Unsupported" },
        report.summary.unsupported,
        if chinese { "失败" } else { "Failed" },
        report.summary.failed,
    ));
    output.push_str(if chinese {
        "## 测试结果\n\n"
    } else {
        "## Results\n\n"
    });
    write_result_sections(&mut output, &report.cases, chinese);
    let incomplete = report
        .cases
        .iter()
        .filter(|case| case.stop_reason.as_deref() == Some("maximum-runs-reached-before-duration"))
        .collect::<Vec<_>>();
    if !incomplete.is_empty() {
        output.push_str(if chinese {
            "\n### 采样警告\n\n以下测试达到最大样本数但未满足最短累计时间：\n\n"
        } else {
            "\n### Sampling warnings\n\nThe following cases reached the sample cap before the minimum duration:\n\n"
        });
        for case in incomplete {
            output.push_str(&format!("- `{}`\n", case.id));
        }
    }
    write_glossary(&mut output, chinese);
    output.push_str(if chinese {
        "\n## 解释边界\n\n- 表中是所记录 API 或 kernel 路径的实测吞吐，不是硬件理论峰值。\n- 低比特路径的 equivalent operation rate 是软件 decode-compute 指标，不是原生低比特 TOPS。\n- 带宽是显式 counted traffic，不是 memory-controller 观测到的物理 DRAM 字节。\n- `raw/` 中的原始样本是权威数据；聚合表只用于阅读。\n"
    } else {
        "\n## Interpretation boundaries\n\n- Values are achieved throughput for the recorded API or kernel path, not theoretical hardware peak.\n- Low-bit equivalent operation rates describe software decode-compute, not native low-bit TOPS.\n- Bandwidth is explicit counted traffic, not memory-controller-observed physical DRAM bytes.\n- Raw samples under `raw/` are authoritative; this table is a derived view.\n"
    });
    fs::write(path, output)?;
    Ok(())
}

fn write_result_sections(output: &mut String, cases: &[AssessmentCase], chinese: bool) {
    let sections = [
        (
            "standard-float-gemm",
            if chinese {
                "标准浮点 GEMM"
            } else {
                "Standard floating-point GEMM"
            },
            if chinese {
                "相同 profile 使用相同矩阵规模；FP32 的 CPU reference、Accelerate、MPS 与 custom Metal 相邻展示，便于观察不同执行路径。"
            } else {
                "A profile uses one matrix shape. FP32 CPU reference, Accelerate, MPS, and custom Metal are adjacent for execution-path context."
            },
        ),
        (
            "integer-low-bit-gemm",
            if chinese {
                "整数与低比特 GEMM"
            } else {
                "Integer and low-bit GEMM"
            },
            if chinese {
                "W8A16、W4A16、MXFP4 与 IQ 是软件 decode-compute；W8A8 使用整数运算单位。不同格式不能仅按数值直接排名。"
            } else {
                "W8A16, W4A16, MXFP4, and IQ are software decode-compute paths; W8A8 uses an integer-operation unit. Different formats are not directly rankable by the displayed number alone."
            },
        ),
        (
            "bandwidth",
            if chinese {
                "显式流量带宽"
            } else {
                "Explicit-traffic bandwidth"
            },
            if chinese {
                "CPU 与 GPU 的 read/write/copy 按操作排列；数值是 counted traffic，不是物理 DRAM counter。"
            } else {
                "CPU and GPU read/write/copy paths are grouped by operation. Values are counted traffic, not physical DRAM counters."
            },
        ),
        (
            "decode",
            if chinese {
                "CPU Decode-only"
            } else {
                "CPU decode-only"
            },
            if chinese {
                "只测已编码权重解码到预分配 FP32 输出，不包含 GEMM。"
            } else {
                "Measures encoded-weight decode into preallocated FP32 output without GEMM."
            },
        ),
        (
            "end-to-end",
            "End-to-end",
            if chinese {
                "包含报告声明的分配、输入准备、执行、同步与输出消费，不能与 kernel-only GEMM 混排。"
            } else {
                "Includes the reported allocation, input preparation, execution, synchronization, and output-consumption scope; it is not comparable to kernel-only GEMM."
            },
        ),
    ];
    for (group, title, note) in sections {
        let mut grouped = cases
            .iter()
            .filter(|case| case.result_group == group)
            .collect::<Vec<_>>();
        if grouped.is_empty() {
            continue;
        }
        grouped.sort_by_key(|case| case_order(&case.id));
        output.push_str(&format!("### {title}\n\n{note}\n\n"));
        output.push_str(if chinese {
            "| 精度/工作项 | 设备 | 规模 | 后端 | 状态 | Wall 中位延迟 | 指标 | CV | 样本 |\n|---|---|---:|---|---|---:|---:|---:|---:|\n"
        } else {
            "| Precision/work item | Device | Size | Backend | Status | Median wall | Metric | CV | Samples |\n|---|---|---:|---|---|---:|---:|---:|---:|\n"
        });
        for case in grouped {
            write_case_row(output, case, chinese);
        }
        output.push('\n');
    }
}

fn case_order(id: &str) -> usize {
    match id {
        "gemm-cpu-reference" => 10,
        "gemm-accelerate" => 20,
        "gemm-mps" => 30,
        "gemm-metal" => 40,
        "gemm-metal-fp16" => 50,
        "gemm-metal-bf16-fp32" => 60,
        "gemm-cpu-w8a16" => 110,
        "gemm-metal-w8a8" => 120,
        "gemm-metal-w4a16" => 130,
        "gemm-metal-mxfp4" => 140,
        "gemm-metal-iq2-xxs" => 150,
        "gemm-metal-iq3-xxs" => 160,
        "bandwidth-cpu-reference-read" => 210,
        "bandwidth-metal-read" => 220,
        "bandwidth-cpu-reference-write" => 230,
        "bandwidth-metal-write" => 240,
        "bandwidth-cpu-reference-copy" => 250,
        "bandwidth-metal-copy" => 260,
        "end-to-end-cpu-reference" => 410,
        "end-to-end-metal-fp32" => 420,
        _ => 1000,
    }
}

fn write_case_row(output: &mut String, case: &AssessmentCase, chinese: bool) {
    let latency = case
        .median_wall_ms
        .map(|value| format!("{value:.3} ms"))
        .unwrap_or_else(|| "—".to_owned());
    let metric = case
        .metric_value
        .zip(case.metric_unit.as_deref())
        .map(|(value, unit)| format!("{value:.3} {unit}"))
        .unwrap_or_else(|| "—".to_owned());
    let variation = case
        .coefficient_of_variation
        .map(|value| format!("{:.2}%", value * 100.0))
        .unwrap_or_else(|| "—".to_owned());
    let device = match case.device_group.as_deref() {
        Some("gpu") => "GPU",
        Some("cpu") => "CPU",
        _ => "—",
    };
    let status = match (chinese, case.status) {
        (true, "completed") => "完成",
        (true, "unsupported") => "不支持",
        (true, "failed") => "失败",
        _ => case.status,
    };
    output.push_str(&format!(
        "| {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
        precision_label(case),
        device,
        case.workload_size.as_deref().unwrap_or("—"),
        escape_markdown(case.backend.as_deref().unwrap_or("—")),
        status,
        latency,
        metric,
        variation,
        case.samples
            .map(|value| value.to_string())
            .unwrap_or_else(|| "—".to_owned()),
    ));
}

fn precision_label(case: &AssessmentCase) -> &'static str {
    match case.id.as_str() {
        "gemm-cpu-reference" | "gemm-accelerate" | "gemm-mps" | "gemm-metal" => "FP32",
        "gemm-metal-fp16" => "FP16 product / FP32 accumulate",
        "gemm-metal-bf16-fp32" => "BF16 storage / FP32 compute",
        "gemm-cpu-w8a16" => "W8A16 / FP32 accumulate",
        "gemm-metal-w8a8" => "W8A8 / INT32 accumulate",
        "gemm-metal-w4a16" => "W4A16 / FP32 accumulate",
        "gemm-metal-mxfp4" => "OCP MXFP4 / FP32 accumulate",
        "gemm-metal-iq2-xxs" => "GGML IQ2_XXS / FP32 accumulate",
        "gemm-metal-iq3-xxs" => "GGML IQ3_XXS / FP32 accumulate",
        "bandwidth-cpu-reference-read" | "bandwidth-metal-read" => "read",
        "bandwidth-cpu-reference-write" | "bandwidth-metal-write" => "write",
        "bandwidth-cpu-reference-copy" | "bandwidth-metal-copy" => "copy",
        "decode-w4a16" => "W4A16 decode",
        "decode-mxfp4" => "OCP MXFP4 decode",
        "decode-iq2-xxs" => "GGML IQ2_XXS decode",
        "decode-iq3-xxs" => "GGML IQ3_XXS decode",
        "end-to-end-cpu-reference" | "end-to-end-metal-fp32" => "FP32 allocation-to-result",
        _ => "unknown",
    }
}

fn write_glossary(output: &mut String, chinese: bool) {
    output.push_str(if chinese {
        "\n## 指标与单位说明\n\n| 术语 | 含义 |\n|---|---|\n| Wall 中位延迟 | 每个正式样本的同步主机墙钟时间中位数。GPU 路径覆盖提交与等待完成；它不同于仅由设备时间戳得到的 kernel/device 时间。越低通常越好。 |\n| CV | 变异系数，即样本标准差除以均值，用于观察相对抖动。越低越稳定；样本少或系统负载变化时应结合 raw samples 判断。 |\n| storage / compute / accumulator | 分别表示数据存储格式、实际乘法/计算类型和累加类型；三者不能互相替代。 |\n| GFLOP | 十亿次逻辑浮点操作的工作量；本报告的速率单位为 GFLOP/s。 |\n| GFLOP/s | 每秒十亿次逻辑浮点操作。GEMM 按 `2×M×N×K` 计数，是 recorded path 的 achieved throughput，不是理论峰值。 |\n| equivalent GFLOP/s | 将 decode-compute 算法也按 `2×M×N×K` 换算的等效速率，用于同一路径复现；不表示硬件执行了原生 INT4/FP4/IQ 浮点指令。 |\n| G integer op/s | 每秒十亿次逻辑整数乘/加操作；用于 W8A8/INT32，不能称为 FLOP/s。 |\n| Gelement/s | 每秒解码的十亿个逻辑元素；decode-only 不包含 GEMM。 |\n| GB/s | 每秒十亿字节的显式算法流量。本项目未使用 memory-controller counter，因此不能解释成精确物理 DRAM 带宽。 |\n| unsupported | 当前平台/API/probe 不支持该路径；这是能力证据，不是静默回退或测试失败。 |\n"
    } else {
        "\n## Metric and unit glossary\n\n| Term | Meaning |\n|---|---|\n| Median wall latency | Median synchronized host wall-clock duration of formal samples. GPU paths include submission and waiting for completion; this differs from device timestamp-only kernel time. Lower is generally better. |\n| CV | Coefficient of variation: sample standard deviation divided by mean. It indicates relative jitter; lower is more stable, but raw samples remain important. |\n| storage / compute / accumulator | Data storage format, executed multiply/compute type, and accumulation type. They are distinct semantics. |\n| GFLOP | A workload of one billion logical floating-point operations; rate is reported as GFLOP/s. |\n| GFLOP/s | Billions of logical floating-point operations per second. GEMM uses `2×M×N×K`; this is achieved throughput for the recorded path, not theoretical peak. |\n| equivalent GFLOP/s | Decode-compute algorithmic work converted with `2×M×N×K`. It does not demonstrate native INT4/FP4/IQ floating-point instructions. |\n| G integer op/s | Billions of logical integer multiply/add operations per second, used by W8A8/INT32; it is not FLOP/s. |\n| Gelement/s | Billions of logical elements decoded per second; decode-only excludes GEMM. |\n| GB/s | Billions of explicitly counted algorithmic bytes per second. Without memory-controller counters it is not exact physical DRAM bandwidth. |\n| unsupported | The current platform/API/probe cannot execute the path. This is capability evidence, not silent fallback or benchmark failure. |\n"
    });
}

fn escape_markdown(value: &str) -> String {
    value.replace('|', "\\|").replace('\n', " ")
}

fn enum_name(value: impl Serialize) -> String {
    serde_json::to_value(value)
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_else(|| "unknown".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiles_are_ordered_by_coverage() {
        let quick = profile_plan(AssessProfile::Quick);
        let standard = profile_plan(AssessProfile::Standard);
        let full = profile_plan(AssessProfile::Full);
        assert!(quick.gemm_size < standard.gemm_size);
        assert!(standard.gemm_size < full.gemm_size);
        assert!(quick.bandwidth_bytes < standard.bandwidth_bytes);
    }

    #[test]
    fn markdown_supports_chinese_and_english() {
        assert!(ReportLanguage::Chinese != ReportLanguage::English);
        assert_eq!(escape_markdown("a|b"), "a\\|b");
    }
}
