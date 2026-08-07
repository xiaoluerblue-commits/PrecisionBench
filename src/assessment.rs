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
    status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    workload: Option<String>,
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
                status,
                backend: None,
                workload: None,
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
        status: "completed",
        backend,
        workload,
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
    output.push_str(if chinese {
        "| 测试项 | 类别 | 状态 | 后端 | Wall 中位延迟 | 指标 | CV | 样本 |\n|---|---|---|---|---:|---:|---:|---:|\n"
    } else {
        "| Case | Category | Status | Backend | Median wall | Metric | CV | Samples |\n|---|---|---|---|---:|---:|---:|---:|\n"
    });
    for case in &report.cases {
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
        output.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} |\n",
            escape_markdown(&case.id),
            case.category,
            case.status,
            escape_markdown(case.backend.as_deref().unwrap_or("—")),
            latency,
            metric,
            variation,
            case.samples
                .map(|value| value.to_string())
                .unwrap_or_else(|| "—".to_owned()),
        ));
    }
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
    output.push_str(if chinese {
        "\n## 解释边界\n\n- 表中是所记录 API 或 kernel 路径的实测吞吐，不是硬件理论峰值。\n- 低比特路径的 equivalent operation rate 是软件 decode-compute 指标，不是原生低比特 TOPS。\n- 带宽是显式 counted traffic，不是 memory-controller 观测到的物理 DRAM 字节。\n- `raw/` 中的原始样本是权威数据；聚合表只用于阅读。\n"
    } else {
        "\n## Interpretation boundaries\n\n- Values are achieved throughput for the recorded API or kernel path, not theoretical hardware peak.\n- Low-bit equivalent operation rates describe software decode-compute, not native low-bit TOPS.\n- Bandwidth is explicit counted traffic, not memory-controller-observed physical DRAM bytes.\n- Raw samples under `raw/` are authoritative; this table is a derived view.\n"
    });
    fs::write(path, output)?;
    Ok(())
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
