use std::{collections::HashMap, fs::File, io::BufWriter};

use serde::Serialize;

use crate::{
    bandwidth::{self, BandwidthReport},
    benchmark::measure_gemm,
    cli::{
        BackendKind, BandwidthArgs, BandwidthBackendKind, BandwidthOperation, GemmArgs, SuiteArgs,
        SuiteWorkload,
    },
    error::{Error, Result},
    hardware::HardwareInfo,
    report::{BenchmarkReport, ComparisonKey, ReportMetadata},
};

const DRIFT_THRESHOLD: f64 = 0.10;

#[derive(Debug, Serialize)]
struct SuiteReport {
    metadata: ReportMetadata,
    hardware: HardwareInfo,
    protocol: SuiteProtocol,
    thermal_observation: ThermalObservation,
    execution_order: Vec<ExecutionRecord>,
    results: Vec<SuiteResult>,
    trends: Vec<Trend>,
}

#[derive(Debug, Serialize)]
struct SuiteProtocol {
    workload: &'static str,
    ordering: &'static str,
    rounds: usize,
    seed: u64,
    comparison_rule: &'static str,
}

#[derive(Debug, Serialize)]
struct ThermalObservation {
    temperature: &'static str,
    reason: &'static str,
}

#[derive(Debug, Serialize)]
struct ExecutionRecord {
    sequence: usize,
    round: usize,
    backend: SuiteBackend,
    workload: SuiteWorkload,
    status: &'static str,
}

#[derive(Debug, Serialize)]
#[serde(tag = "status", rename_all = "kebab-case")]
enum SuiteResult {
    GemmCompleted {
        sequence: usize,
        round: usize,
        report: Box<BenchmarkReport>,
    },
    BandwidthCompleted {
        sequence: usize,
        round: usize,
        workload: SuiteWorkload,
        report: Box<BandwidthReport>,
    },
    Unsupported {
        sequence: usize,
        round: usize,
        backend: SuiteBackend,
        workload: SuiteWorkload,
        reason: String,
    },
    Failed {
        sequence: usize,
        round: usize,
        backend: SuiteBackend,
        workload: SuiteWorkload,
        reason: String,
    },
}

#[derive(Debug, Serialize)]
struct Trend {
    comparison_key: ComparisonKey,
    samples: usize,
    first_giga_operations_per_second: f64,
    last_giga_operations_per_second: f64,
    operation_rate_unit: String,
    operation_semantics: String,
    relative_change: f64,
    heat_drift_signal: &'static str,
}

pub fn run(args: SuiteArgs) -> Result<()> {
    validate(&args)?;
    let cases = suite_cases(&args.backends, &args.bandwidth_backends, &args.workloads);
    let schedule = rotated_schedule(&cases, args.rounds);
    let mut execution_order = Vec::with_capacity(schedule.len());
    let mut results = Vec::with_capacity(schedule.len());

    for (sequence, (round, case)) in schedule.into_iter().enumerate() {
        let backend = case.backend;
        let workload = case.workload;
        let measured: Result<SuiteResult> = if workload == SuiteWorkload::Gemm {
            let SuiteBackend::Gemm(gemm_backend) = backend else {
                unreachable!("GEMM cases carry a GEMM backend")
            };
            measure_gemm(GemmArgs {
                backend: gemm_backend,
                m: args.m,
                n: args.n,
                k: args.k,
                group_size: args.group_size,
                min_runs: args.min_runs,
                min_duration: args.min_duration,
                max_runs: args.max_runs,
                warmup: args.warmup,
                seed: args.seed,
                export_json: None,
                export_csv: None,
                export_png: None,
                png_metric: crate::cli::GemmPlotMetric::OperationRate,
            })
            .map(|report| SuiteResult::GemmCompleted {
                sequence,
                round,
                report: Box::new(report),
            })
        } else {
            let SuiteBackend::Bandwidth(bandwidth_backend) = backend else {
                unreachable!("bandwidth cases carry a bandwidth backend")
            };
            bandwidth::measure(BandwidthArgs {
                backend: bandwidth_backend,
                operation: bandwidth_operation(workload),
                bytes: args.bandwidth_bytes,
                min_runs: args.min_runs,
                min_duration: args.min_duration,
                max_runs: args.max_runs,
                warmup: args.warmup,
                seed: args.seed,
                export_json: None,
                export_csv: None,
                export_png: None,
            })
            .map(|report| SuiteResult::BandwidthCompleted {
                sequence,
                round,
                workload,
                report: Box::new(report),
            })
        };
        let (status, result) = match measured {
            Ok(result) => ("completed", result),
            Err(Error::UnsupportedBackend { reason, .. }) => (
                "unsupported",
                SuiteResult::Unsupported {
                    sequence,
                    round,
                    backend,
                    workload,
                    reason: reason.to_owned(),
                },
            ),
            Err(error) => (
                "failed",
                SuiteResult::Failed {
                    sequence,
                    round,
                    backend,
                    workload,
                    reason: error.to_string(),
                },
            ),
        };
        println!("suite #{sequence} round {round}: {workload:?}/{backend:?} -> {status}");
        execution_order.push(ExecutionRecord {
            sequence,
            round,
            backend,
            workload,
            status,
        });
        results.push(result);
    }

    let trends = calculate_trends(&results);
    let report = SuiteReport {
        metadata: ReportMetadata::now(),
        hardware: HardwareInfo::detect(),
        protocol: SuiteProtocol {
            workload: "configured case set; see execution_order",
            ordering: "cyclic-rotation",
            rounds: args.rounds,
            seed: args.seed,
            comparison_rule: "rank only passed validation with identical workload/timing/backend/storage/activation/compute/accumulator/operation-semantics/unit/quantization identity",
        },
        thermal_observation: ThermalObservation {
            temperature: "unknown",
            reason: "no stable public cross-platform temperature API; throughput trend is only a drift signal",
        },
        execution_order,
        results,
        trends,
    };
    if let Some(path) = args.export_json {
        serde_json::to_writer_pretty(BufWriter::new(File::create(&path)?), &report)?;
        println!("Suite JSON report: {}", path.display());
    }
    Ok(())
}

fn validate(args: &SuiteArgs) -> Result<()> {
    if args.backends.is_empty() {
        return Err(Error::InvalidConfiguration(
            "suite requires at least one backend".to_owned(),
        ));
    }
    if args.workloads.is_empty() {
        return Err(Error::InvalidConfiguration(
            "suite requires at least one workload".to_owned(),
        ));
    }
    if args.bandwidth_backends.is_empty()
        && args
            .workloads
            .iter()
            .any(|workload| *workload != SuiteWorkload::Gemm)
    {
        return Err(Error::InvalidConfiguration(
            "suite bandwidth workloads require at least one bandwidth backend".to_owned(),
        ));
    }
    if args.backends.contains(&BackendKind::Auto) {
        return Err(Error::InvalidConfiguration(
            "suite forbids auto because resolved implementations differ across hosts".to_owned(),
        ));
    }
    if args.max_runs < args.min_runs {
        return Err(Error::InvalidConfiguration(format!(
            "max-runs ({}) must be greater than or equal to min-runs ({})",
            args.max_runs, args.min_runs
        )));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(tag = "kind", content = "name", rename_all = "kebab-case")]
enum SuiteBackend {
    Gemm(BackendKind),
    Bandwidth(BandwidthBackendKind),
}

#[derive(Clone, Copy)]
struct SuiteCase {
    backend: SuiteBackend,
    workload: SuiteWorkload,
}

fn suite_cases(
    gemm_backends: &[BackendKind],
    bandwidth_backends: &[BandwidthBackendKind],
    workloads: &[SuiteWorkload],
) -> Vec<SuiteCase> {
    workloads
        .iter()
        .flat_map(|workload| {
            if *workload == SuiteWorkload::Gemm {
                gemm_backends
                    .iter()
                    .map(|backend| SuiteCase {
                        backend: SuiteBackend::Gemm(*backend),
                        workload: *workload,
                    })
                    .collect::<Vec<_>>()
            } else {
                bandwidth_backends
                    .iter()
                    .map(|backend| SuiteCase {
                        backend: SuiteBackend::Bandwidth(*backend),
                        workload: *workload,
                    })
                    .collect::<Vec<_>>()
            }
        })
        .collect()
}

fn bandwidth_operation(workload: SuiteWorkload) -> BandwidthOperation {
    match workload {
        SuiteWorkload::BandwidthRead => BandwidthOperation::Read,
        SuiteWorkload::BandwidthWrite => BandwidthOperation::Write,
        SuiteWorkload::BandwidthCopy => BandwidthOperation::Copy,
        SuiteWorkload::Gemm => unreachable!("GEMM is not a bandwidth workload"),
    }
}

fn rotated_schedule(cases: &[SuiteCase], rounds: usize) -> Vec<(usize, SuiteCase)> {
    (0..rounds)
        .flat_map(|round| {
            (0..cases.len()).map(move |position| {
                let index = (position + round) % cases.len();
                (round, cases[index])
            })
        })
        .collect()
}

fn calculate_trends(results: &[SuiteResult]) -> Vec<Trend> {
    let mut grouped: HashMap<ComparisonKey, Vec<f64>> = HashMap::new();
    for result in results {
        if let SuiteResult::GemmCompleted { report, .. } = result {
            grouped
                .entry(report.comparison_key())
                .or_default()
                .push(report.workload.median_giga_operations_per_second);
        }
    }
    grouped
        .into_iter()
        .map(|(comparison_key, values)| {
            // Ranking/trend consumers pass through the same compatibility guard. Grouping by
            // the complete key makes this infallible here, while the API rejects mixed keys.
            comparison_key
                .ensure_compatible(&comparison_key)
                .expect("a comparison key must be compatible with itself");
            let first = values[0];
            let last = values[values.len() - 1];
            let relative_change = if first == 0.0 {
                0.0
            } else {
                (last - first) / first
            };
            Trend {
                operation_rate_unit: comparison_key.operation_rate_unit.clone(),
                operation_semantics: comparison_key.algorithmic_operation_semantics.clone(),
                comparison_key,
                samples: values.len(),
                first_giga_operations_per_second: first,
                last_giga_operations_per_second: last,
                relative_change,
                heat_drift_signal: if values.len() < 2 {
                    "insufficient-samples"
                } else if relative_change <= -DRIFT_THRESHOLD {
                    "possible-degradation"
                } else if relative_change >= DRIFT_THRESHOLD {
                    "possible-warmup-or-frequency-rise"
                } else {
                    "stable-within-threshold"
                },
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotates_first_position_between_rounds() {
        let cases = suite_cases(
            &[BackendKind::CpuReference, BackendKind::Metal],
            &[BandwidthBackendKind::CpuReference],
            &[SuiteWorkload::Gemm],
        );
        let order = rotated_schedule(&cases, 3);
        assert!(matches!(
            order[0].1.backend,
            SuiteBackend::Gemm(BackendKind::CpuReference)
        ));
        assert!(matches!(
            order[1].1.backend,
            SuiteBackend::Gemm(BackendKind::Metal)
        ));
        assert!(matches!(
            order[2].1.backend,
            SuiteBackend::Gemm(BackendKind::Metal)
        ));
        assert!(matches!(
            order[3].1.backend,
            SuiteBackend::Gemm(BackendKind::CpuReference)
        ));
    }

    #[test]
    fn comparison_key_rejects_incompatible_ranking() {
        // The key predicate itself is the safety boundary used by ranking.
        let mut left = ComparisonKey {
            workload: "dense-gemm".into(),
            timing_scope: "wall".into(),
            backend: "a".into(),
            storage_datatype: "FP32".into(),
            activation_datatype: "FP32".into(),
            compute_datatype: "FP32".into(),
            accumulator_datatype: "FP32".into(),
            algorithmic_operation_semantics: crate::backend::FLOAT_GEMM_SEMANTICS.into(),
            operation_rate_unit: "GFLOP/s".into(),
            quantization: None,
        };
        let right = left.clone();
        assert!(left.ensure_compatible(&right).is_ok());
        left.accumulator_datatype = "FP16".into();
        assert!(left.ensure_compatible(&right).is_err());
    }
}
