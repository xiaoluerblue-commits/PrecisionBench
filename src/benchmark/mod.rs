pub(crate) mod statistics;

use std::time::Instant;

use crate::{
    backend::{CpuReference, GemmBackend, GemmShape},
    cli::GemmArgs,
    error::{Error, Result},
    hardware::HardwareInfo,
    report::{BenchmarkReport, ReportMetadata},
};
use statistics::Statistics;

pub fn run_gemm(args: GemmArgs) -> Result<()> {
    let shape = GemmShape {
        m: args.m,
        n: args.n,
        k: args.k,
    };
    let operations = operation_count(shape)?;
    let mut backend = CpuReference::new(shape, args.seed)?;

    for _ in 0..args.warmup {
        std::hint::black_box(backend.run());
    }

    let mut samples_ms = Vec::with_capacity(args.runs);
    for _ in 0..args.runs {
        let started = Instant::now();
        std::hint::black_box(backend.run());
        samples_ms.push(started.elapsed().as_secs_f64() * 1_000.0);
    }

    let validation = backend.validate()?;
    let statistics = Statistics::from_milliseconds(&samples_ms)?;
    let throughput_gflops = operations as f64 / (statistics.median_ms / 1_000.0) / 1.0e9;
    let report = BenchmarkReport::new(
        ReportMetadata::now(),
        HardwareInfo::detect(),
        shape,
        args.warmup,
        args.seed,
        backend.descriptor(),
        operations,
        throughput_gflops,
        samples_ms,
        statistics,
        validation,
    );

    report.print_terminal();
    if let Some(path) = args.export_json {
        report.write_json(&path)?;
        println!("JSON report: {}", path.display());
    }
    if let Some(path) = args.export_csv {
        report.write_csv(&path)?;
        println!("CSV samples: {}", path.display());
    }
    Ok(())
}

fn operation_count(shape: GemmShape) -> Result<u128> {
    2_u128
        .checked_mul(shape.m as u128)
        .and_then(|value| value.checked_mul(shape.n as u128))
        .and_then(|value| value.checked_mul(shape.k as u128))
        .ok_or(Error::DimensionOverflow)
}
