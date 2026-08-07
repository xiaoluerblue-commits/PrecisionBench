pub(crate) mod statistics;

use std::time::Instant;

use crate::{
    backend::{GemmShape, create_backend},
    cli::GemmArgs,
    error::{Error, Result},
    hardware::HardwareInfo,
    report::{BenchmarkReport, ReportMetadata},
};
use statistics::Statistics;

pub fn run_gemm(args: GemmArgs) -> Result<()> {
    let export_json = args.export_json.clone();
    let export_csv = args.export_csv.clone();
    let export_png = args.export_png.clone();
    let png_metric = args.png_metric;
    let report = measure_gemm(args)?;
    report.print_terminal();
    if let Some(path) = export_json {
        report.write_json(&path)?;
        println!("JSON report: {}", path.display());
    }
    if let Some(path) = export_csv {
        report.write_csv(&path)?;
        println!("CSV samples: {}", path.display());
    }
    if let Some(path) = export_png {
        report.write_png(&path, png_metric)?;
        println!("PNG chart: {}", path.display());
    }
    Ok(())
}

pub(crate) fn measure_gemm(args: GemmArgs) -> Result<BenchmarkReport> {
    let shape = GemmShape {
        m: args.m,
        n: args.n,
        k: args.k,
    };
    let operations = operation_count(shape)?;
    if args.max_runs < args.min_runs {
        return Err(Error::InvalidConfiguration(format!(
            "max-runs ({}) must be greater than or equal to min-runs ({})",
            args.max_runs, args.min_runs
        )));
    }
    let mut backend = create_backend(args.backend, shape, args.seed, args.group_size)?;

    for _ in 0..args.warmup {
        execute_synchronized(backend.as_mut())?;
    }

    let mut samples_ms = Vec::with_capacity(args.min_runs.min(args.max_runs));
    let mut accumulated_seconds = 0.0;
    let mut device_samples_ms = Vec::new();
    let mut device_timing_complete = true;
    while samples_ms.len() < args.min_runs || accumulated_seconds < args.min_duration {
        if samples_ms.len() == args.max_runs {
            break;
        }
        let started = Instant::now();
        execute_synchronized(backend.as_mut())?;
        let elapsed = started.elapsed().as_secs_f64();
        accumulated_seconds += elapsed;
        samples_ms.push(elapsed * 1_000.0);
        match backend.device_time_ms() {
            Some(device_ms) if device_timing_complete => device_samples_ms.push(device_ms),
            None => {
                device_timing_complete = false;
                device_samples_ms.clear();
            }
            Some(_) => {}
        }
    }

    let stop_reason = if accumulated_seconds >= args.min_duration {
        "minimum-runs-and-duration-satisfied"
    } else {
        "maximum-runs-reached-before-duration"
    };

    let validation = backend.validate()?;
    let statistics = Statistics::from_milliseconds(&samples_ms)?;
    let throughput_gflops = operations as f64 / (statistics.median_ms / 1_000.0) / 1.0e9;
    let descriptor = backend.descriptor();
    let quantization = backend.quantization();
    let report = BenchmarkReport::new(
        ReportMetadata::now(),
        HardwareInfo::detect(),
        shape,
        args.warmup,
        args.min_runs,
        args.min_duration,
        args.max_runs,
        stop_reason,
        args.seed,
        args.backend,
        descriptor,
        quantization,
        operations,
        throughput_gflops,
        samples_ms,
        device_samples_ms,
        statistics,
        validation,
    );

    Ok(report)
}

fn execute_synchronized(backend: &mut dyn crate::backend::GemmBackend) -> Result<()> {
    backend.execute()?;
    backend.synchronize()
}

fn operation_count(shape: GemmShape) -> Result<u128> {
    2_u128
        .checked_mul(shape.m as u128)
        .and_then(|value| value.checked_mul(shape.n as u128))
        .and_then(|value| value.checked_mul(shape.k as u128))
        .ok_or(Error::DimensionOverflow)
}
