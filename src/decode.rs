use std::{hint::black_box, path::Path, time::Instant};

use serde::Serialize;

use crate::{
    benchmark::statistics::Statistics,
    cli::{DecodeArgs, DecodeFormat},
    error::{Error, Result},
    format::{
        ErrorMetrics, IQ2_XXS_BLOCK_BYTES, IQ2_XXS_QK, IQ3_XXS_BLOCK_BYTES, IQ3_XXS_QK,
        Iq2XxsTensor, Iq3XxsTensor, MxFp4Tensor, W4A16Weights,
    },
    hardware::HardwareInfo,
    report::ReportMetadata,
};

trait Decoder {
    fn decode(
        &self,
        output: &mut [f32],
    ) -> std::result::Result<(), crate::format::QuantizationError>;
    fn storage_bytes(&self) -> usize;
    fn metadata_bytes(&self) -> usize;
    fn descriptor(&self) -> DecodeBackend;
}

struct W4Decoder(W4A16Weights);

impl Decoder for W4Decoder {
    fn decode(
        &self,
        output: &mut [f32],
    ) -> std::result::Result<(), crate::format::QuantizationError> {
        self.0.decode_into(output)
    }
    fn storage_bytes(&self) -> usize {
        self.0.packed().len()
    }
    fn metadata_bytes(&self) -> usize {
        size_of_val(self.0.scales())
    }
    fn descriptor(&self) -> DecodeBackend {
        DecodeBackend {
            name: "cpu-w4a16-decode-reference",
            device: "CPU",
            storage_datatype: "packed signed INT4, low nibble first",
            output_datatype: "FP32",
            execution_mode: "software-unpack-dequantize",
            timing_scope: "synchronized-wall; decode into preallocated output",
            scale_layout: "per-column K-group FP32; decode benchmark uses N=1",
            zero_point: 0,
        }
    }
}

struct MxDecoder(MxFp4Tensor);

impl Decoder for MxDecoder {
    fn decode(
        &self,
        output: &mut [f32],
    ) -> std::result::Result<(), crate::format::QuantizationError> {
        self.0.decode_into(output)
    }
    fn storage_bytes(&self) -> usize {
        self.0.packed_elements().len()
    }
    fn metadata_bytes(&self) -> usize {
        self.0.e8m0_scales().len()
    }
    fn descriptor(&self) -> DecodeBackend {
        DecodeBackend {
            name: "cpu-ocp-mxfp4-decode-reference",
            device: "CPU",
            storage_datatype: "OCP MXFP4 v1.0 E2M1, low nibble first",
            output_datatype: "FP32",
            execution_mode: "software-unpack-dequantize",
            timing_scope: "synchronized-wall; decode into preallocated output",
            scale_layout: "one E8M0 scale per consecutive block32",
            zero_point: 0,
        }
    }
}

struct Iq2XxsDecoder(Iq2XxsTensor);

impl Decoder for Iq2XxsDecoder {
    fn decode(
        &self,
        output: &mut [f32],
    ) -> std::result::Result<(), crate::format::QuantizationError> {
        self.0
            .decode_into(output)
            .map_err(|_| crate::format::QuantizationError::Length {
                name: "IQ2_XXS decode output",
                actual: output.len(),
                expected: self.0.logical_elements(),
            })
    }
    fn storage_bytes(&self) -> usize {
        self.0.encoded().len()
    }
    fn metadata_bytes(&self) -> usize {
        0
    }
    fn descriptor(&self) -> DecodeBackend {
        DecodeBackend {
            name: "cpu-ggml-iq2-xxs-decode-reference",
            device: "CPU",
            storage_datatype: "GGML IQ2_XXS at llama.cpp c8e03ce8122b7af76f836d53efde6df1ce5ec437",
            output_datatype: "FP32",
            execution_mode: "software-codebook-sign-scale-decode",
            timing_scope: "synchronized-wall; decode complete 66-byte blocks into preallocated FP32 output",
            scale_layout: "FP16 d and sign/group-scale metadata embedded in each 66-byte block",
            zero_point: 0,
        }
    }
}

struct Iq3XxsDecoder(Iq3XxsTensor);

impl Decoder for Iq3XxsDecoder {
    fn decode(
        &self,
        output: &mut [f32],
    ) -> std::result::Result<(), crate::format::QuantizationError> {
        self.0
            .decode_into(output)
            .map_err(|_| crate::format::QuantizationError::Length {
                name: "IQ3_XXS decode output",
                actual: output.len(),
                expected: self.0.logical_elements(),
            })
    }
    fn storage_bytes(&self) -> usize {
        self.0.encoded().len()
    }
    fn metadata_bytes(&self) -> usize {
        0
    }
    fn descriptor(&self) -> DecodeBackend {
        DecodeBackend {
            name: "cpu-ggml-iq3-xxs-decode-reference",
            device: "CPU",
            storage_datatype: "GGML IQ3_XXS at llama.cpp c8e03ce8122b7af76f836d53efde6df1ce5ec437",
            output_datatype: "FP32",
            execution_mode: "software-codebook-sign-scale-decode",
            timing_scope: "synchronized-wall; decode complete 98-byte blocks into preallocated FP32 output",
            scale_layout: "FP16 d and sign/group-scale metadata embedded in each 98-byte block",
            zero_point: 0,
        }
    }
}

#[derive(Debug, Serialize)]
pub(crate) struct DecodeReport {
    metadata: ReportMetadata,
    hardware: HardwareInfo,
    workload: DecodeWorkload,
    backend: DecodeBackend,
    statistics: Statistics,
    validation: ErrorMetrics,
    samples_ms: Vec<f64>,
    sample_giga_elements_per_second: Vec<f64>,
}

#[derive(Debug, Serialize)]
struct DecodeWorkload {
    kind: &'static str,
    format: DecodeFormat,
    logical_elements: usize,
    packed_element_bytes: usize,
    scale_metadata_bytes: usize,
    total_encoded_bytes: usize,
    decoded_output_bytes_per_run: usize,
    byte_semantics: &'static str,
    warmup_runs: usize,
    requested_min_runs: usize,
    requested_min_duration_seconds: f64,
    requested_max_runs: usize,
    measured_runs: usize,
    measured_duration_seconds: f64,
    stop_reason: &'static str,
    seed: u64,
    median_giga_elements_per_second: f64,
}

#[derive(Debug, Serialize)]
struct DecodeBackend {
    name: &'static str,
    device: &'static str,
    storage_datatype: &'static str,
    output_datatype: &'static str,
    execution_mode: &'static str,
    timing_scope: &'static str,
    scale_layout: &'static str,
    zero_point: i32,
}

pub fn run(args: DecodeArgs) -> Result<()> {
    let json = args.export_json.clone();
    let csv = args.export_csv.clone();
    let report = measure(args)?;
    report.print_terminal();
    if let Some(path) = json {
        report.write_json(&path)?;
    }
    if let Some(path) = csv {
        report.write_csv(&path)?;
    }
    Ok(())
}

pub(crate) fn measure(args: DecodeArgs) -> Result<DecodeReport> {
    if args.max_runs < args.min_runs {
        return Err(Error::InvalidConfiguration(format!(
            "max-runs ({}) must be at least min-runs ({})",
            args.max_runs, args.min_runs
        )));
    }
    if matches!(args.format, DecodeFormat::Iq2Xxs | DecodeFormat::Iq3Xxs)
        && !args.elements.is_multiple_of(IQ2_XXS_QK)
    {
        return Err(Error::InvalidConfiguration(format!(
            "IQ block elements ({}) must be a multiple of its {IQ2_XXS_QK}-element block",
            args.elements
        )));
    }
    let input = deterministic_input(args.elements, args.seed);
    let decoder: Box<dyn Decoder> = match args.format {
        DecodeFormat::W4a16 => Box::new(W4Decoder(
            W4A16Weights::quantize(&input, args.elements, 1, args.group_size)
                .map_err(|error| Error::Validation(error.to_string()))?,
        )),
        DecodeFormat::Mxfp4 => Box::new(MxDecoder(
            MxFp4Tensor::quantize(&input).map_err(|error| Error::Validation(error.to_string()))?,
        )),
        DecodeFormat::Iq2Xxs => Box::new(Iq2XxsDecoder(iq2_xxs_input(
            args.elements / IQ2_XXS_QK,
            args.seed,
        )?)),
        DecodeFormat::Iq3Xxs => Box::new(Iq3XxsDecoder(iq3_xxs_input(
            args.elements / IQ3_XXS_QK,
            args.seed,
        )?)),
    };
    let expected = match args.format {
        DecodeFormat::W4a16 => {
            let w = W4A16Weights::quantize(&input, args.elements, 1, args.group_size)
                .map_err(|error| Error::Validation(error.to_string()))?;
            w.dequantize()
        }
        DecodeFormat::Mxfp4 => MxFp4Tensor::quantize(&input)
            .map_err(|error| Error::Validation(error.to_string()))?
            .decode(),
        DecodeFormat::Iq2Xxs => {
            let tensor = iq2_xxs_input(args.elements / IQ2_XXS_QK, args.seed)?;
            let mut expected = vec![0.0; args.elements];
            tensor
                .decode_into(&mut expected)
                .map_err(|error| Error::Validation(error.to_string()))?;
            expected
        }
        DecodeFormat::Iq3Xxs => {
            let tensor = iq3_xxs_input(args.elements / IQ3_XXS_QK, args.seed)?;
            let mut expected = vec![0.0; args.elements];
            tensor
                .decode_into(&mut expected)
                .map_err(|error| Error::Validation(error.to_string()))?;
            expected
        }
    };
    let mut output = vec![0.0_f32; args.elements];
    for _ in 0..args.warmup {
        decoder
            .decode(&mut output)
            .map_err(|error| Error::Validation(error.to_string()))?;
        black_box(output.last());
    }
    let mut samples_ms = Vec::with_capacity(args.min_runs.min(args.max_runs));
    let mut duration = 0.0;
    while samples_ms.len() < args.min_runs || duration < args.min_duration {
        if samples_ms.len() == args.max_runs {
            break;
        }
        let started = Instant::now();
        decoder
            .decode(&mut output)
            .map_err(|error| Error::Validation(error.to_string()))?;
        black_box(output.last());
        let elapsed = started.elapsed().as_secs_f64();
        duration += elapsed;
        samples_ms.push(elapsed * 1000.0);
    }
    let validation = ErrorMetrics::between(&expected, &output);
    if validation.max_absolute_error != 0.0 {
        return Err(Error::Validation(
            "decode output differs from independent materialized reference".into(),
        ));
    }
    let statistics = Statistics::from_milliseconds(&samples_ms)?;
    let rates = samples_ms
        .iter()
        .map(|ms| args.elements as f64 / (*ms / 1000.0) / 1.0e9)
        .collect();
    let storage = decoder.storage_bytes();
    let metadata = decoder.metadata_bytes();
    Ok(DecodeReport {
        metadata: ReportMetadata::now(),
        hardware: HardwareInfo::detect(),
        workload: DecodeWorkload {
            kind: "decode",
            format: args.format,
            logical_elements: args.elements,
            packed_element_bytes: storage,
            scale_metadata_bytes: metadata,
            total_encoded_bytes: storage
                .checked_add(metadata)
                .ok_or(Error::DimensionOverflow)?,
            decoded_output_bytes_per_run: args
                .elements
                .checked_mul(size_of::<f32>())
                .ok_or(Error::DimensionOverflow)?,
            byte_semantics: "total encoded bytes are decoder-owned encoded storage plus separately allocated scale metadata when present; IQ2_XXS/IQ3_XXS report complete blocks as encoded storage because scale/sign/group metadata are embedded; timed work writes one FP32 value per logical element; no DRAM-bandwidth claim",
            warmup_runs: args.warmup,
            requested_min_runs: args.min_runs,
            requested_min_duration_seconds: args.min_duration,
            requested_max_runs: args.max_runs,
            measured_runs: samples_ms.len(),
            measured_duration_seconds: duration,
            stop_reason: if duration >= args.min_duration {
                "minimum-runs-and-duration-satisfied"
            } else {
                "maximum-runs-reached-before-duration"
            },
            seed: args.seed,
            median_giga_elements_per_second: args.elements as f64
                / (statistics.median_ms / 1000.0)
                / 1.0e9,
        },
        backend: decoder.descriptor(),
        statistics,
        validation,
        samples_ms,
        sample_giga_elements_per_second: rates,
    })
}

fn iq2_xxs_input(blocks: usize, seed: u64) -> Result<Iq2XxsTensor> {
    let capacity = blocks
        .checked_mul(IQ2_XXS_BLOCK_BYTES)
        .ok_or(Error::DimensionOverflow)?;
    let mut encoded = Vec::with_capacity(capacity);
    for block in 0..blocks {
        // Every bit pattern in qs is a valid combination of grid indices, sign
        // indices and group scale. Keep d finite and vary all embedded fields.
        let scale = half::f16::from_f32(0.125 + ((block + 1) % 17) as f32 / 16.0);
        encoded.extend_from_slice(&scale.to_bits().to_le_bytes());
        let mut state = seed ^ (block as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for _ in 0..32 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            encoded.extend_from_slice(&(state as u16).to_le_bytes());
        }
    }
    Iq2XxsTensor::from_bytes(encoded).map_err(|error| Error::Validation(error.to_string()))
}

fn iq3_xxs_input(blocks: usize, seed: u64) -> Result<Iq3XxsTensor> {
    let capacity = blocks
        .checked_mul(IQ3_XXS_BLOCK_BYTES)
        .ok_or(Error::DimensionOverflow)?;
    let mut encoded = Vec::with_capacity(capacity);
    for block in 0..blocks {
        let scale = half::f16::from_f32(0.125 + ((block + 1) % 17) as f32 / 16.0);
        encoded.extend_from_slice(&scale.to_bits().to_le_bytes());
        let mut state = seed ^ (block as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for _ in 0..96 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            encoded.push(state as u8);
        }
    }
    Iq3XxsTensor::from_bytes(encoded).map_err(|error| Error::Validation(error.to_string()))
}

fn deterministic_input(elements: usize, seed: u64) -> Vec<f32> {
    (0..elements)
        .map(|i| {
            let x = seed
                .wrapping_add(i as u64)
                .wrapping_mul(6_364_136_223_846_793_005);
            ((x >> 40) as i32 - (1 << 23)) as f32 / (1 << 21) as f32
        })
        .collect()
}

impl DecodeReport {
    fn print_terminal(&self) {
        println!(
            "PrecisionBench v{} | decode only (never GEMM/TOPS)",
            self.metadata.tool_version
        );
        println!(
            "Format: {:?} | {} logical elements | {} encoded bytes",
            self.workload.format, self.workload.logical_elements, self.workload.total_encoded_bytes
        );
        println!(
            "Median: {:.3} ms | {:.3} Gelement/s",
            self.statistics.median_ms, self.workload.median_giga_elements_per_second
        );
        println!(
            "Validation: exact against format reference ({} elements)",
            self.validation.checked_elements
        );
    }
    fn write_json(&self, path: &Path) -> Result<()> {
        serde_json::to_writer_pretty(std::io::BufWriter::new(std::fs::File::create(path)?), self)?;
        Ok(())
    }
    fn write_csv(&self, path: &Path) -> Result<()> {
        let mut writer = csv::Writer::from_path(path)?;
        writer.write_record([
            "run",
            "latency_ms",
            "giga_elements_per_second",
            "workload",
            "format",
        ])?;
        for (index, (latency, rate)) in self
            .samples_ms
            .iter()
            .zip(&self.sample_giga_elements_per_second)
            .enumerate()
        {
            writer.write_record([
                (index + 1).to_string(),
                format!("{latency:.9}"),
                format!("{rate:.9}"),
                "decode".into(),
                format!("{:?}", self.workload.format).to_lowercase(),
            ])?;
        }
        writer.flush()?;
        Ok(())
    }
}
