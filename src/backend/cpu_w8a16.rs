use half::f16;

use super::{
    BackendDescriptor, GemmBackend, GemmShape, QuantizationDescriptor, SynchronousState,
    Validation, data::SplitMix64,
};
use crate::{
    error::{Error, Result},
    format::W8A16Weights,
};

/// Portable correctness/research path. Quantization and all allocation happen
/// in `new`, outside the benchmark runner's timed region.
#[derive(Debug)]
pub struct CpuW8A16 {
    shape: GemmShape,
    activations: Vec<f16>,
    weights: W8A16Weights,
    output: Vec<f32>,
    state: SynchronousState,
}

impl CpuW8A16 {
    pub fn new(shape: GemmShape, seed: u64, group_size: usize) -> Result<Self> {
        let activation_len = elements(shape.m, shape.k)?;
        let weight_len = elements(shape.k, shape.n)?;
        let output_len = elements(shape.m, shape.n)?;
        let mut generator = SplitMix64(seed);
        let activations = (0..activation_len)
            .map(|_| f16::from_f32(generator.next_f32()))
            .collect::<Vec<_>>();
        let source_weights = (0..weight_len)
            .map(|_| generator.next_f32())
            .collect::<Vec<_>>();
        let weights = W8A16Weights::quantize(&source_weights, shape.k, shape.n, group_size)
            .map_err(format_error)?;
        Ok(Self {
            shape,
            activations,
            weights,
            output: vec![0.0; output_len],
            state: SynchronousState::Ready,
        })
    }
}

impl GemmBackend for CpuW8A16 {
    fn descriptor(&self) -> BackendDescriptor {
        BackendDescriptor {
            workload_kind: super::WorkloadKind::DecodeGemm,
            name: "cpu-reference-w8a16-decode-compute",
            device: "CPU",
            storage_datatype: "signed INT8 weights + per-column K-group FP32 scale",
            activation_datatype: "FP16",
            compute_datatype: "software INT8 decode to FP32; FP16 activation converted to FP32 multiply",
            accumulator_datatype: "FP32",
            execution_mode: "software storage-decode-compute reference (not native INT8)",
            timing_scope: "synchronous wall: allocation-free decode + multiply + accumulation; quantization and allocation excluded",
            algorithmic_operation_semantics: super::DECODE_GEMM_SEMANTICS,
            operation_rate_unit: "equivalent GFLOP/s",
        }
    }

    fn execute(&mut self) -> Result<()> {
        self.state.begin()?;
        self.weights
            .gemm_into(&self.activations, self.shape.m, &mut self.output)
            .map_err(format_error)?;
        std::hint::black_box(&self.output);
        Ok(())
    }

    fn synchronize(&mut self) -> Result<()> {
        self.state.synchronize()
    }

    fn quantization(&self) -> Option<QuantizationDescriptor> {
        let config = self.weights.config();
        Some(QuantizationDescriptor {
            scheme: "W8A16 group-wise signed symmetric storage-decode-compute",
            specification: Some("PrecisionBench signed-symmetric group-wise INT8 reference"),
            element_encoding: Some("signed two's-complement INT8"),
            weight_bits: 8,
            activation_bits: 16,
            group_axis: "K, independently per output column",
            group_size: Some(config.group_size),
            scale_datatype: config.scale_datatype,
            scale_layout: config.scale_layout,
            zero_point: config.zero_point,
            zero_point_policy: "signed-symmetric",
        })
    }

    fn validate(&self) -> Result<Validation> {
        let len = self.output.len();
        if len == 0 {
            return Err(Error::Validation("W8A16 output matrix is empty".into()));
        }
        // Full validation for small matrices; deterministic sampling bounds
        // validation cost for benchmark-scale outputs.
        let count = len.min(4096);
        let stride = len.div_ceil(count);
        let mut checked = 0;
        let mut max_abs = 0.0_f64;
        let mut max_rel = 0.0_f64;
        let mut squared = 0.0_f64;
        let mut violated = false;
        for index in (0..len).step_by(stride).take(count) {
            let row = index / self.shape.n;
            let column = index % self.shape.n;
            let expected = (0..self.shape.k)
                .map(|inner| {
                    self.activations[row * self.shape.k + inner].to_f32() as f64
                        * self.weights.dequantized_at(inner, column) as f64
                })
                .sum::<f64>();
            let actual = self.output[index] as f64;
            let absolute = (actual - expected).abs();
            let relative = absolute / expected.abs().max(1.0e-12);
            max_abs = max_abs.max(absolute);
            max_rel = max_rel.max(relative);
            squared += absolute * absolute;
            violated |= absolute > 1.0e-5 && relative > 2.0e-3;
            checked += 1;
        }
        if violated || !max_abs.is_finite() {
            return Err(Error::Validation(format!(
                "W8A16 decode-compute mismatch: max relative {max_rel:.3e}, max absolute {max_abs:.3e}"
            )));
        }
        Ok(Validation {
            checked_elements: checked,
            max_absolute_error: max_abs,
            max_relative_error: max_rel,
            rmse: (squared / checked as f64).sqrt(),
        })
    }
}

fn elements(rows: usize, columns: usize) -> Result<usize> {
    rows.checked_mul(columns).ok_or(Error::DimensionOverflow)
}

fn format_error(error: impl std::fmt::Display) -> Error {
    Error::InvalidConfiguration(format!("W8A16 format error: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_full_odd_non_group_aligned_matrix() {
        let mut backend = CpuW8A16::new(GemmShape { m: 3, n: 5, k: 7 }, 42, 4).unwrap();
        backend.execute().unwrap();
        backend.synchronize().unwrap();
        let validation = backend.validate().unwrap();
        assert_eq!(validation.checked_elements, 15);
        assert_eq!(backend.weights.scales().len(), 5 * 2);
    }

    #[test]
    fn rejects_zero_group_size_before_sampling() {
        let error = CpuW8A16::new(GemmShape { m: 1, n: 1, k: 1 }, 42, 0).unwrap_err();
        assert!(error.to_string().contains("group size"));
    }
}
