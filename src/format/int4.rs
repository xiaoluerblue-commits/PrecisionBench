use half::f16;
use serde::{Deserialize, Serialize};

use super::{QuantizationError, elements};

const MIN_QUANT: i8 = -7;
const MAX_QUANT: i8 = 7;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ZeroPointPolicy {
    /// Signed symmetric quantization; zero is represented exactly by code 0.
    SymmetricZero,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct W4A16Config {
    /// Number of K-axis weights sharing a scale, independently per output column.
    pub group_size: usize,
    pub zero_point_policy: ZeroPointPolicy,
    pub zero_point: i8,
    pub quant_min: i8,
    pub quant_max: i8,
    pub scale_datatype: &'static str,
    pub activation_datatype: &'static str,
    pub accumulator_datatype: &'static str,
}

impl W4A16Config {
    pub fn symmetric(group_size: usize) -> Result<Self, QuantizationError> {
        if group_size == 0 {
            return Err(QuantizationError::ZeroGroupSize);
        }
        Ok(Self {
            group_size,
            zero_point_policy: ZeroPointPolicy::SymmetricZero,
            zero_point: 0,
            quant_min: MIN_QUANT,
            quant_max: MAX_QUANT,
            scale_datatype: "FP32",
            activation_datatype: "FP16",
            accumulator_datatype: "FP32",
        })
    }
}

/// Packed row-major signed INT4 weights plus per-column, K-axis group scales.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct W4A16Weights {
    k: usize,
    n: usize,
    config: W4A16Config,
    /// Two two's-complement nibbles per byte; the even logical index is low.
    packed: Vec<u8>,
    /// Layout is `[column][ceil(k / group_size)]`.
    scales: Vec<f32>,
}

impl W4A16Weights {
    pub fn quantize(
        weights: &[f32],
        k: usize,
        n: usize,
        group_size: usize,
    ) -> Result<Self, QuantizationError> {
        let expected = elements(k, n)?;
        require_len("weights", weights.len(), expected)?;
        if let Some((index, _)) = weights
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(QuantizationError::NonFiniteInput {
                name: "weights",
                index,
            });
        }
        let config = W4A16Config::symmetric(group_size)?;
        let groups = k.div_ceil(group_size);
        let mut scales = vec![1.0_f32; elements(n, groups)?];
        let mut quantized = vec![0_i8; expected];

        for column in 0..n {
            for group in 0..groups {
                let start = group * group_size;
                let end = (start + group_size).min(k);
                let max_abs = (start..end)
                    .map(|inner| weights[inner * n + column].abs())
                    .fold(0.0_f32, f32::max);
                let scale = if max_abs == 0.0 {
                    1.0
                } else {
                    max_abs / f32::from(MAX_QUANT)
                };
                scales[column * groups + group] = scale;
                for inner in start..end {
                    let value = weights[inner * n + column];
                    quantized[inner * n + column] = (value / scale)
                        .round()
                        .clamp(f32::from(MIN_QUANT), f32::from(MAX_QUANT))
                        as i8;
                }
            }
        }

        Ok(Self {
            k,
            n,
            config,
            packed: pack_signed_nibbles(&quantized),
            scales,
        })
    }

    pub fn config(&self) -> W4A16Config {
        self.config
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.k, self.n)
    }

    pub fn packed(&self) -> &[u8] {
        &self.packed
    }

    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    pub fn unpack(&self) -> Vec<i8> {
        unpack_signed_nibbles(&self.packed, self.k * self.n)
    }

    pub fn dequantize(&self) -> Vec<f32> {
        let mut output = vec![0.0; self.k * self.n];
        self.decode_into(&mut output)
            .expect("allocated exact output");
        output
    }

    /// Decode into caller-owned storage so benchmark timing excludes allocation.
    pub fn decode_into(&self, output: &mut [f32]) -> Result<(), QuantizationError> {
        require_len("decoded output", output.len(), self.k * self.n)?;
        let groups = self.k.div_ceil(self.config.group_size);
        for inner in 0..self.k {
            let group = inner / self.config.group_size;
            for column in 0..self.n {
                let logical = inner * self.n + column;
                let byte = self.packed[logical / 2];
                let nibble = if logical.is_multiple_of(2) {
                    byte
                } else {
                    byte >> 4
                } & 0x0f;
                let signed = (nibble as i8) << 4 >> 4;
                output[logical] = f32::from(signed) * self.scales[column * groups + group];
            }
        }
        Ok(())
    }

    /// Decode one logical weight without materializing a dequantized matrix.
    pub fn dequantized_at(&self, inner: usize, column: usize) -> Option<f32> {
        if inner >= self.k || column >= self.n {
            return None;
        }
        let logical = inner * self.n + column;
        let byte = self.packed[logical / 2];
        let nibble = if logical.is_multiple_of(2) {
            byte
        } else {
            byte >> 4
        } & 0x0f;
        let signed = (nibble as i8) << 4 >> 4;
        let groups = self.k.div_ceil(self.config.group_size);
        Some(f32::from(signed) * self.scales[column * groups + inner / self.config.group_size])
    }

    /// Reference W4A16 decode-GEMM with FP32 accumulation.
    pub fn gemm(&self, activations: &[f16], m: usize) -> Result<Vec<f32>, QuantizationError> {
        require_len("activations", activations.len(), elements(m, self.k)?)?;
        let weights = self.dequantize();
        let mut output = vec![0.0_f32; elements(m, self.n)?];
        for row in 0..m {
            for column in 0..self.n {
                let mut sum = 0.0_f32;
                for inner in 0..self.k {
                    sum += activations[row * self.k + inner].to_f32()
                        * weights[inner * self.n + column];
                }
                output[row * self.n + column] = sum;
            }
        }
        Ok(output)
    }

    pub fn quantization_error(&self, original: &[f32]) -> Result<ErrorMetrics, QuantizationError> {
        require_len("original weights", original.len(), self.k * self.n)?;
        Ok(ErrorMetrics::between(original, &self.dequantize()))
    }
}

/// Numerical error summary used by quantization and kernel validation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ErrorMetrics {
    pub checked_elements: usize,
    pub max_absolute_error: f64,
    pub max_relative_error: f64,
    pub rmse: f64,
}

impl ErrorMetrics {
    pub fn between(reference: &[f32], actual: &[f32]) -> Self {
        assert_eq!(reference.len(), actual.len());
        let mut max_absolute_error = 0.0_f64;
        let mut max_relative_error = 0.0_f64;
        let mut squared = 0.0_f64;
        for (&expected, &observed) in reference.iter().zip(actual) {
            let absolute = f64::from((observed - expected).abs());
            let relative = absolute / f64::from(expected.abs()).max(1.0e-12);
            max_absolute_error = max_absolute_error.max(absolute);
            max_relative_error = max_relative_error.max(relative);
            squared += absolute * absolute;
        }
        Self {
            checked_elements: reference.len(),
            max_absolute_error,
            max_relative_error,
            rmse: if reference.is_empty() {
                0.0
            } else {
                (squared / reference.len() as f64).sqrt()
            },
        }
    }
}

fn pack_signed_nibbles(values: &[i8]) -> Vec<u8> {
    values
        .chunks(2)
        .map(|pair| {
            let low = pair[0] as u8 & 0x0f;
            let high = pair.get(1).copied().unwrap_or(0) as u8 & 0x0f;
            low | (high << 4)
        })
        .collect()
}

fn unpack_signed_nibbles(packed: &[u8], logical_len: usize) -> Vec<i8> {
    (0..logical_len)
        .map(|index| {
            let byte = packed[index / 2];
            let nibble = if index % 2 == 0 { byte } else { byte >> 4 } & 0x0f;
            (nibble as i8) << 4 >> 4
        })
        .collect()
}

fn require_len(
    name: &'static str,
    actual: usize,
    expected: usize,
) -> Result<(), QuantizationError> {
    if actual != expected {
        return Err(QuantizationError::Length {
            name,
            actual,
            expected,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_nibbles_round_trip_all_codes_and_odd_tail() {
        let values = (-8..=7).chain([3]).collect::<Vec<_>>();
        let packed = pack_signed_nibbles(&values);
        assert_eq!(packed.len(), values.len().div_ceil(2));
        assert_eq!(unpack_signed_nibbles(&packed, values.len()), values);
    }

    #[test]
    fn quantizes_partial_groups_per_column() {
        let weights = vec![0.0, -7.0, 1.0, -6.0, 2.0, -5.0, 3.0, -4.0, 4.0, -3.0];
        let quantized = W4A16Weights::quantize(&weights, 5, 2, 3).unwrap();
        assert_eq!(quantized.shape(), (5, 2));
        assert_eq!(quantized.scales().len(), 4);
        assert_eq!(quantized.unpack().len(), 10);
        assert!(
            quantized
                .unpack()
                .iter()
                .all(|value| (-7..=7).contains(value))
        );
        let metrics = quantized.quantization_error(&weights).unwrap();
        assert_eq!(metrics.checked_elements, weights.len());
        assert!(metrics.max_absolute_error <= 3.0 / 7.0 + f64::EPSILON);
    }

    #[test]
    fn zero_groups_are_exact_and_non_finite_values_are_rejected() {
        let zero = W4A16Weights::quantize(&[0.0; 5], 5, 1, 4).unwrap();
        assert_eq!(zero.unpack(), vec![0; 5]);
        assert_eq!(zero.scales(), &[1.0, 1.0]);
        let error = W4A16Weights::quantize(&[0.0, f32::NAN], 2, 1, 2).unwrap_err();
        assert_eq!(
            error,
            QuantizationError::NonFiniteInput {
                name: "weights",
                index: 1
            }
        );
    }

    #[test]
    fn odd_shape_reference_gemm_matches_explicit_dequantization() {
        let weights = (0..35).map(|i| (i as f32 - 17.0) / 5.0).collect::<Vec<_>>();
        let quantized = W4A16Weights::quantize(&weights, 7, 5, 3).unwrap();
        let activations = (0..21)
            .map(|i| f16::from_f32((i as f32 - 10.0) / 7.0))
            .collect::<Vec<_>>();
        let actual = quantized.gemm(&activations, 3).unwrap();
        let dequantized = quantized.dequantize();
        let mut expected = vec![0.0_f32; 15];
        for row in 0..3 {
            for column in 0..5 {
                expected[row * 5 + column] = (0..7)
                    .map(|inner| {
                        activations[row * 7 + inner].to_f32() * dequantized[inner * 5 + column]
                    })
                    .sum();
            }
        }
        assert_eq!(actual, expected);
        let metrics = ErrorMetrics::between(&expected, &actual);
        assert_eq!(metrics.max_absolute_error, 0.0);
        assert_eq!(metrics.rmse, 0.0);
    }

    #[test]
    fn rejects_zero_group_size_and_wrong_activation_length() {
        assert_eq!(
            W4A16Weights::quantize(&[1.0], 1, 1, 0).unwrap_err(),
            QuantizationError::ZeroGroupSize
        );
        let weights = W4A16Weights::quantize(&[1.0], 1, 1, 1).unwrap();
        assert!(matches!(
            weights.gemm(&[], 1),
            Err(QuantizationError::Length {
                name: "activations",
                ..
            })
        ));
    }
}
