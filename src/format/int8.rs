use half::f16;
use serde::Serialize;

use super::{QuantizationError, elements};

/// Semantic description of the exact integer reference path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct W8A8Config {
    pub storage_datatype: &'static str,
    pub activation_datatype: &'static str,
    pub compute_datatype: &'static str,
    pub accumulator_datatype: &'static str,
    pub zero_point: i32,
}

/// Signed symmetric INT8 weight storage for a W8A16 decode-compute reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct W8A16Config {
    pub storage_datatype: &'static str,
    pub activation_datatype: &'static str,
    pub compute_datatype: &'static str,
    pub accumulator_datatype: &'static str,
    pub scale_datatype: &'static str,
    pub scale_layout: &'static str,
    pub group_size: usize,
    pub zero_point: i32,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct W8A16Weights {
    k: usize,
    n: usize,
    config: W8A16Config,
    values: Vec<i8>,
    scales: Vec<f32>,
}

impl W8A16Weights {
    pub fn quantize(
        weights: &[f32],
        k: usize,
        n: usize,
        group_size: usize,
    ) -> Result<Self, QuantizationError> {
        require_len("weights", weights.len(), elements(k, n)?)?;
        if group_size == 0 {
            return Err(QuantizationError::ZeroGroupSize);
        }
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
        let groups = k.div_ceil(group_size);
        let mut values = vec![0_i8; weights.len()];
        let mut scales = vec![1.0_f32; elements(n, groups)?];
        for column in 0..n {
            for group in 0..groups {
                let start = group * group_size;
                let end = (start + group_size).min(k);
                let maximum = (start..end)
                    .map(|inner| weights[inner * n + column].abs())
                    .fold(0.0, f32::max);
                let scale = if maximum == 0.0 { 1.0 } else { maximum / 127.0 };
                scales[column * groups + group] = scale;
                for inner in start..end {
                    values[inner * n + column] = (weights[inner * n + column] / scale)
                        .round()
                        .clamp(-127.0, 127.0)
                        as i8;
                }
            }
        }
        Ok(Self {
            k,
            n,
            config: W8A16Config {
                storage_datatype: "signed INT8 row-major weights",
                activation_datatype: "FP16 row-major",
                compute_datatype: "FP32 after weight dequantization and activation conversion",
                accumulator_datatype: "FP32",
                scale_datatype: "FP32",
                scale_layout: "[column][ceil(K/group_size)]",
                group_size,
                zero_point: 0,
            },
            values,
            scales,
        })
    }

    pub fn config(&self) -> W8A16Config {
        self.config
    }
    pub fn values(&self) -> &[i8] {
        &self.values
    }
    pub fn scales(&self) -> &[f32] {
        &self.scales
    }
    pub fn dequantize(&self) -> Vec<f32> {
        let groups = self.k.div_ceil(self.config.group_size);
        (0..self.k)
            .flat_map(|inner| {
                (0..self.n).map(move |column| {
                    f32::from(self.values[inner * self.n + column])
                        * self.scales[column * groups + inner / self.config.group_size]
                })
            })
            .collect()
    }
    /// CPU storage-decode-compute reference; this is not native INT8 arithmetic.
    pub fn gemm(&self, activations: &[f16], m: usize) -> Result<Vec<f32>, QuantizationError> {
        let mut output = vec![0.0; elements(m, self.n)?];
        self.gemm_into(activations, m, &mut output)?;
        Ok(output)
    }

    /// Allocation-free CPU storage-decode-compute path for benchmark backends.
    pub fn gemm_into(
        &self,
        activations: &[f16],
        m: usize,
        output: &mut [f32],
    ) -> Result<(), QuantizationError> {
        require_len("activations", activations.len(), elements(m, self.k)?)?;
        require_len("output", output.len(), elements(m, self.n)?)?;
        let groups = self.k.div_ceil(self.config.group_size);
        for row in 0..m {
            for column in 0..self.n {
                let mut sum = 0.0_f32;
                for inner in 0..self.k {
                    let weight = f32::from(self.values[inner * self.n + column])
                        * self.scales[column * groups + inner / self.config.group_size];
                    sum += activations[row * self.k + inner].to_f32() * weight;
                }
                output[row * self.n + column] = sum;
            }
        }
        Ok(())
    }

    pub fn dequantized_at(&self, inner: usize, column: usize) -> f32 {
        let groups = self.k.div_ceil(self.config.group_size);
        f32::from(self.values[inner * self.n + column])
            * self.scales[column * groups + inner / self.config.group_size]
    }
}

impl Default for W8A8Config {
    fn default() -> Self {
        Self {
            storage_datatype: "signed INT8",
            activation_datatype: "signed INT8",
            compute_datatype: "INT8 multiply",
            accumulator_datatype: "INT32",
            zero_point: 0,
        }
    }
}

/// Exact row-major `A[M,K] * B[K,N]` with checked INT32 accumulation.
pub fn gemm_w8a8_i32(
    a: &[i8],
    b: &[i8],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<i32>, QuantizationError> {
    require_len("A", a.len(), elements(m, k)?)?;
    require_len("B", b.len(), elements(k, n)?)?;
    let mut output = vec![0_i32; elements(m, n)?];
    for row in 0..m {
        for column in 0..n {
            let mut sum = 0_i32;
            for inner in 0..k {
                let product = i32::from(a[row * k + inner]) * i32::from(b[inner * n + column]);
                sum = sum
                    .checked_add(product)
                    .ok_or(QuantizationError::AccumulatorOverflow { row, column })?;
            }
            output[row * n + column] = sum;
        }
    }
    Ok(output)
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
    fn exact_odd_shape_and_extreme_values() {
        let a = [i8::MIN, 0, i8::MAX, 3, -4, 5];
        let b = [1, 2, -3, 4, 5, -6, 7, 8, -9];
        let actual = gemm_w8a8_i32(&a, &b, 2, 3, 3).unwrap();
        assert_eq!(actual, vec![761, 760, -759, 22, 26, -30]);
    }

    #[test]
    fn rejects_wrong_storage_length() {
        let error = gemm_w8a8_i32(&[1], &[1], 1, 1, 2).unwrap_err();
        assert!(matches!(error, QuantizationError::Length { name: "A", .. }));
    }

    #[test]
    fn w8a16_contract_handles_odd_shapes_partial_groups_and_zero_columns() {
        let weights = [0.0, -2.0, 1.0, 0.0, 2.0, 2.0, -3.0, 0.0, 4.0, -4.0];
        let packed = W8A16Weights::quantize(&weights, 5, 2, 3).unwrap();
        assert_eq!(packed.values().len(), 10);
        assert_eq!(packed.scales().len(), 4);
        assert_eq!(packed.config().zero_point, 0);
        assert_eq!(packed.config().scale_layout, "[column][ceil(K/group_size)]");
        let activations = [
            f16::from_f32(1.0),
            f16::from_f32(-1.0),
            f16::from_f32(0.5),
            f16::from_f32(2.0),
            f16::from_f32(-2.0),
        ];
        let actual = packed.gemm(&activations, 1).unwrap();
        let decoded = packed.dequantize();
        let expected = (0..2)
            .map(|column| {
                (0..5)
                    .map(|inner| activations[inner].to_f32() * decoded[inner * 2 + column])
                    .sum::<f32>()
            })
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
    }

    #[test]
    fn w8a16_rejects_invalid_inputs() {
        assert!(matches!(
            W8A16Weights::quantize(&[1.0], 1, 1, 0),
            Err(QuantizationError::ZeroGroupSize)
        ));
        assert!(matches!(
            W8A16Weights::quantize(&[f32::NAN], 1, 1, 1),
            Err(QuantizationError::NonFiniteInput { .. })
        ));
    }

    #[test]
    fn w8a16_gemm_into_reuses_preallocated_output() {
        let weights = W8A16Weights::quantize(&[1.0, -2.0, 3.0, 4.0], 2, 2, 3).unwrap();
        let activations = [f16::from_f32(0.5), f16::from_f32(-1.0)];
        let expected = weights.gemm(&activations, 1).unwrap();
        let mut output = vec![f32::NAN; 2];
        weights.gemm_into(&activations, 1, &mut output).unwrap();
        assert_eq!(output, expected);
    }
}
