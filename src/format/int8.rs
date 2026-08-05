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
}
