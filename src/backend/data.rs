use super::{GemmShape, Validation};
use crate::error::{Error, Result};

pub struct GemmData {
    shape: GemmShape,
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
}

impl GemmData {
    pub fn new(shape: GemmShape, seed: u64) -> Result<Self> {
        Self::new_transformed(shape, seed, |value| value)
    }

    #[cfg(target_os = "macos")]
    pub fn new_fp16_rounded(shape: GemmShape, seed: u64) -> Result<Self> {
        Self::new_transformed(shape, seed, |value| half::f16::from_f32(value).to_f32())
    }

    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub fn new_bf16_rounded(shape: GemmShape, seed: u64) -> Result<Self> {
        Self::new_transformed(shape, seed, |value| half::bf16::from_f32(value).to_f32())
    }

    fn new_transformed(
        shape: GemmShape,
        seed: u64,
        transform: impl Fn(f32) -> f32,
    ) -> Result<Self> {
        let a_len = checked_elements(shape.m, shape.k)?;
        let b_len = checked_elements(shape.k, shape.n)?;
        let c_len = checked_elements(shape.m, shape.n)?;
        let mut generator = SplitMix64(seed);
        let a = (0..a_len)
            .map(|_| transform(generator.next_f32()))
            .collect();
        let b = (0..b_len)
            .map(|_| transform(generator.next_f32()))
            .collect();
        Ok(Self {
            shape,
            a,
            b,
            c: vec![0.0; c_len],
        })
    }

    pub fn shape(&self) -> GemmShape {
        self.shape
    }

    pub fn parts_mut(&mut self) -> (&[f32], &[f32], &mut [f32]) {
        (&self.a, &self.b, &mut self.c)
    }

    pub fn output(&self) -> &[f32] {
        &self.c
    }

    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub fn inputs(&self) -> (&[f32], &[f32]) {
        (&self.a, &self.b)
    }

    pub fn validate(&self) -> Result<Validation> {
        self.validate_output(&self.c)
    }

    pub fn validate_output(&self, output: &[f32]) -> Result<Validation> {
        self.validate_output_with_tolerance(output, 2.0e-3, 1.0e-5, "FP32")
    }

    pub fn validate_output_with_tolerance(
        &self,
        output: &[f32],
        max_relative_tolerance: f64,
        max_absolute_tolerance: f64,
        format: &str,
    ) -> Result<Validation> {
        if output.len() != self.c.len() {
            return Err(Error::Validation("output matrix length mismatch".into()));
        }
        let count = output.len().min(64);
        if count == 0 {
            return Err(Error::Validation("output matrix is empty".into()));
        }
        let stride = output.len().div_ceil(count);
        let mut checked = 0;
        let mut max_abs = 0.0_f64;
        let mut max_rel = 0.0_f64;
        let mut squared_error = 0.0;
        let mut tolerance_violated = false;
        for index in (0..output.len()).step_by(stride).take(count) {
            let i = index / self.shape.n;
            let j = index % self.shape.n;
            let expected: f64 = (0..self.shape.k)
                .map(|p| self.a[i * self.shape.k + p] as f64 * self.b[p * self.shape.n + j] as f64)
                .sum();
            let actual = output[index] as f64;
            let absolute = (actual - expected).abs();
            let relative = absolute / expected.abs().max(1.0e-12);
            max_abs = max_abs.max(absolute);
            max_rel = max_rel.max(relative);
            squared_error += absolute * absolute;
            tolerance_violated |=
                absolute > max_absolute_tolerance && relative > max_relative_tolerance;
            checked += 1;
        }
        if !max_abs.is_finite() || tolerance_violated {
            return Err(Error::Validation(format!(
                "{format} GEMM mismatch: max relative error {max_rel:.3e} (limit {max_relative_tolerance:.3e}), max absolute error {max_abs:.3e} (limit {max_absolute_tolerance:.3e})"
            )));
        }
        Ok(Validation {
            checked_elements: checked,
            max_absolute_error: max_abs,
            max_relative_error: max_rel,
            rmse: (squared_error / checked as f64).sqrt(),
        })
    }
}

fn checked_elements(rows: usize, columns: usize) -> Result<usize> {
    rows.checked_mul(columns).ok_or(Error::DimensionOverflow)
}

pub(crate) struct SplitMix64(pub(crate) u64);

impl SplitMix64 {
    pub(crate) fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^= value >> 31;
        let unit = (value >> 40) as f32 / (1_u32 << 24) as f32;
        unit - 0.5
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_oracle_inputs_are_round_to_nearest_even_values() {
        let data = GemmData::new_bf16_rounded(GemmShape { m: 3, n: 5, k: 7 }, 0x5eed).unwrap();
        let (a, b) = data.inputs();
        assert!(
            a.iter()
                .chain(b)
                .all(|&value| half::bf16::from_f32(value).to_f32().to_bits() == value.to_bits())
        );
    }
}
