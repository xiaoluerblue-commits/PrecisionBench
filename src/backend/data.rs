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
        let a_len = checked_elements(shape.m, shape.k)?;
        let b_len = checked_elements(shape.k, shape.n)?;
        let c_len = checked_elements(shape.m, shape.n)?;
        let mut generator = SplitMix64(seed);
        let a = (0..a_len).map(|_| generator.next_f32()).collect();
        let b = (0..b_len).map(|_| generator.next_f32()).collect();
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

    #[cfg(target_os = "macos")]
    pub fn inputs(&self) -> (&[f32], &[f32]) {
        (&self.a, &self.b)
    }

    pub fn validate(&self) -> Result<Validation> {
        self.validate_output(&self.c)
    }

    pub fn validate_output(&self, output: &[f32]) -> Result<Validation> {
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
            checked += 1;
        }
        if !max_abs.is_finite() || max_rel > 2.0e-3 {
            return Err(Error::Validation(format!(
                "FP32 GEMM mismatch: max relative error {max_rel:.3e}"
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
