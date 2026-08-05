use super::{BackendDescriptor, GemmBackend, GemmShape, Validation};
use crate::error::{Error, Result};

pub struct CpuReference {
    shape: GemmShape,
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
}

impl CpuReference {
    pub fn new(shape: GemmShape, seed: u64) -> Result<Self> {
        let a_len = shape
            .m
            .checked_mul(shape.k)
            .ok_or(Error::DimensionOverflow)?;
        let b_len = shape
            .k
            .checked_mul(shape.n)
            .ok_or(Error::DimensionOverflow)?;
        let c_len = shape
            .m
            .checked_mul(shape.n)
            .ok_or(Error::DimensionOverflow)?;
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

    #[inline(never)]
    fn multiply(&mut self) {
        self.c.fill(0.0);
        let GemmShape { m, n, k } = self.shape;
        // ikj ordering gives the deliberately simple reference a reasonable cache path.
        for i in 0..m {
            for p in 0..k {
                let a = self.a[i * k + p];
                for j in 0..n {
                    self.c[i * n + j] += a * self.b[p * n + j];
                }
            }
        }
    }

    fn reference_element(&self, i: usize, j: usize) -> f64 {
        (0..self.shape.k)
            .map(|p| self.a[i * self.shape.k + p] as f64 * self.b[p * self.shape.n + j] as f64)
            .sum()
    }
}

impl GemmBackend for CpuReference {
    fn descriptor(&self) -> BackendDescriptor {
        BackendDescriptor {
            name: "cpu-reference",
            device: "CPU",
            storage_datatype: "FP32",
            compute_datatype: "FP32",
            accumulator_datatype: "FP32",
            execution_mode: "reference",
            timing_scope: "synchronous wall",
        }
    }

    fn run(&mut self) -> &[f32] {
        self.multiply();
        std::hint::black_box(&self.c)
    }

    fn validate(&self) -> Result<Validation> {
        let count = self.c.len().min(64);
        if count == 0 {
            return Err(Error::Validation("output matrix is empty".into()));
        }
        let stride = self.c.len().div_ceil(count);
        let mut checked = 0;
        let mut max_abs = 0.0_f64;
        let mut max_rel = 0.0_f64;
        let mut squared_error = 0.0;
        for index in (0..self.c.len()).step_by(stride).take(count) {
            let i = index / self.shape.n;
            let j = index % self.shape.n;
            let expected = self.reference_element(i, j);
            let actual = self.c[index] as f64;
            let absolute = (actual - expected).abs();
            let relative = absolute / expected.abs().max(1.0e-12);
            max_abs = max_abs.max(absolute);
            max_rel = max_rel.max(relative);
            squared_error += absolute * absolute;
            checked += 1;
        }
        if !max_abs.is_finite() || max_rel > 2.0e-3 {
            return Err(Error::Validation(format!(
                "FP32 reference mismatch: max relative error {max_rel:.3e}"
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

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^= value >> 31;
        let unit = (value >> 40) as f32 / (1_u32 << 24) as f32;
        unit - 0.5
    }
}
