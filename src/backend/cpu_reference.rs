use super::{
    BackendDescriptor, GemmBackend, GemmShape, SynchronousState, Validation, data::GemmData,
};
use crate::error::Result;

pub struct CpuReference {
    data: GemmData,
    state: SynchronousState,
}

impl CpuReference {
    pub fn new(shape: GemmShape, seed: u64) -> Result<Self> {
        Ok(Self {
            data: GemmData::new(shape, seed)?,
            state: SynchronousState::Ready,
        })
    }

    #[cfg(test)]
    fn from_data(data: GemmData) -> Self {
        Self {
            data,
            state: SynchronousState::Ready,
        }
    }

    #[inline(never)]
    fn multiply(&mut self) {
        let shape = self.data.shape();
        let (a, b, c) = self.data.parts_mut();
        c.fill(0.0);
        for i in 0..shape.m {
            for p in 0..shape.k {
                let a_value = a[i * shape.k + p];
                for j in 0..shape.n {
                    c[i * shape.n + j] += a_value * b[p * shape.n + j];
                }
            }
        }
    }
}

impl GemmBackend for CpuReference {
    fn descriptor(&self) -> BackendDescriptor {
        BackendDescriptor {
            workload_kind: super::WorkloadKind::DenseGemm,
            name: "cpu-reference",
            device: "CPU",
            storage_datatype: "FP32",
            activation_datatype: "FP32",
            compute_datatype: "FP32",
            accumulator_datatype: "FP32",
            execution_mode: "reference",
            timing_scope: "synchronous wall",
            algorithmic_operation_semantics: super::FLOAT_GEMM_SEMANTICS,
            operation_rate_unit: "GFLOP/s",
        }
    }

    fn execute(&mut self) -> Result<()> {
        self.state.begin()?;
        self.multiply();
        std::hint::black_box(self.data.output());
        Ok(())
    }

    fn synchronize(&mut self) -> Result<()> {
        self.state.synchronize()
    }

    fn validate(&self) -> Result<Validation> {
        self.data.validate()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::data::validate_special_output;

    #[test]
    fn lifecycle_rejects_missing_and_duplicate_transitions() {
        let mut backend = CpuReference::new(GemmShape { m: 2, n: 3, k: 4 }, 7).unwrap();
        assert!(backend.synchronize().is_err());
        backend.execute().unwrap();
        assert!(backend.execute().is_err());
        backend.synchronize().unwrap();
        assert!(backend.synchronize().is_err());
        backend.validate().unwrap();
    }

    #[test]
    fn fp32_special_values_propagate_on_odd_small_matrix_outside_benchmarking() {
        let shape = GemmShape { m: 5, n: 5, k: 3 };
        let a = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            -f32::MAX,
        ]
        .into_iter()
        .flat_map(|value| [value, 0.0, 0.0])
        .collect();
        let b = vec![
            1.0, -1.0, 2.0, -2.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        ];
        let data = GemmData::from_inputs(shape, a, b).unwrap();
        let expected = data.reference_output_f32();
        let mut backend = CpuReference::from_data(data);
        backend.multiply();
        validate_special_output(&expected, backend.data.output(), 0.0, 0.0, false).unwrap();
        assert!(expected.iter().any(|value| value.is_nan()));
        assert!(expected.iter().any(|value| value.is_infinite()));
        assert_eq!(expected[3 * shape.n + 4].to_bits(), 0.0_f32.to_bits());
    }
}
