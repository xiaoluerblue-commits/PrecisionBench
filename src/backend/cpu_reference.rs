use super::{BackendDescriptor, GemmBackend, GemmShape, Validation, data::GemmData};
use crate::error::Result;

pub struct CpuReference {
    data: GemmData,
}

impl CpuReference {
    pub fn new(shape: GemmShape, seed: u64) -> Result<Self> {
        Ok(Self {
            data: GemmData::new(shape, seed)?,
        })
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

    fn run(&mut self) -> Result<()> {
        self.multiply();
        std::hint::black_box(self.data.output());
        Ok(())
    }

    fn validate(&self) -> Result<Validation> {
        self.data.validate()
    }
}
