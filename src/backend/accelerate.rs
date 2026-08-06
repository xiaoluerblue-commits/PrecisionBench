use std::ffi::c_int;

use super::{
    BackendDescriptor, GemmBackend, GemmShape, SynchronousState, Validation, data::GemmData,
};
use crate::error::{Error, Result};

const CBLAS_ROW_MAJOR: c_int = 101;
const CBLAS_NO_TRANS: c_int = 111;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: c_int,
        trans_a: c_int,
        trans_b: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f32,
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        beta: f32,
        c: *mut f32,
        ldc: c_int,
    );
}

pub struct AccelerateSgemm {
    data: GemmData,
    m: c_int,
    n: c_int,
    k: c_int,
    state: SynchronousState,
}

impl AccelerateSgemm {
    pub fn new(shape: GemmShape, seed: u64) -> Result<Self> {
        let m = to_c_int(shape.m)?;
        let n = to_c_int(shape.n)?;
        let k = to_c_int(shape.k)?;
        Ok(Self {
            data: GemmData::new(shape, seed)?,
            m,
            n,
            k,
            state: SynchronousState::Ready,
        })
    }
}

impl GemmBackend for AccelerateSgemm {
    fn descriptor(&self) -> BackendDescriptor {
        BackendDescriptor {
            workload_kind: super::WorkloadKind::DenseGemm,
            name: "accelerate-sgemm",
            device: "CPU/system-library",
            storage_datatype: "FP32",
            activation_datatype: "FP32",
            compute_datatype: "FP32",
            accumulator_datatype: "FP32",
            execution_mode: "library",
            timing_scope: "synchronous wall",
            algorithmic_operation_semantics: super::FLOAT_GEMM_SEMANTICS,
            operation_rate_unit: "GFLOP/s",
        }
    }

    fn execute(&mut self) -> Result<()> {
        self.state.begin()?;
        let (a, b, c) = self.data.parts_mut();
        // SAFETY: buffers are contiguous row-major allocations sized from m/n/k. Leading
        // dimensions match the row-major CBLAS contract, and the call is synchronous.
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                self.m,
                self.n,
                self.k,
                1.0,
                a.as_ptr(),
                self.k,
                b.as_ptr(),
                self.n,
                0.0,
                c.as_mut_ptr(),
                self.n,
            );
        }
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

fn to_c_int(value: usize) -> Result<c_int> {
    value.try_into().map_err(|_| {
        Error::InvalidConfiguration("Accelerate dimensions must fit in a C int".into())
    })
}
