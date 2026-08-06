//! Canonical, device-independent definitions of quantized storage formats.
//!
//! These implementations are correctness references. They do not imply that a
//! backend has native low-precision arithmetic support.

mod int4;
mod int8;
mod iq;
mod mxfp4;

pub use int4::{ErrorMetrics, W4A16Config, W4A16Weights, ZeroPointPolicy};
pub use int8::{W8A8Config, W8A16Config, W8A16Weights, gemm_w8a8_i32};
pub use iq::{
    IQ2_XXS_BLOCK_BYTES, IQ2_XXS_QK, IQ2_XXS_UPSTREAM_COMMIT, IQ3_XXS_BLOCK_BYTES, IQ3_XXS_QK,
    IQ3_XXS_UPSTREAM_COMMIT, Iq2XxsBlock, Iq2XxsError, Iq2XxsTensor, Iq3XxsBlock, Iq3XxsError,
    Iq3XxsTensor, IqFormat, UnsupportedFormat, iq_reference_support,
};
#[cfg(target_os = "macos")]
pub(crate) use iq::{
    IQ2_XXS_ORACLE_BLOCK, IQ3_XXS_ORACLE_BLOCK, iq2_xxs_grid, iq2_xxs_signs, iq3_xxs_grid,
    iq3_xxs_signs,
};
pub use mxfp4::{E2M1Rounding, MxFp4Config, MxFp4Tensor, ScaleSelection};

/// Errors produced while validating, packing, or evaluating a format.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum QuantizationError {
    #[error("{name} length is {actual}, expected {expected}")]
    Length {
        name: &'static str,
        actual: usize,
        expected: usize,
    },
    #[error("matrix dimensions overflow addressable memory")]
    DimensionOverflow,
    #[error("group size must be greater than zero")]
    ZeroGroupSize,
    #[error("{name} contains a non-finite value at index {index}")]
    NonFiniteInput { name: &'static str, index: usize },
    #[error("INT32 accumulation overflowed at output element ({row}, {column})")]
    AccumulatorOverflow { row: usize, column: usize },
}

pub(crate) fn elements(rows: usize, columns: usize) -> Result<usize, QuantizationError> {
    rows.checked_mul(columns)
        .ok_or(QuantizationError::DimensionOverflow)
}
