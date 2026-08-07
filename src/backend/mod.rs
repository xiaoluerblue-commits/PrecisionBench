mod cpu_reference;
mod cpu_w8a16;
pub(crate) mod data;

#[cfg(target_os = "macos")]
mod accelerate;
#[cfg(target_os = "macos")]
pub(crate) mod metal;
#[cfg(target_os = "macos")]
pub(crate) mod metal_bandwidth;
#[cfg(target_os = "macos")]
mod metal_iq2_xxs;
#[cfg(target_os = "macos")]
mod metal_iq3_xxs;
#[cfg(target_os = "macos")]
mod metal_mxfp4;
#[cfg(target_os = "macos")]
mod metal_w4a16;
#[cfg(target_os = "macos")]
mod metal_w8a8;
#[cfg(feature = "mlx")]
mod mlx;
#[cfg(target_os = "macos")]
mod mps;

pub use cpu_reference::CpuReference;
pub use cpu_w8a16::CpuW8A16;

use crate::{cli::BackendKind, error::Result};

#[derive(Clone, Copy, Debug)]
pub struct GemmShape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

pub trait GemmBackend {
    fn descriptor(&self) -> BackendDescriptor;
    /// Submit or synchronously execute one prepared operation.
    fn execute(&mut self) -> Result<()>;
    /// Wait for the submitted operation and return the backend to its ready state.
    fn synchronize(&mut self) -> Result<()>;
    /// Device execution time for the most recently synchronized operation.
    fn device_time_ms(&self) -> Option<f64> {
        None
    }
    fn quantization(&self) -> Option<QuantizationDescriptor> {
        None
    }
    fn validate(&self) -> Result<Validation>;
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum SynchronousState {
    #[default]
    Ready,
    Executed,
}

impl SynchronousState {
    pub(crate) fn begin(&mut self) -> Result<()> {
        if *self != Self::Ready {
            return Err(crate::error::Error::InvalidConfiguration(
                "backend execute called before synchronizing the previous operation".into(),
            ));
        }
        *self = Self::Executed;
        Ok(())
    }

    pub(crate) fn synchronize(&mut self) -> Result<()> {
        if *self != Self::Executed {
            return Err(crate::error::Error::InvalidConfiguration(
                "backend synchronize called without a pending operation".into(),
            ));
        }
        *self = Self::Ready;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct QuantizationDescriptor {
    pub scheme: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub specification: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub element_encoding: Option<&'static str>,
    pub weight_bits: u8,
    pub activation_bits: u8,
    pub group_axis: &'static str,
    pub group_size: Option<usize>,
    pub scale_datatype: &'static str,
    pub scale_layout: &'static str,
    pub zero_point: i32,
    pub zero_point_policy: &'static str,
}

pub fn create_backend(
    kind: BackendKind,
    shape: GemmShape,
    seed: u64,
    group_size: usize,
) -> Result<Box<dyn GemmBackend>> {
    match kind {
        BackendKind::CpuReference => Ok(Box::new(CpuReference::new(shape, seed)?)),
        BackendKind::CpuW8a16 => Ok(Box::new(CpuW8A16::new(shape, seed, group_size)?)),
        BackendKind::Auto => create_auto_backend(shape, seed),
        BackendKind::Accelerate => create_accelerate_backend(shape, seed),
        BackendKind::Mps => create_mps_backend(shape, seed),
        BackendKind::Metal => create_metal_backend(shape, seed),
        BackendKind::MetalFp16 => create_metal_fp16_backend(shape, seed),
        BackendKind::MetalBf16Fp32 => create_metal_bf16_fp32_backend(shape, seed),
        BackendKind::MetalW4a16 => create_metal_w4a16_backend(shape, seed, group_size),
        BackendKind::MetalW8a8 => create_metal_w8a8_backend(shape, seed),
        BackendKind::MetalMxfp4 => create_metal_mxfp4_backend(shape, seed),
        BackendKind::MetalIq2Xxs => create_metal_iq2_xxs_backend(shape, seed),
        BackendKind::MetalIq3Xxs => create_metal_iq3_xxs_backend(shape, seed),
        BackendKind::Mlx => create_mlx_backend(shape, seed),
    }
}

#[cfg(target_os = "macos")]
fn create_metal_iq3_xxs_backend(shape: GemmShape, seed: u64) -> Result<Box<dyn GemmBackend>> {
    Ok(Box::new(metal_iq3_xxs::MetalIq3Xxs::new(shape, seed)?))
}

#[cfg(not(target_os = "macos"))]
fn create_metal_iq3_xxs_backend(_shape: GemmShape, _seed: u64) -> Result<Box<dyn GemmBackend>> {
    Err(crate::error::Error::UnsupportedBackend {
        backend: BackendKind::MetalIq3Xxs,
        reason: "Metal GGML IQ3_XXS decode-compute is only available on macOS",
    })
}

#[cfg(target_os = "macos")]
fn create_metal_iq2_xxs_backend(shape: GemmShape, seed: u64) -> Result<Box<dyn GemmBackend>> {
    Ok(Box::new(metal_iq2_xxs::MetalIq2Xxs::new(shape, seed)?))
}

#[cfg(not(target_os = "macos"))]
fn create_metal_iq2_xxs_backend(_shape: GemmShape, _seed: u64) -> Result<Box<dyn GemmBackend>> {
    Err(crate::error::Error::UnsupportedBackend {
        backend: BackendKind::MetalIq2Xxs,
        reason: "Metal GGML IQ2_XXS decode-compute is only available on macOS",
    })
}

#[cfg(target_os = "macos")]
fn create_metal_bf16_fp32_backend(shape: GemmShape, seed: u64) -> Result<Box<dyn GemmBackend>> {
    Ok(Box::new(metal::MetalBf16Fp32::new(shape, seed)?))
}

#[cfg(not(target_os = "macos"))]
fn create_metal_bf16_fp32_backend(_shape: GemmShape, _seed: u64) -> Result<Box<dyn GemmBackend>> {
    Err(crate::error::Error::UnsupportedBackend {
        backend: BackendKind::MetalBf16Fp32,
        reason: "Metal MSL 3.1 BF16 storage is only available on supported macOS devices",
    })
}

fn create_mlx_backend(_shape: GemmShape, _seed: u64) -> Result<Box<dyn GemmBackend>> {
    #[cfg(feature = "mlx")]
    let reason = mlx::UNAVAILABLE_REASON;
    #[cfg(not(feature = "mlx"))]
    let reason = "MLX support was not enabled at build time; rebuild with --features mlx (the current integration remains unavailable pending a version-pinned C++ adapter)";

    Err(crate::error::Error::UnsupportedBackend {
        backend: BackendKind::Mlx,
        reason,
    })
}

#[cfg(target_os = "macos")]
fn create_mps_backend(shape: GemmShape, seed: u64) -> Result<Box<dyn GemmBackend>> {
    Ok(Box::new(mps::MpsFp32::new(shape, seed)?))
}

#[cfg(not(target_os = "macos"))]
fn create_mps_backend(_shape: GemmShape, _seed: u64) -> Result<Box<dyn GemmBackend>> {
    Err(crate::error::Error::UnsupportedBackend {
        backend: BackendKind::Mps,
        reason: "Metal Performance Shaders is only available on macOS",
    })
}

#[cfg(target_os = "macos")]
fn create_metal_w8a8_backend(shape: GemmShape, seed: u64) -> Result<Box<dyn GemmBackend>> {
    Ok(Box::new(metal_w8a8::MetalW8A8I32::new(shape, seed)?))
}

#[cfg(not(target_os = "macos"))]
fn create_metal_w8a8_backend(_shape: GemmShape, _seed: u64) -> Result<Box<dyn GemmBackend>> {
    Err(crate::error::Error::UnsupportedBackend {
        backend: BackendKind::MetalW8a8,
        reason: "Metal W8A8 is only available on macOS",
    })
}

#[cfg(target_os = "macos")]
fn create_metal_mxfp4_backend(shape: GemmShape, seed: u64) -> Result<Box<dyn GemmBackend>> {
    Ok(Box::new(metal_mxfp4::MetalMxFp4::new(shape, seed)?))
}

#[cfg(not(target_os = "macos"))]
fn create_metal_mxfp4_backend(_shape: GemmShape, _seed: u64) -> Result<Box<dyn GemmBackend>> {
    Err(crate::error::Error::UnsupportedBackend {
        backend: BackendKind::MetalMxfp4,
        reason: "Metal MXFP4 decode-compute is only available on macOS",
    })
}

#[cfg(target_os = "macos")]
fn create_metal_fp16_backend(shape: GemmShape, seed: u64) -> Result<Box<dyn GemmBackend>> {
    Ok(Box::new(metal::MetalFp16Fp32::new(shape, seed)?))
}

#[cfg(not(target_os = "macos"))]
fn create_metal_fp16_backend(_shape: GemmShape, _seed: u64) -> Result<Box<dyn GemmBackend>> {
    Err(crate::error::Error::UnsupportedBackend {
        backend: BackendKind::MetalFp16,
        reason: "Metal is only available on macOS",
    })
}

#[cfg(target_os = "macos")]
fn create_metal_w4a16_backend(
    shape: GemmShape,
    seed: u64,
    group_size: usize,
) -> Result<Box<dyn GemmBackend>> {
    Ok(Box::new(metal_w4a16::MetalW4A16::new(
        shape, seed, group_size,
    )?))
}

#[cfg(not(target_os = "macos"))]
fn create_metal_w4a16_backend(
    _shape: GemmShape,
    _seed: u64,
    _group_size: usize,
) -> Result<Box<dyn GemmBackend>> {
    Err(crate::error::Error::UnsupportedBackend {
        backend: BackendKind::MetalW4a16,
        reason: "Metal W4A16 is only available on macOS",
    })
}

#[cfg(target_os = "macos")]
fn create_metal_backend(shape: GemmShape, seed: u64) -> Result<Box<dyn GemmBackend>> {
    Ok(Box::new(metal::MetalFp32::new(shape, seed)?))
}

#[cfg(not(target_os = "macos"))]
fn create_metal_backend(_shape: GemmShape, _seed: u64) -> Result<Box<dyn GemmBackend>> {
    Err(crate::error::Error::UnsupportedBackend {
        backend: BackendKind::Metal,
        reason: "Metal is only available on macOS",
    })
}

#[cfg(target_os = "macos")]
fn create_auto_backend(shape: GemmShape, seed: u64) -> Result<Box<dyn GemmBackend>> {
    create_accelerate_backend(shape, seed)
}

#[cfg(not(target_os = "macos"))]
fn create_auto_backend(shape: GemmShape, seed: u64) -> Result<Box<dyn GemmBackend>> {
    Ok(Box::new(CpuReference::new(shape, seed)?))
}

#[cfg(target_os = "macos")]
fn create_accelerate_backend(shape: GemmShape, seed: u64) -> Result<Box<dyn GemmBackend>> {
    Ok(Box::new(accelerate::AccelerateSgemm::new(shape, seed)?))
}

#[cfg(not(target_os = "macos"))]
fn create_accelerate_backend(_shape: GemmShape, _seed: u64) -> Result<Box<dyn GemmBackend>> {
    Err(crate::error::Error::UnsupportedBackend {
        backend: BackendKind::Accelerate,
        reason: "Apple Accelerate is only available on macOS",
    })
}

#[derive(Clone, Copy, Debug)]
pub struct BackendDescriptor {
    pub workload_kind: WorkloadKind,
    pub name: &'static str,
    pub device: &'static str,
    pub storage_datatype: &'static str,
    pub activation_datatype: &'static str,
    pub compute_datatype: &'static str,
    pub accumulator_datatype: &'static str,
    pub execution_mode: &'static str,
    pub timing_scope: &'static str,
    pub algorithmic_operation_semantics: &'static str,
    pub operation_rate_unit: &'static str,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WorkloadKind {
    DenseGemm,
    DecodeGemm,
}

impl WorkloadKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DenseGemm => "dense-gemm",
            Self::DecodeGemm => "decode-gemm",
        }
    }
}

pub const FLOAT_GEMM_SEMANTICS: &str = "2*M*N*K logical floating-point operations";
pub const DECODE_GEMM_SEMANTICS: &str =
    "2*M*N*K equivalent floating operations for decode-compute; not native low-bit arithmetic";
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub const INTEGER_GEMM_SEMANTICS: &str = "2*M*N*K logical scalar integer multiply/add operations";

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Validation {
    pub checked_elements: usize,
    pub max_absolute_error: f64,
    pub max_relative_error: f64,
    pub rmse: f64,
}
