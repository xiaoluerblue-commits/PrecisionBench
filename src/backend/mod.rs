mod cpu_reference;
mod data;

#[cfg(target_os = "macos")]
mod accelerate;
#[cfg(target_os = "macos")]
mod metal;
#[cfg(target_os = "macos")]
pub(crate) mod metal_bandwidth;

pub use cpu_reference::CpuReference;

use crate::{cli::BackendKind, error::Result};

#[derive(Clone, Copy, Debug)]
pub struct GemmShape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

pub trait GemmBackend {
    fn descriptor(&self) -> BackendDescriptor;
    /// Execute one complete, synchronized operation.
    fn run(&mut self) -> Result<()>;
    /// Device execution time for the most recent run, when supplied by the API.
    fn device_time_ms(&self) -> Option<f64> {
        None
    }
    fn validate(&self) -> Result<Validation>;
}

pub fn create_backend(
    kind: BackendKind,
    shape: GemmShape,
    seed: u64,
) -> Result<Box<dyn GemmBackend>> {
    match kind {
        BackendKind::CpuReference => Ok(Box::new(CpuReference::new(shape, seed)?)),
        BackendKind::Auto => create_auto_backend(shape, seed),
        BackendKind::Accelerate => create_accelerate_backend(shape, seed),
        BackendKind::Metal => create_metal_backend(shape, seed),
        BackendKind::MetalFp16 => create_metal_fp16_backend(shape, seed),
    }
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
    pub name: &'static str,
    pub device: &'static str,
    pub storage_datatype: &'static str,
    pub compute_datatype: &'static str,
    pub accumulator_datatype: &'static str,
    pub execution_mode: &'static str,
    pub timing_scope: &'static str,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Validation {
    pub checked_elements: usize,
    pub max_absolute_error: f64,
    pub max_relative_error: f64,
    pub rmse: f64,
}
