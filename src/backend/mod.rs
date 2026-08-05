mod cpu_reference;

pub use cpu_reference::CpuReference;

use crate::error::Result;

#[derive(Clone, Copy, Debug)]
pub struct GemmShape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

pub trait GemmBackend {
    fn descriptor(&self) -> BackendDescriptor;
    fn run(&mut self) -> &[f32];
    fn validate(&self) -> Result<Validation>;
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
