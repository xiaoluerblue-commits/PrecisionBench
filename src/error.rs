#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("matrix dimensions overflow addressable memory")]
    DimensionOverflow,
    #[error("I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization failed: {0}")]
    Json(#[from] serde_json::Error),
    #[error("CSV export failed: {0}")]
    Csv(#[from] csv::Error),
    #[error("PNG rendering failed: {0}")]
    Plot(String),
    #[error("benchmark validation failed: {0}")]
    Validation(String),
    #[error("statistics require at least one finite, non-negative sample")]
    EmptySamples,
    #[error("invalid benchmark configuration: {0}")]
    InvalidConfiguration(String),
    #[cfg(target_os = "macos")]
    #[error("Metal backend failed: {0}")]
    Metal(String),
    #[error("backend {backend:?} is unsupported: {reason}")]
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    UnsupportedBackend {
        backend: crate::cli::BackendKind,
        reason: &'static str,
    },
    #[error("bandwidth backend {backend:?} is unsupported: {reason}")]
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    UnsupportedBandwidthBackend {
        backend: crate::cli::BandwidthBackendKind,
        reason: &'static str,
    },
    #[error("end-to-end backend {backend:?} is unsupported: {reason}")]
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    UnsupportedEndToEndBackend {
        backend: crate::cli::EndToEndBackendKind,
        reason: &'static str,
    },
}

pub type Result<T> = std::result::Result<T, Error>;
