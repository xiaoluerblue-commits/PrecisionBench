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
    #[error("benchmark validation failed: {0}")]
    Validation(String),
    #[error("statistics require at least one finite, non-negative sample")]
    EmptySamples,
}

pub type Result<T> = std::result::Result<T, Error>;
