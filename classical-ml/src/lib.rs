pub mod data;
pub mod regression;
pub mod classification;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MlError {
    #[error("Polars error: {0}")]
    Polars(#[from] polars::error::PolarsError),
    #[error("Linfa fitting error: {0}")]
    Fit(String),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Serialization error: {0}")]
    Serialize(#[from] bincode::error::EncodeError),
    #[error("Deserialization error: {0}")]
    Deserialize(#[from] bincode::error::DecodeError),
    #[error("Missing column: {0}")]
    MissingColumn(String)
}