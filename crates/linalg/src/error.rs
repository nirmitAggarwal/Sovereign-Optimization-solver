//! Error types for linear algebra operations.

/// Errors specific to linear algebra routines.
#[derive(Debug, thiserror::Error)]
pub enum LinalgError {
    #[error("Matrix is singular (zero pivot at position {pivot})")]
    SingularMatrix { pivot: usize },

    #[error("Dimension mismatch: {msg}")]
    DimensionMismatch { msg: String },

    #[error("Numerical instability: growth factor = {growth_factor:.6e} exceeds threshold {threshold:.6e}")]
    GrowthFactorExceeded {
        growth_factor: f64,
        threshold: f64,
    },

    #[error("Matrix must be square, got {nrows}×{ncols}")]
    NotSquare { nrows: usize, ncols: usize },

    #[error("Invalid input: {msg}")]
    InvalidInput { msg: String },
}

impl LinalgError {
    pub fn singular(pivot: usize) -> Self {
        Self::SingularMatrix { pivot }
    }

    pub fn dimension_mismatch(msg: impl Into<String>) -> Self {
        Self::DimensionMismatch { msg: msg.into() }
    }
}
