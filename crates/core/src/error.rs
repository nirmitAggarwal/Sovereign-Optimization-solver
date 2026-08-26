//! Error types for the sovereign solver.

/// Unified error type for all solver components.
#[derive(Debug, thiserror::Error)]
pub enum SolverError {
    #[error("Model is empty — no variables or constraints")]
    EmptyModel,

    #[error("Infeasible problem detected during presolve")]
    Infeasible,

    #[error("Unbounded objective — no finite optimum exists")]
    Unbounded,

    #[error("Numerical instability: {0}")]
    NumericalInstability(String),

    #[error("Factorization failed: {0}")]
    FactorizationFailed(String),

    #[error("Matrix singularity detected")]
    SingularMatrix,

    #[error("Invalid model: {0}")]
    InvalidModel(String),

    #[error("MPS/LP parse error at line {line}: {message}")]
    ParseError { line: usize, message: String },

    #[error("I/O error: {0}")]
    Io(#[from] ::std::io::Error),

    #[error("Iteration limit reached ({0} iterations)")]
    IterationLimit(usize),

    #[error("Node limit reached ({0} nodes explored)")]
    NodeLimit(usize),

    #[error("Time limit exceeded ({0:?})")]
    TimeLimit(std::time::Duration),

    #[error("Interrupted by user")]
    Interrupted,
}

/// Result type alias for solver operations.
pub type SolverResult<T> = Result<T, SolverError>;
