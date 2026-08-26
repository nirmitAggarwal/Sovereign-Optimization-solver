//! # Sovereign Linalg
//!
//! Numerical linear algebra for solver internals: dense and sparse matrix
//! factorizations, solvers, and utility routines.
//!
//! All routines are designed for numerical stability with partial pivoting,
//! growth-factor monitoring, and threshold pivoting for ill-conditioned systems.

pub mod cholesky;
pub mod dense;
pub mod error;
pub mod eta;
pub mod sparse_lu;
pub mod iterative_refinement;
pub mod scaling;

pub use cholesky::{CholeskyFactorization, cholesky_factor};
pub use dense::{DenseMatrix, LuFactorization, solve_dense};
pub use error::LinalgError;
pub use eta::{EtaVector, ForestTomlinUpdate};
pub use sparse_lu::{SparseLu, amd_order, extract_basis, extract_basis_csc, solve_basis_dense, sparse_lu_factor};
pub use iterative_refinement::iterative_refinement;
pub use scaling::{ScalingFactors, infinity_norm_scale, unscale_solution, unscale_rhs};

