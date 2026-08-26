//! # Sovereign Sparse
//!
//! Sparse matrix storage and operations optimized for LP/MILP/QP solver
//! internals. Provides both CSC (Compressed Sparse Column) and CSR
//! (Compressed Sparse Row) formats.
//!
//! **Design rationale:**
//! - **CSC** is the primary format for LP solvers: column-wise access aligns
//!   with the revised simplex method's pricing and column operations.
//! - **CSR** is used for row-wise operations (e.g., constraint evaluation,
//!   row slicing in B&C).
//! - Conversion between the two is O(nnz) and supports in-place transposition.

pub mod csc;
pub mod csr;
pub mod ops;
pub mod triplet;

pub use csc::CscMatrix;
pub use csr::CsrMatrix;
pub use triplet::TripletMatrix;
