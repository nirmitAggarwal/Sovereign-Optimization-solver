//! # Sovereign Simplex
//!
//! Revised Simplex Method for continuous Linear Programming.
//!
//! This module implements the two-phase revised simplex method with:
//! - LU factorization with partial pivoting for numerical stability
//! - Dantzig's largest-coefficient and steepest-edge pricing
//! - Bland's anti-cycling rule
//! - Explicit bound handling for upper-bounded variables
//! - Dual simplex capability (scaffolding)

pub mod revised_simplex;
pub mod pricing;
pub mod phase_i;
pub mod dual_simplex;
pub mod simplex_solver;

pub use dual_simplex::{DualSimplex, DualSimplexConfig};
pub use phase_i::{run_phase_i, StandardLp};
pub use pricing::{PricingResult, PricingStrategy};
pub use revised_simplex::{RevisedSimplex, SimplexConfig, SimplexStatus};
pub use simplex_solver::{SimplexSolver, WarmStart};
