//! # Sovereign Core
//!
//! Core data structures and traits for the sovereign optimization solver.
//! This crate defines the mathematical model representation that all solver
//! components operate on.

pub mod error;
pub mod model;
pub mod sensitivity;
pub mod status;
pub mod traits;
pub mod validation;

pub use error::{SolverError, SolverResult};
pub use model::{Constraint, ConstraintSense, Model, Objective, Variable, VariableBounds, VariableKind};
pub use sensitivity::{compute_sensitivity, SensitivityReport, ShadowPrice, ObjectiveRange, RhsRange, BasisStability, StabilityAssessment};
pub use status::{OptimizationSense, SolutionStatus, SolverSolution, SolverStats};
pub use traits::Numeric;
pub use validation::{SolutionValidator, ValidationReport};
