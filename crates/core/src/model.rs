//! Core LP/MILP/QP model representation.
//!
//! The `Model` struct is the primary input to all solver algorithms. It
//! represents the optimization problem in a form that is solver-agnostic:
//!
//! ```text
//!     minimize  c^T x + ½ x^T Q x
//!     subject to  A x  ≷ b
//!                 l ≤ x ≤ u
//!                 x_j ∈ ℤ  for j ∈ I
//! ```

use crate::error::{SolverError, SolverResult};
use crate::status::OptimizationSense;

// ---------------------------------------------------------------------------
// Variable
// ---------------------------------------------------------------------------

/// Kind of a variable (continuous vs integer).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VariableKind {
    Continuous,
    Binary,
    Integer,
}

/// A named variable with bounds and kind.
#[derive(Debug, Clone)]
pub struct Variable {
    /// Human-readable name (used in I/O and diagnostics).
    pub name: String,
    /// Lower bound (use `f64::NEG_INFINITY` for unbounded below).
    pub lower: f64,
    /// Upper bound (use `f64::INFINITY` for unbounded above).
    pub upper: f64,
    /// Variable kind.
    pub kind: VariableKind,
}

impl Variable {
    /// Create a continuous variable with default bounds [0, +∞).
    pub fn continuous(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            lower: 0.0,
            upper: f64::INFINITY,
            kind: VariableKind::Continuous,
        }
    }

    /// Create an integer variable with default bounds [0, +∞).
    pub fn integer(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            lower: 0.0,
            upper: f64::INFINITY,
            kind: VariableKind::Integer,
        }
    }

    /// Create a binary variable with fixed bounds [0, 1].
    pub fn binary(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            lower: 0.0,
            upper: 1.0,
            kind: VariableKind::Binary,
        }
    }

    /// Set the lower bound.
    pub fn with_lower(mut self, lb: f64) -> Self {
        self.lower = lb;
        self
    }

    /// Set the upper bound.
    pub fn with_upper(mut self, ub: f64) -> Self {
        self.upper = ub;
        self
    }

    /// Set the full bounds.
    pub fn with_bounds(mut self, lb: f64, ub: f64) -> Self {
        self.lower = lb;
        self.upper = ub;
        self
    }

    /// Returns true if the variable is at its lower bound.
    pub fn at_lower_bound(&self, value: f64) -> bool {
        (value - self.lower).abs() < 1e-8
    }

    /// Returns true if the variable is at its upper bound.
    pub fn at_upper_bound(&self, value: f64) -> bool {
        (value - self.upper).abs() < 1e-8
    }

    /// Returns true if the variable is fixed (lower == upper).
    pub fn is_fixed(&self) -> bool {
        (self.upper - self.lower).abs() < 1e-12
    }

    /// Returns true if the variable is integer-valued.
    pub fn is_integer(&self) -> bool {
        matches!(self.kind, VariableKind::Integer | VariableKind::Binary)
    }

    /// Returns true if the variable is binary.
    pub fn is_binary(&self) -> bool {
        self.kind == VariableKind::Binary
    }
}

// ---------------------------------------------------------------------------
// Variable Bounds (compact representation for solver internals)
// ---------------------------------------------------------------------------

/// Compact bounds representation — used inside the solver for fast access.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VariableBounds {
    pub lower: f64,
    pub upper: f64,
}

impl VariableBounds {
    #[inline]
    pub fn free() -> Self {
        Self { lower: f64::NEG_INFINITY, upper: f64::INFINITY }
    }

    #[inline]
    pub fn nonneg() -> Self {
        Self { lower: 0.0, upper: f64::INFINITY }
    }

    #[inline]
    pub fn fixed(value: f64) -> Self {
        Self { lower: value, upper: value }
    }

    #[inline]
    pub fn is_fixed(&self) -> bool {
        (self.upper - self.lower).abs() < 1e-12
    }
}

// ---------------------------------------------------------------------------
// Constraint
// ---------------------------------------------------------------------------

/// Sense of a constraint row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConstraintSense {
    /// a^T x ≤ b
    LessEqual,
    /// a^T x ≥ b
    GreaterEqual,
    /// a^T x = b
    Equal,
}

/// A named linear constraint.
#[derive(Debug, Clone)]
pub struct Constraint {
    /// Human-readable name.
    pub name: String,
    /// Constraint sense.
    pub sense: ConstraintSense,
    /// Right-hand side value.
    pub rhs: f64,
    /// Row index in the constraint matrix A (set during model finalization).
    pub row_index: Option<usize>,
}

impl Constraint {
    /// Create a ≤ constraint.
    pub fn less_equal(name: impl Into<String>, rhs: f64) -> Self {
        Self {
            name: name.into(),
            sense: ConstraintSense::LessEqual,
            rhs,
            row_index: None,
        }
    }

    /// Create a ≥ constraint.
    pub fn greater_equal(name: impl Into<String>, rhs: f64) -> Self {
        Self {
            name: name.into(),
            sense: ConstraintSense::GreaterEqual,
            rhs,
            row_index: None,
        }
    }

    /// Create an = constraint.
    pub fn equal(name: impl Into<String>, rhs: f64) -> Self {
        Self {
            name: name.into(),
            sense: ConstraintSense::Equal,
            rhs,
            row_index: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Objective
// ---------------------------------------------------------------------------

/// Objective function data.
#[derive(Debug, Clone)]
pub struct Objective {
    /// Optimization direction.
    pub sense: OptimizationSense,
    /// Linear cost coefficients: `c[j]` is the coefficient of variable `j`.
    pub coefficients: Vec<f64>,
    /// Constant offset (ignored by most algorithms but preserved for reporting).
    pub constant: f64,
}

impl Objective {
    /// Create a minimization objective with zero costs.
    pub fn minimize(num_vars: usize) -> Self {
        Self {
            sense: OptimizationSense::Minimize,
            coefficients: vec![0.0; num_vars],
            constant: 0.0,
        }
    }

    /// Create a maximization objective with zero costs.
    pub fn maximize(num_vars: usize) -> Self {
        Self {
            sense: OptimizationSense::Maximize,
            coefficients: vec![0.0; num_vars],
            constant: 0.0,
        }
    }

    /// Effective cost vector — for maximization, this is negated so the
    /// internal solver always minimizes.
    pub fn effective_costs(&self) -> Vec<f64> {
        match self.sense {
            OptimizationSense::Minimize => self.coefficients.clone(),
            OptimizationSense::Maximize => self.coefficients.iter().map(|c| -c).collect(),
        }
    }

    /// Returns true if this is a maximization objective.
    pub fn is_maximize(&self) -> bool {
        self.sense == OptimizationSense::Maximize
    }
}

// ---------------------------------------------------------------------------
// Sparse Row Entry (used when building the constraint matrix)
// ---------------------------------------------------------------------------

/// A single (column, coefficient) entry in a sparse matrix row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SparseEntry {
    pub col: usize,
    pub value: f64,
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

/// The complete optimization model: variables, constraints, objective.
///
/// The model uses a **triplet representation** for incremental construction
/// (row, col, value) which is converted to CSC/CSR when passed to the solver.
#[derive(Debug, Clone)]
pub struct Model {
    /// Variables.
    pub variables: Vec<Variable>,
    /// Constraints.
    pub constraints: Vec<Constraint>,
    /// Objective function.
    pub objective: Objective,
    /// Sparse constraint matrix in triplet form: (row, col, value).
    /// These are accumulated during model building and converted to CSC for solving.
    pub triplets: Vec<(usize, usize, f64)>,
    /// Quadratic objective matrix Q in triplet form: (row, col, value) for ½ x^T Q x.
    pub quadratic_triplets: Vec<(usize, usize, f64)>,
}

impl Model {
    /// Create an empty model.
    pub fn new(sense: OptimizationSense) -> Self {
        Self {
            variables: Vec::new(),
            constraints: Vec::new(),
            objective: match sense {
                OptimizationSense::Minimize => Objective::minimize(0),
                OptimizationSense::Maximize => Objective::maximize(0),
            },
            triplets: Vec::new(),
            quadratic_triplets: Vec::new(),
        }
    }

    /// Add a variable and return its index.
    pub fn add_variable(&mut self, var: Variable) -> usize {
        let idx = self.variables.len();
        self.variables.push(var);
        // Extend objective coefficients (initialized to 0.0)
        self.objective.coefficients.push(0.0);
        idx
    }

    /// Add multiple variables at once, returning their indices.
    pub fn add_variables(&mut self, vars: Vec<Variable>) -> Vec<usize> {
        vars.into_iter().map(|v| self.add_variable(v)).collect()
    }

    /// Add a constraint and return its index.
    pub fn add_constraint(&mut self, mut con: Constraint) -> usize {
        let idx = self.constraints.len();
        con.row_index = Some(idx);
        self.constraints.push(con);
        idx
    }

    /// Set the coefficient A[row, col] = value.
    ///
    /// This appends a triplet entry. For bulk construction, prefer
    /// `add_triplets` or build from CSR/CSC directly.
    pub fn set_coefficient(&mut self, row: usize, col: usize, value: f64) {
        if value.abs() > 1e-15 {
            self.triplets.push((row, col, value));
        }
    }

    /// Set quadratic objective coefficient Q[row, col] = value for ½ x^T Q x.
    pub fn set_quadratic_coeff(&mut self, row: usize, col: usize, value: f64) {
        if value.abs() > 1e-15 {
            self.quadratic_triplets.push((row, col, value));
        }
    }

    /// Add multiple triplet entries at once.
    pub fn add_triplets(&mut self, entries: &[(usize, usize, f64)]) {
        for &(row, col, val) in entries {
            self.set_coefficient(row, col, val);
        }
    }

    /// Set the objective coefficient for variable `j`.
    pub fn set_objective_coeff(&mut self, j: usize, coeff: f64) {
        self.objective.coefficients[j] = coeff;
    }

    /// Set the optimization sense.
    pub fn set_sense(&mut self, sense: OptimizationSense) {
        self.objective.sense = sense;
    }

    /// Number of variables.
    pub fn num_vars(&self) -> usize {
        self.variables.len()
    }

    /// Number of constraints.
    pub fn num_constraints(&self) -> usize {
        self.constraints.len()
    }

    /// Number of non-zero entries in the constraint matrix.
    pub fn num_nonzeros(&self) -> usize {
        self.triplets.len()
    }

    /// Number of quadratic terms in the objective.
    pub fn num_quadratic_nonzeros(&self) -> usize {
        self.quadratic_triplets.len()
    }

    /// Number of integer variables.
    pub fn num_integer_vars(&self) -> usize {
        self.variables.iter().filter(|v| v.is_integer()).count()
    }

    /// Number of binary variables.
    pub fn num_binary_vars(&self) -> usize {
        self.variables.iter().filter(|v| v.is_binary()).count()
    }

    /// Returns true if the model contains any integer variables.
    pub fn is_mip(&self) -> bool {
        self.num_integer_vars() > 0
    }

    /// Returns true if the model contains any quadratic terms.
    pub fn is_qp(&self) -> bool {
        !self.quadratic_triplets.is_empty()
    }

    /// Validate the model for common errors.
    pub fn validate(&self) -> SolverResult<()> {
        if self.num_vars() == 0 {
            return Err(SolverError::EmptyModel);
        }
        if self.num_constraints() == 0 && self.num_vars() > 0 {
            // Allow unconstrained problems (may be unbounded)
        }
        for (i, var) in self.variables.iter().enumerate() {
            if var.lower > var.upper {
                return Err(SolverError::InvalidModel(format!(
                    "Variable {} ({}) has lower bound {} > upper bound {}",
                    i, var.name, var.lower, var.upper
                )));
            }
        }
        for (i, con) in self.constraints.iter().enumerate() {
            if con.rhs.is_nan() {
                return Err(SolverError::InvalidModel(format!(
                    "Constraint {} ({}) has NaN RHS",
                    i, con.name
                )));
            }
        }
        Ok(())
    }

    /// Get variable bounds as a compact slice.
    pub fn variable_bounds(&self) -> Vec<VariableBounds> {
        self.variables
            .iter()
            .map(|v| VariableBounds { lower: v.lower, upper: v.upper })
            .collect()
    }

    /// Get right-hand side as a vector.
    pub fn rhs_vector(&self) -> Vec<f64> {
        self.constraints.iter().map(|c| c.rhs).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_variable_creation() {
        let v = Variable::continuous("x1").with_bounds(-1.0, 5.0);
        assert_eq!(v.name, "x1");
        assert_eq!(v.lower, -1.0);
        assert_eq!(v.upper, 5.0);
        assert!(!v.is_integer());
        assert!(!v.is_binary());
        assert!(!v.is_fixed());
    }

    #[test]
    fn test_binary_variable() {
        let v = Variable::binary("y1");
        assert!(v.is_binary());
        assert!(v.is_integer());
        assert_eq!(v.lower, 0.0);
        assert_eq!(v.upper, 1.0);
    }

    #[test]
    fn test_model_basics() {
        let mut m = Model::new(OptimizationSense::Minimize);
        m.add_variable(Variable::continuous("x1"));
        m.add_variable(Variable::continuous("x2"));
        m.add_constraint(Constraint::less_equal("c1", 10.0));
        assert_eq!(m.num_vars(), 2);
        assert_eq!(m.num_constraints(), 1);
        assert!(!m.is_mip());
    }

    #[test]
    fn test_validate_bounds() {
        let mut m = Model::new(OptimizationSense::Minimize);
        m.add_variable(Variable::continuous("x1").with_bounds(5.0, 2.0));
        assert!(m.validate().is_err());
    }
}
