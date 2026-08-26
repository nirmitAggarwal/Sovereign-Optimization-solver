//! Solution validation and verification.
//!
//! Provides independent verification of solver results:
//! - Primal feasibility (bounds and constraints)
//! - Integrality constraints
//! - Objective function value verification
//! - Detailed constraint violation reporting

use crate::model::Model;
use crate::status::{SolutionStatus, SolverSolution};

/// Summary report of solution validation.
#[derive(Debug, Clone)]
pub struct ValidationReport {
    /// Overall validity verdict.
    pub is_valid: bool,
    /// Maximum constraint violation.
    pub max_constraint_violation: f64,
    /// Name and row index of the constraint with maximum violation.
    pub worst_constraint: Option<(usize, String, f64)>,
    /// Maximum variable bound violation.
    pub max_bound_violation: f64,
    /// Name and column index of the variable with maximum bound violation.
    pub worst_bound_variable: Option<(usize, String, f64)>,
    /// Maximum integrality violation for integer/binary variables.
    pub max_integrality_violation: f64,
    /// Name and column index of the variable with maximum integrality violation.
    pub worst_integer_variable: Option<(usize, String, f64)>,
    /// Recomputed objective value from original model.
    pub recomputed_objective: f64,
    /// Absolute difference between reported and recomputed objective.
    pub objective_discrepancy: f64,
    /// Number of violated constraints (above tolerance).
    pub num_violated_constraints: usize,
    /// Number of violated bounds (above tolerance).
    pub num_violated_bounds: usize,
    /// Number of violated integer requirements (above tolerance).
    pub num_violated_integrality: usize,
}

impl ValidationReport {
    /// Pretty-print the validation report.
    pub fn display_summary(&self) -> String {
        let mut out = String::new();
        out.push_str("================ Solution Validation Report ================\n");
        out.push_str(&format!("  Overall Valid:          {}\n", if self.is_valid { "YES" } else { "NO" }));
        out.push_str(&format!("  Max Constraint Viol:    {:.2e}\n", self.max_constraint_violation));
        if let Some((idx, ref name, val)) = self.worst_constraint {
            out.push_str(&format!("    Worst Constraint:     Row {} ({}) viol={:.2e}\n", idx, name, val));
        }
        out.push_str(&format!("  Max Bound Viol:         {:.2e}\n", self.max_bound_violation));
        if let Some((idx, ref name, val)) = self.worst_bound_variable {
            out.push_str(&format!("    Worst Bound Var:      Col {} ({}) viol={:.2e}\n", idx, name, val));
        }
        out.push_str(&format!("  Max Integrality Viol:   {:.2e}\n", self.max_integrality_violation));
        if let Some((idx, ref name, val)) = self.worst_integer_variable {
            out.push_str(&format!("    Worst Integer Var:    Col {} ({}) viol={:.2e}\n", idx, name, val));
        }
        out.push_str(&format!("  Recomputed Objective:   {:.6}\n", self.recomputed_objective));
        out.push_str(&format!("  Objective Discrepancy:  {:.2e}\n", self.objective_discrepancy));
        out.push_str("============================================================\n");
        out
    }
}

/// Solution validator.
pub struct SolutionValidator {
    pub feastol: f64,
    pub inttol: f64,
    pub objtol: f64,
}

impl Default for SolutionValidator {
    fn default() -> Self {
        Self {
            feastol: 1e-5,
            inttol: 1e-5,
            objtol: 1e-4,
        }
    }
}

impl SolutionValidator {
    /// Create a new validator with custom tolerances.
    pub fn new(feastol: f64, inttol: f64, objtol: f64) -> Self {
        Self { feastol, inttol, objtol }
    }

    /// Validate a solver solution against a model.
    pub fn validate(&self, model: &Model, solution: &SolverSolution) -> ValidationReport {
        if solution.status != SolutionStatus::Optimal && solution.status != SolutionStatus::Feasible {
            return ValidationReport {
                is_valid: true,
                max_constraint_violation: 0.0,
                worst_constraint: None,
                max_bound_violation: 0.0,
                worst_bound_variable: None,
                max_integrality_violation: 0.0,
                worst_integer_variable: None,
                recomputed_objective: solution.objective_value,
                objective_discrepancy: 0.0,
                num_violated_constraints: 0,
                num_violated_bounds: 0,
                num_violated_integrality: 0,
            };
        }

        let _n = model.num_vars();
        let m = model.num_constraints();
        let x = &solution.variable_values;

        // 1. Variable Bound Violations
        let mut max_bound_violation = 0.0f64;
        let mut worst_bound_var = None;
        let mut num_violated_bounds = 0;

        for (j, var) in model.variables.iter().enumerate() {
            let xj = if j < x.len() { x[j] } else { 0.0 };
            let mut viol = 0.0f64;
            if xj < var.lower - self.feastol {
                viol = var.lower - xj;
            } else if xj > var.upper + self.feastol {
                viol = xj - var.upper;
            }

            if viol > 0.0 {
                num_violated_bounds += 1;
                if viol > max_bound_violation {
                    max_bound_violation = viol;
                    worst_bound_var = Some((j, var.name.clone(), viol));
                }
            }
        }

        // 2. Constraint Violations
        let mut row_activities = vec![0.0f64; m];
        for &(r, c, val) in &model.triplets {
            if r < m && c < x.len() {
                row_activities[r] += val * x[c];
            }
        }

        let mut max_constraint_violation = 0.0f64;
        let mut worst_con = None;
        let mut num_violated_constraints = 0;

        for (i, con) in model.constraints.iter().enumerate() {
            let act = row_activities[i];
            let viol = match con.sense {
                crate::model::ConstraintSense::LessEqual => (act - con.rhs).max(0.0),
                crate::model::ConstraintSense::GreaterEqual => (con.rhs - act).max(0.0),
                crate::model::ConstraintSense::Equal => (act - con.rhs).abs(),
            };

            if viol > self.feastol {
                num_violated_constraints += 1;
                if viol > max_constraint_violation {
                    max_constraint_violation = viol;
                    worst_con = Some((i, con.name.clone(), viol));
                }
            }
        }

        // 3. Integrality Violations
        let mut max_integrality_violation = 0.0f64;
        let mut worst_int_var = None;
        let mut num_violated_integrality = 0;

        for (j, var) in model.variables.iter().enumerate() {
            if var.is_integer() && j < x.len() {
                let val = x[j];
                let rounded = val.round();
                let viol = (val - rounded).abs();
                if viol > self.inttol {
                    num_violated_integrality += 1;
                    if viol > max_integrality_violation {
                        max_integrality_violation = viol;
                        worst_int_var = Some((j, var.name.clone(), viol));
                    }
                }
            }
        }

        // 4. Recompute Objective Value
        let mut recomputed_obj = model.objective.constant;
        for (j, &c_j) in model.objective.coefficients.iter().enumerate() {
            if j < x.len() {
                recomputed_obj += c_j * x[j];
            }
        }

        // Add quadratic terms: ½ x^T Q x
        for &(r, c, val) in &model.quadratic_triplets {
            if r < x.len() && c < x.len() {
                if r == c {
                    recomputed_obj += 0.5 * val * x[r] * x[c];
                } else {
                    recomputed_obj += 0.5 * val * x[r] * x[c];
                }
            }
        }

        let obj_diff = (solution.objective_value - recomputed_obj).abs();
        let is_valid = max_constraint_violation <= self.feastol
            && max_bound_violation <= self.feastol
            && max_integrality_violation <= self.inttol
            && (obj_diff <= self.objtol || !solution.objective_value.is_finite());

        ValidationReport {
            is_valid,
            max_constraint_violation,
            worst_constraint: worst_con,
            max_bound_violation,
            worst_bound_variable: worst_bound_var,
            max_integrality_violation,
            worst_integer_variable: worst_int_var,
            recomputed_objective: recomputed_obj,
            objective_discrepancy: obj_diff,
            num_violated_constraints,
            num_violated_bounds,
            num_violated_integrality,
        }
    }
}
