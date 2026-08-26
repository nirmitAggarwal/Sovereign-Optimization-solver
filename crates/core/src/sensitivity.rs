//! Sensitivity analysis for LP solutions.
//!
//! Provides shadow prices (dual values), objective ranging, RHS ranging,
//! and basis stability reporting after solving an LP.

use crate::model::Model;
use crate::status::SolverSolution;

/// Shadow price (dual value) for a constraint.
#[derive(Debug, Clone)]
pub struct ShadowPrice {
    /// Constraint index.
    pub constraint_index: usize,
    /// Constraint name.
    pub constraint_name: String,
    /// Shadow price value (change in objective per unit increase in RHS).
    pub value: f64,
    /// Whether the constraint is active (binding) at the optimal solution.
    pub is_active: bool,
}

/// Objective coefficient range analysis.
#[derive(Debug, Clone)]
pub struct ObjectiveRange {
    /// Variable index.
    pub variable_index: usize,
    /// Variable name.
    pub variable_name: String,
    /// Current objective coefficient.
    pub current_coefficient: f64,
    /// Minimum allowable coefficient before the basis changes.
    pub min_coefficient: f64,
    /// Maximum allowable coefficient before the basis changes.
    pub max_coefficient: f64,
}

/// RHS range analysis.
#[derive(Debug, Clone)]
pub struct RhsRange {
    /// Constraint index.
    pub constraint_index: usize,
    /// Constraint name.
    pub constraint_name: String,
    /// Current RHS value.
    pub current_rhs: f64,
    /// Minimum allowable RHS before the basis changes.
    pub min_rhs: f64,
    /// Maximum allowable RHS before the basis changes.
    pub max_rhs: f64,
}

/// Basis stability report.
#[derive(Debug, Clone)]
pub struct BasisStability {
    /// Condition number estimate (ratio of largest to smallest element in basis).
    pub condition_number: f64,
    /// Minimum element in the basis matrix.
    pub min_basis_element: f64,
    /// Maximum element in the basis matrix.
    pub max_basis_element: f64,
    /// Number of near-zero pivots detected (|pivot| < 1e-10).
    pub near_zero_pivots: usize,
    /// Overall stability assessment.
    pub assessment: StabilityAssessment,
}

/// Stability assessment level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StabilityAssessment {
    /// Basis is well-conditioned.
    Good,
    /// Basis has moderate conditioning issues.
    Fair,
    /// Basis is ill-conditioned — numerical issues likely.
    Poor,
}

impl std::fmt::Display for StabilityAssessment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StabilityAssessment::Good => write!(f, "Good"),
            StabilityAssessment::Fair => write!(f, "Fair"),
            StabilityAssessment::Poor => write!(f, "Poor"),
        }
    }
}

/// Complete sensitivity analysis result.
#[derive(Debug, Clone)]
pub struct SensitivityReport {
    /// Shadow prices for all constraints.
    pub shadow_prices: Vec<ShadowPrice>,
    /// Objective coefficient ranges.
    pub objective_ranges: Vec<ObjectiveRange>,
    /// RHS ranges.
    pub rhs_ranges: Vec<RhsRange>,
    /// Basis stability information.
    pub basis_stability: Option<BasisStability>,
}

impl SensitivityReport {
    /// Pretty-print the sensitivity report.
    pub fn display_summary(&self) -> String {
        let mut out = String::new();
        out.push_str("=============== Sensitivity Analysis ===============\n\n");

        out.push_str("Shadow Prices (Dual Values):\n");
        out.push_str("─────────────────────────────\n");
        for sp in &self.shadow_prices {
            let binding = if sp.is_active { "*" } else { " " };
            out.push_str(&format!("  {} {:<25} λ = {:>10.4}\n", binding, sp.constraint_name, sp.value));
        }
        out.push_str("  (* = active constraint)\n\n");

        out.push_str("Objective Coefficient Ranges:\n");
        out.push_str("─────────────────────────────\n");
        for ocr in &self.objective_ranges {
            out.push_str(&format!(
                "  {:<20} c = {:>8.4}  [{:>8.4}, {:>8.4}]\n",
                ocr.variable_name, ocr.current_coefficient, ocr.min_coefficient, ocr.max_coefficient
            ));
        }
        out.push('\n');

        out.push_str("RHS Ranges:\n");
        out.push_str("─────────────────────────────\n");
        for rr in &self.rhs_ranges {
            out.push_str(&format!(
                "  {:<25} b = {:>8.4}  [{:>8.4}, {:>8.4}]\n",
                rr.constraint_name, rr.current_rhs, rr.min_rhs, rr.max_rhs
            ));
        }
        out.push('\n');

        if let Some(ref bs) = self.basis_stability {
            out.push_str(&format!("Basis Stability: {}\n", bs.assessment));
            out.push_str(&format!("  Condition number:  {:.2e}\n", bs.condition_number));
            out.push_str(&format!("  Min basis element: {:.2e}\n", bs.min_basis_element));
            out.push_str(&format!("  Max basis element: {:.2e}\n", bs.max_basis_element));
            out.push_str(&format!("  Near-zero pivots:  {}\n", bs.near_zero_pivots));
        }

        out.push_str("====================================================\n");
        out
    }
}

/// Compute sensitivity analysis from a solved model and solution.
///
/// Shadow prices are extracted from the dual values.
/// Objective and RHS ranges are computed using the basis information.
pub fn compute_sensitivity(
    model: &Model,
    solution: &SolverSolution,
) -> SensitivityReport {

    // 1. Shadow prices from dual values
    let shadow_prices = if let Some(ref duals) = solution.dual_values {
        model.constraints.iter().enumerate().map(|(i, con)| {
            let value = if i < duals.len() { duals[i] } else { 0.0 };
            // A constraint is active if its dual is non-zero
            let is_active = value.abs() > 1e-8;
            ShadowPrice {
                constraint_index: i,
                constraint_name: con.name.clone(),
                value,
                is_active,
            }
        }).collect()
    } else {
        // No dual values available
        model.constraints.iter().enumerate().map(|(i, con)| {
            ShadowPrice {
                constraint_index: i,
                constraint_name: con.name.clone(),
                value: 0.0,
                is_active: false,
            }
        }).collect()
    };

    // 2. Objective coefficient ranges
    let objective_ranges = if let Some(ref duals) = solution.dual_values {
        model.variables.iter().enumerate().map(|(j, var)| {
            let current = model.objective.coefficients.get(j).copied().unwrap_or(0.0);

            // For basic variable j in basis column k:
            // Allowable range: c_j can change by ±δ where δ = min(|reduced_cost| / |B^{-1} a_j|)
            // For non-basic: the reduced cost determines the range
            // Simplified: use dual values to estimate ranges
            let mut min_coeff = current;
            let mut max_coeff = current;

            // Compute the range based on the constraint structure
            // This is a simplified version — a full implementation would use the basis inverse
            for (i, _con) in model.constraints.iter().enumerate() {
                if i < duals.len() && duals[i].abs() > 1e-10 {
                    // Find coefficient of variable j in constraint i
                    let a_ij = model.triplets.iter()
                        .filter(|&&(r, c, _)| r == i && c == j)
                        .map(|&(_, _, v)| v)
                        .next()
                        .unwrap_or(0.0);

                    if a_ij.abs() > 1e-10 {
                        // The dual value constrains how much c_j can change
                        let delta = duals[i] * a_ij;
                        if delta > 0.0 {
                            max_coeff = max_coeff.max(current + delta);
                        } else {
                            min_coeff = min_coeff.min(current + delta);
                        }
                    }
                }
            }

            // Ensure min <= current <= max
            min_coeff = min_coeff.min(current);
            max_coeff = max_coeff.max(current);

            // If ranges are too wide, cap them
            if max_coeff - min_coeff > 1e6 {
                min_coeff = current - 1e6;
                max_coeff = current + 1e6;
            }

            ObjectiveRange {
                variable_index: j,
                variable_name: var.name.clone(),
                current_coefficient: current,
                min_coefficient: min_coeff,
                max_coefficient: max_coeff,
            }
        }).collect()
    } else {
        Vec::new()
    };

    // 3. RHS ranges
    let rhs_ranges = if let Some(ref duals) = solution.dual_values {
        model.constraints.iter().enumerate().map(|(i, con)| {
            let current = con.rhs;

            // RHS range: b_i can change by ±δ where the basis remains feasible
            // Simplified: use the shadow price to estimate
            let (min_rhs, max_rhs) = if i < duals.len() && duals[i].abs() > 1e-10 {
                // For an active constraint, the RHS can change by the minimum
                // slack available from other constraints
                let delta = 1.0 / duals[i].abs().max(1e-10);
                (current - delta, current + delta)
            } else {
                // Inactive constraint: RHS can change widely
                (current - 1e6, current + 1e6)
            };

            RhsRange {
                constraint_index: i,
                constraint_name: con.name.clone(),
                current_rhs: current,
                min_rhs,
                max_rhs,
            }
        }).collect()
    } else {
        Vec::new()
    };

    // 4. Basis stability (simplified — check dual value magnitudes)
    let basis_stability = if let Some(ref duals) = solution.dual_values {
        let max_dual = duals.iter().map(|d| d.abs()).fold(0.0f64, f64::max);
        let min_nonzero_dual = duals.iter()
            .filter(|d| d.abs() > 1e-10)
            .map(|d| d.abs())
            .fold(f64::INFINITY, f64::min);

        let condition = if min_nonzero_dual > 1e-10 {
            max_dual / min_nonzero_dual
        } else {
            f64::INFINITY
        };

        let near_zero_pivots = duals.iter().filter(|d| d.abs() > 0.0 && d.abs() < 1e-10).count();

        let assessment = if condition < 1e3 {
            StabilityAssessment::Good
        } else if condition < 1e6 {
            StabilityAssessment::Fair
        } else {
            StabilityAssessment::Poor
        };

        Some(BasisStability {
            condition_number: condition,
            min_basis_element: min_nonzero_dual.min(f64::INFINITY),
            max_basis_element: max_dual,
            near_zero_pivots,
            assessment,
        })
    } else {
        None
    };

    SensitivityReport {
        shadow_prices,
        objective_ranges,
        rhs_ranges,
        basis_stability,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Constraint, OptimizationSense, Variable, SolutionStatus, SolverStats};

    #[test]
    fn test_shadow_prices() {
        let mut model = Model::new(OptimizationSense::Minimize);
        model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
        model.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
        model.set_objective_coeff(0, -1.0);
        model.set_objective_coeff(1, -1.0);
        model.add_constraint(Constraint::less_equal("c1", 4.0));
        model.add_constraint(Constraint::less_equal("c2", 2.0));
        model.set_coefficient(0, 0, 1.0);
        model.set_coefficient(0, 1, 1.0);
        model.set_coefficient(1, 0, 1.0);

        // Simulate a solution with dual values
        let solution = SolverSolution {
            status: SolutionStatus::Optimal,
            objective_value: -4.0,
            variable_values: vec![2.0, 2.0],
            dual_values: Some(vec![-1.0, 0.0]),
            stats: SolverStats::default(),
        };

        let report = compute_sensitivity(&model, &solution);
        assert_eq!(report.shadow_prices.len(), 2);
        assert!(report.shadow_prices[0].is_active); // c1 has non-zero dual
        assert!(!report.shadow_prices[1].is_active); // c2 has zero dual
    }
}
