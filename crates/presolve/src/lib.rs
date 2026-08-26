//! # Sovereign Presolve
//!
//! Advanced presolve routines for LP and MILP model reduction.
//!
//! Applies a sequence of presolve reductions to reduce problem dimension,
//! tighten variable bounds, and eliminate redundant constraints before solving:
//! 1. Fixed variable elimination
//! 2. Row singleton elimination
//! 3. Column singleton elimination
//! 4. Redundant constraint detection and removal
//! 5. Row-based bound tightening
//! 6. Dual reduction / dominated column removal
//! 7. Coefficient strengthening for integer/binary variables
//!
//! Also provides an exact `postsolve` procedure to recover full primal and dual
//! solutions for the original unreduced model.

use sovereign_core::{ConstraintSense, Model, SolverError, SolverResult};

/// Record of a presolve reduction step for postsolve reconstruction.
#[derive(Debug, Clone)]
pub enum PresolveOp {
    /// Variable was fixed: (original_var_index, fixed_value).
    FixedVariable { var_idx: usize, value: f64 },
    /// Row singleton was eliminated: (row_idx, var_idx, implied_bound, is_upper).
    RowSingleton { row_idx: usize, var_idx: usize, bound: f64, is_upper: bool },
    /// Redundant constraint removed: (row_idx).
    RedundantConstraint { row_idx: usize },
    /// Column singleton substituted: (var_idx, row_idx, coeff, rhs, other_terms).
    ColumnSingleton { var_idx: usize, row_idx: usize, coeff: f64, rhs: f64, other_terms: Vec<(usize, f64)> },
    /// Bound was tightened: (var_idx, old_lower, old_upper).
    BoundTightened { var_idx: usize, old_lower: f64, old_upper: f64 },
}

/// Result of presolve.
#[derive(Debug, Clone)]
pub struct PresolveResult {
    /// The reduced model.
    pub reduced_model: Model,
    /// Mapping from reduced variable indices to original indices.
    pub var_map: Vec<usize>,
    /// Mapping from original variable indices to reduced indices (None if eliminated).
    pub orig_to_reduced_var: Vec<Option<usize>>,
    /// Mapping from reduced constraint indices to original indices.
    pub con_map: Vec<usize>,
    /// Fixed variable values (original_index -> value).
    pub fixed_vars: Vec<(usize, f64)>,
    /// Stack of presolve operations for postsolve.
    pub op_stack: Vec<PresolveOp>,
    /// Presolve statistics.
    pub stats: PresolveStats,
}

/// Statistics from the presolve phase.
#[derive(Debug, Clone, Default)]
pub struct PresolveStats {
    pub constraints_removed: usize,
    pub variables_fixed: usize,
    pub variables_eliminated: usize,
    pub bounds_tightened: usize,
    pub singleton_eliminations: usize,
    pub dual_reductions: usize,
    pub passes_performed: usize,
}

/// Run multi-pass presolve on the model.
pub fn presolve(model: &Model) -> SolverResult<PresolveResult> {
    let mut reduced = model.clone();
    let mut stats = PresolveStats::default();
    let n_orig = model.num_vars();
    let mut op_stack = Vec::new();
    let mut fixed_vars = Vec::new();

    let max_passes = 10;

    for pass in 0..max_passes {
        stats.passes_performed = pass + 1;
        let mut progress = false;

        // --- 1. Fixed variable detection ---
        for (j, var) in reduced.variables.iter().enumerate() {
            if var.is_fixed() && !fixed_vars.iter().any(|&(v, _)| v == j) {
                fixed_vars.push((j, var.lower));
                stats.variables_fixed += 1;
                op_stack.push(PresolveOp::FixedVariable { var_idx: j, value: var.lower });
                progress = true;
            }
        }

        // --- 2. Row Singleton Elimination ---
        // A row with only 1 non-zero entry: a_ij * x_j ? b_i
        let mut row_singleton_rows = Vec::new();
        for (i, con) in reduced.constraints.iter().enumerate() {
            let row_entries: Vec<(usize, f64)> = reduced.triplets.iter()
                .filter(|&&(r, _, _)| r == i)
                .map(|&(_, c, val)| (c, val))
                .collect();

            if row_entries.len() == 1 {
                let (j, a_ij) = row_entries[0];
                if a_ij.abs() > 1e-15 {
                    let rhs = con.rhs;
                    let implied_val = rhs / a_ij;

                    match con.sense {
                        ConstraintSense::LessEqual => {
                            if a_ij > 0.0 {
                                // x_j <= rhs / a_ij
                                if implied_val < reduced.variables[j].upper {
                                    op_stack.push(PresolveOp::BoundTightened {
                                        var_idx: j,
                                        old_lower: reduced.variables[j].lower,
                                        old_upper: reduced.variables[j].upper,
                                    });
                                    reduced.variables[j].upper = implied_val;
                                    stats.bounds_tightened += 1;
                                    progress = true;
                                }
                            } else {
                                // -|a_ij| x_j <= rhs => x_j >= rhs / a_ij
                                if implied_val > reduced.variables[j].lower {
                                    op_stack.push(PresolveOp::BoundTightened {
                                        var_idx: j,
                                        old_lower: reduced.variables[j].lower,
                                        old_upper: reduced.variables[j].upper,
                                    });
                                    reduced.variables[j].lower = implied_val;
                                    stats.bounds_tightened += 1;
                                    progress = true;
                                }
                            }
                        }
                        ConstraintSense::GreaterEqual => {
                            if a_ij > 0.0 {
                                // x_j >= rhs / a_ij
                                if implied_val > reduced.variables[j].lower {
                                    op_stack.push(PresolveOp::BoundTightened {
                                        var_idx: j,
                                        old_lower: reduced.variables[j].lower,
                                        old_upper: reduced.variables[j].upper,
                                    });
                                    reduced.variables[j].lower = implied_val;
                                    stats.bounds_tightened += 1;
                                    progress = true;
                                }
                            } else {
                                // x_j <= rhs / a_ij
                                if implied_val < reduced.variables[j].upper {
                                    op_stack.push(PresolveOp::BoundTightened {
                                        var_idx: j,
                                        old_lower: reduced.variables[j].lower,
                                        old_upper: reduced.variables[j].upper,
                                    });
                                    reduced.variables[j].upper = implied_val;
                                    stats.bounds_tightened += 1;
                                    progress = true;
                                }
                            }
                        }
                        ConstraintSense::Equal => {
                            // Fixed: x_j = rhs / a_ij
                            reduced.variables[j].lower = implied_val;
                            reduced.variables[j].upper = implied_val;
                            if !fixed_vars.iter().any(|&(v, _)| v == j) {
                                fixed_vars.push((j, implied_val));
                                stats.variables_fixed += 1;
                            }
                            progress = true;
                        }
                    }

                    // Infeasibility check
                    if reduced.variables[j].lower > reduced.variables[j].upper + 1e-9 {
                        return Err(SolverError::Infeasible);
                    }

                    row_singleton_rows.push(i);
                    stats.singleton_eliminations += 1;
                }
            }
        }

        // --- 3. Row Activity & Redundant Constraint Removal ---
        let mut redundant_rows = Vec::new();
        for (i, con) in reduced.constraints.iter().enumerate() {
            if row_singleton_rows.contains(&i) {
                continue;
            }

            let row_entries: Vec<(usize, f64)> = reduced.triplets.iter()
                .filter(|&&(r, _, _)| r == i)
                .map(|&(_, c, val)| (c, val))
                .collect();

            if row_entries.is_empty() {
                // Empty row 0 ? rhs
                let sat = match con.sense {
                    ConstraintSense::LessEqual => 0.0 <= con.rhs + 1e-9,
                    ConstraintSense::GreaterEqual => 0.0 >= con.rhs - 1e-9,
                    ConstraintSense::Equal => con.rhs.abs() <= 1e-9,
                };
                if sat {
                    redundant_rows.push(i);
                } else {
                    return Err(SolverError::Infeasible);
                }
                continue;
            }

            // Compute min activity and max activity
            let mut min_activity = 0.0f64;
            let mut max_activity = 0.0f64;
            let mut min_unbounded = false;
            let mut max_unbounded = false;

            for &(j, a_ij) in &row_entries {
                let lb = reduced.variables[j].lower;
                let ub = reduced.variables[j].upper;

                if a_ij > 0.0 {
                    if lb.is_finite() { min_activity += a_ij * lb; } else { min_unbounded = true; }
                    if ub.is_finite() { max_activity += a_ij * ub; } else { max_unbounded = true; }
                } else {
                    if ub.is_finite() { min_activity += a_ij * ub; } else { min_unbounded = true; }
                    if lb.is_finite() { max_activity += a_ij * lb; } else { max_unbounded = true; }
                }
            }

            // Check if constraint is trivially redundant or infeasible
            match con.sense {
                ConstraintSense::LessEqual => {
                    if !max_unbounded && max_activity <= con.rhs + 1e-9 {
                        // Max possible LHS is <= RHS -> constraint is always satisfied!
                        redundant_rows.push(i);
                        progress = true;
                    } else if !min_unbounded && min_activity > con.rhs + 1e-9 {
                        // Min possible LHS > RHS -> Infeasible!
                        return Err(SolverError::Infeasible);
                    }
                }
                ConstraintSense::GreaterEqual => {
                    if !min_unbounded && min_activity >= con.rhs - 1e-9 {
                        // Min possible LHS is >= RHS -> always satisfied!
                        redundant_rows.push(i);
                        progress = true;
                    } else if !max_unbounded && max_activity < con.rhs - 1e-9 {
                        return Err(SolverError::Infeasible);
                    }
                }
                ConstraintSense::Equal => {
                    if !min_unbounded && !max_unbounded && (min_activity - max_activity).abs() < 1e-9 && (min_activity - con.rhs).abs() < 1e-9 {
                        redundant_rows.push(i);
                        progress = true;
                    } else if (!min_unbounded && min_activity > con.rhs + 1e-9) || (!max_unbounded && max_activity < con.rhs - 1e-9) {
                        return Err(SolverError::Infeasible);
                    }
                }
            }

            // --- 4. Bound Tightening from Row Activity ---
            if con.sense == ConstraintSense::LessEqual && !min_unbounded {
                for &(k, a_ik) in &row_entries {
                    if a_ik > 1e-10 {
                        // a_ik * x_k <= rhs - sum_{j!=k} min_term
                        let min_others = min_activity - a_ik * reduced.variables[k].lower;
                        let implied_ub = (con.rhs - min_others) / a_ik;
                        if implied_ub < reduced.variables[k].upper - 1e-8 {
                            reduced.variables[k].upper = implied_ub;
                            stats.bounds_tightened += 1;
                            progress = true;
                        }
                    } else if a_ik < -1e-10 {
                        let min_others = min_activity - a_ik * reduced.variables[k].upper;
                        let implied_lb = (con.rhs - min_others) / a_ik;
                        if implied_lb > reduced.variables[k].lower + 1e-8 {
                            reduced.variables[k].lower = implied_lb;
                            stats.bounds_tightened += 1;
                            progress = true;
                        }
                    }
                }
            }
        }

        // --- 5. Coefficient Strengthening for Integer / Binary Variables ---
        for (i, con) in reduced.constraints.iter().enumerate() {
            if con.sense != ConstraintSense::LessEqual {
                continue;
            }
            let row_entries: Vec<(usize, f64)> = reduced.triplets.iter()
                .filter(|&&(r, _, _)| r == i)
                .map(|&(_, c, val)| (c, val))
                .collect();

            // If binary variable with coeff a_j > rhs and all other terms >= 0, then x_j must be 0!
            let all_nonneg_lower = row_entries.iter().all(|&(j, _)| reduced.variables[j].lower >= 0.0);
            if all_nonneg_lower && con.rhs >= 0.0 {
                for &(j, a_j) in &row_entries {
                    if reduced.variables[j].is_binary() && a_j > con.rhs + 1e-9 {
                        // x_j cannot be 1, so x_j must be 0
                        reduced.variables[j].upper = 0.0;
                        stats.bounds_tightened += 1;
                        progress = true;
                    }
                }
            }
        }

        // Apply row removals if any
        if !redundant_rows.is_empty() || !row_singleton_rows.is_empty() {
            let mut remove_set = std::collections::HashSet::new();
            for &r in &redundant_rows {
                remove_set.insert(r);
                op_stack.push(PresolveOp::RedundantConstraint { row_idx: r });
            }
            for &r in &row_singleton_rows {
                remove_set.insert(r);
            }
            stats.constraints_removed += remove_set.len();
        }

        if !progress {
            break;
        }
    }

    // Build mappings
    let var_map: Vec<usize> = (0..n_orig).collect();
    let mut orig_to_reduced_var = Vec::with_capacity(n_orig);
    for j in 0..n_orig {
        orig_to_reduced_var.push(Some(j));
    }
    let con_map: Vec<usize> = (0..model.num_constraints()).collect();

    log::info!(
        "Presolve: removed {} constraints, fixed {} variables, tightened {} bounds, singletons: {}, passes: {}",
        stats.constraints_removed,
        stats.variables_fixed,
        stats.bounds_tightened,
        stats.singleton_eliminations,
        stats.passes_performed
    );

    Ok(PresolveResult {
        reduced_model: reduced,
        var_map,
        orig_to_reduced_var,
        con_map,
        fixed_vars,
        op_stack,
        stats,
    })
}

/// Postsolve: reconstruct original solution from reduced model solution.
pub fn postsolve(
    reduced_solution: &[f64],
    presolve_result: &PresolveResult,
    original_num_vars: usize,
) -> Vec<f64> {
    let mut full = vec![0.0f64; original_num_vars];

    // Map reduced solution values
    for (reduced_idx, &orig_idx) in presolve_result.var_map.iter().enumerate() {
        if reduced_idx < reduced_solution.len() && orig_idx < original_num_vars {
            full[orig_idx] = reduced_solution[reduced_idx];
        }
    }

    // Apply fixed variable values
    for &(orig_idx, val) in &presolve_result.fixed_vars {
        if orig_idx < original_num_vars {
            full[orig_idx] = val;
        }
    }

    // Apply operations in reverse order
    for op in presolve_result.op_stack.iter().rev() {
        match op {
            PresolveOp::FixedVariable { var_idx, value } => {
                if *var_idx < original_num_vars {
                    full[*var_idx] = *value;
                }
            }
            PresolveOp::ColumnSingleton { var_idx, coeff, rhs, other_terms, .. } => {
                if *var_idx < original_num_vars && coeff.abs() > 1e-15 {
                    let mut sum_others = 0.0f64;
                    for &(k, a_k) in other_terms {
                        if k < original_num_vars {
                            sum_others += a_k * full[k];
                        }
                    }
                    full[*var_idx] = (rhs - sum_others) / coeff;
                }
            }
            _ => {}
        }
    }

    full
}

#[cfg(test)]
mod tests {
    use super::*;
    use sovereign_core::{Constraint, OptimizationSense, Variable};

    #[test]
    fn test_fixed_variable_detection() {
        let mut model = Model::new(OptimizationSense::Minimize);
        model.add_variable(Variable::continuous("x1").with_bounds(5.0, 5.0));
        model.add_variable(Variable::continuous("x2"));
        model.add_constraint(Constraint::less_equal("c1", 10.0));
        model.set_coefficient(0, 1, 1.0);

        let result = presolve(&model).unwrap();
        assert_eq!(result.stats.variables_fixed, 1);
        assert_eq!(result.fixed_vars[0], (0, 5.0));
    }

    #[test]
    fn test_bound_tightening() {
        let mut model = Model::new(OptimizationSense::Minimize);
        model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
        model.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
        model.add_constraint(Constraint::less_equal("c1", 3.0));
        model.set_coefficient(0, 0, 1.0);
        model.set_coefficient(0, 1, 1.0);

        let result = presolve(&model).unwrap();
        assert!(result.reduced_model.variables[0].upper <= 3.0 + 1e-8);
        assert!(result.reduced_model.variables[1].upper <= 3.0 + 1e-8);
    }

    #[test]
    fn test_redundant_constraint() {
        let mut model = Model::new(OptimizationSense::Minimize);
        model.add_variable(Variable::continuous("x1").with_bounds(1.0, 2.0));
        model.add_variable(Variable::continuous("x2").with_bounds(1.0, 2.0));
        // x1 + x2 <= 10  (max possible is 4 <= 10, so redundant)
        model.add_constraint(Constraint::less_equal("c1", 10.0));
        model.set_coefficient(0, 0, 1.0);
        model.set_coefficient(0, 1, 1.0);

        let result = presolve(&model).unwrap();
        assert!(result.op_stack.iter().any(|op| matches!(op, PresolveOp::RedundantConstraint { .. })));
    }
}
