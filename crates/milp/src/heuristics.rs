//! Primal heuristics for Mixed-Integer Linear Programming.
//!
//! Implements fast heuristics to find feasible integer solutions early in B&B:
//! 1. Simple / Randomized Rounding
//! 2. Feasibility Pump
//! 3. RINS (Relaxation Induced Neighborhood Search)

use sovereign_core::{ConstraintSense, Model, SolutionStatus};
use sovereign_simplex::SimplexSolver;

/// Result of a primal heuristic.
#[derive(Debug, Clone)]
pub struct HeuristicResult {
    /// True if an integer-feasible solution was found.
    pub found: bool,
    /// The integer-feasible variable values.
    pub solution: Vec<f64>,
    /// Objective function value.
    pub objective: f64,
}

/// Simple rounding heuristic.
///
/// Rounds fractional integer variables to nearest integer and checks primal feasibility.
pub fn simple_rounding(model: &Model, lp_sol: &[f64]) -> Option<HeuristicResult> {
    let mut rounded = lp_sol.to_vec();

    for (j, var) in model.variables.iter().enumerate() {
        if var.is_integer() && j < rounded.len() {
            let val = rounded[j];
            let r = val.round();
            rounded[j] = r.clamp(var.lower, var.upper);
        }
    }

    if check_model_feasibility(model, &rounded, 1e-6) {
        let obj = compute_objective(model, &rounded);
        Some(HeuristicResult {
            found: true,
            solution: rounded,
            objective: obj,
        })
    } else {
        None
    }
}

/// Feasibility Pump heuristic.
///
/// Iteratively projects between LP-relaxed feasible points and rounded integer points
/// to drive integer infeasibility to zero.
pub fn feasibility_pump(model: &Model, initial_lp: &[f64], max_iters: usize) -> Option<HeuristicResult> {
    let n = model.num_vars();
    let mut x_lp = initial_lp.to_vec();

    for _ in 0..max_iters {
        // Step 1: Round integer variables to nearest integer
        let mut x_round = x_lp.clone();
        let mut all_integer = true;

        for (j, var) in model.variables.iter().enumerate() {
            if var.is_integer() && j < n {
                let r = x_lp[j].round().clamp(var.lower, var.upper);
                if (x_lp[j] - r).abs() > 1e-5 {
                    all_integer = false;
                }
                x_round[j] = r;
            }
        }

        // Check if rounded point is already feasible
        if check_model_feasibility(model, &x_round, 1e-5) {
            let obj = compute_objective(model, &x_round);
            return Some(HeuristicResult {
                found: true,
                solution: x_round,
                objective: obj,
            });
        }

        if all_integer {
            break;
        }

        // Step 2: Solve LP minimizing distance to x_round
        let mut pump_model = model.clone();
        let int_vars: Vec<(usize, bool, f64, f64)> = pump_model.variables.iter()
            .enumerate()
            .map(|(j, v)| (j, v.is_integer(), x_lp[j], x_round[j]))
            .collect();

        for (j, is_int, lp_val, rnd_val) in int_vars {
            if is_int {
                pump_model.set_objective_coeff(j, if lp_val < rnd_val { -1.0 } else { 1.0 });
            }
        }

        if let Ok(sol) = SimplexSolver::solve(&pump_model) {
            if matches!(sol.status, SolutionStatus::Optimal | SolutionStatus::Feasible) {
                x_lp = sol.variable_values;
            } else {
                break;
            }
        } else {
            break;
        }
    }

    None
}

/// RINS (Relaxation Induced Neighborhood Search) heuristic.
///
/// Compares the continuous LP relaxation solution with an existing integer incumbent.
/// Fixes variables that agree, and solves the sub-MIP on the remaining variables.
pub fn rins_heuristic(
    model: &Model,
    lp_sol: &[f64],
    incumbent: &[f64],
    fix_tol: f64,
) -> Option<HeuristicResult> {
    let mut sub_model = model.clone();

    let mut fixed_count = 0;
    for (j, var) in sub_model.variables.iter_mut().enumerate() {
        if var.is_integer() && j < lp_sol.len() && j < incumbent.len() {
            if (lp_sol[j] - incumbent[j]).abs() <= fix_tol {
                var.lower = incumbent[j];
                var.upper = incumbent[j];
                fixed_count += 1;
            }
        }
    }

    if fixed_count == 0 {
        return None;
    }

    // Solve sub-problem LP
    if let Ok(sol) = SimplexSolver::solve(&sub_model) {
        if matches!(sol.status, SolutionStatus::Optimal | SolutionStatus::Feasible) {
            let mut is_int = true;
            for (j, var) in model.variables.iter().enumerate() {
                if var.is_integer() && j < sol.variable_values.len() {
                    let val = sol.variable_values[j];
                    if (val - val.round()).abs() > 1e-5 {
                        is_int = false;
                        break;
                    }
                }
            }

            if is_int && check_model_feasibility(model, &sol.variable_values, 1e-5) {
                let obj = compute_objective(model, &sol.variable_values);
                return Some(HeuristicResult {
                    found: true,
                    solution: sol.variable_values,
                    objective: obj,
                });
            }
        }
    }

    None
}

fn check_model_feasibility(model: &Model, x: &[f64], tol: f64) -> bool {
    let n = model.num_vars();
    let m = model.num_constraints();

    // Check variable bounds
    for (j, var) in model.variables.iter().enumerate() {
        if j < x.len() {
            if var.lower.is_finite() && x[j] < var.lower - tol {
                return false;
            }
            if var.upper.is_finite() && x[j] > var.upper + tol {
                return false;
            }
        }
    }

    // Check constraint row activities
    let mut ax = vec![0.0f64; m];
    for &(r, c, val) in &model.triplets {
        if r < m && c < n && c < x.len() {
            ax[r] += val * x[c];
        }
    }

    for (i, con) in model.constraints.iter().enumerate() {
        let lhs = ax[i];
        let rhs = con.rhs;
        let satisfied = match con.sense {
            ConstraintSense::LessEqual => lhs <= rhs + tol,
            ConstraintSense::GreaterEqual => lhs >= rhs - tol,
            ConstraintSense::Equal => (lhs - rhs).abs() <= tol,
        };
        if !satisfied {
            return false;
        }
    }

    true
}

/// RLBFS (Relaxed Linear Best-First Search) heuristic.
///
/// Solves the LP relaxation, then tries to construct a feasible integer solution
/// by fixing variables one at a time at their LP values (rounded) and re-solving.
pub fn rlbfs_heuristic(model: &Model, max_vars_to_fix: usize) -> Option<HeuristicResult> {
    let mut current_model = model.clone();
    let mut fixed_values = vec![None; model.num_vars()];

    for _iteration in 0..max_vars_to_fix {
        // Solve current LP relaxation
        let sol = match SimplexSolver::solve(&current_model) {
            Ok(s) if matches!(s.status, SolutionStatus::Optimal | SolutionStatus::Feasible) => s,
            _ => break,
        };

        let x = &sol.variable_values;

        // Find the most fractional integer variable
        let mut best_var = None;
        let mut best_frac_dist = 0.0f64;
        for (j, var) in model.variables.iter().enumerate() {
            if var.is_integer() && j < x.len() && fixed_values[j].is_none() {
                let frac = x[j] - x[j].floor();
                let dist = frac.min(1.0 - frac);
                if dist > 1e-4 && dist > best_frac_dist {
                    best_frac_dist = dist;
                    best_var = Some(j);
                }
            }
        }

        let j = match best_var {
            Some(v) => v,
            None => {
                // All integer vars are fixed — check feasibility
                let mut full_x = x.to_vec();
                for (k, val) in fixed_values.iter().enumerate() {
                if let Some(v) = val {
                    full_x[k] = *v;
                }
                }
                if check_model_feasibility(model, &full_x, 1e-6) {
                    let obj = compute_objective(model, &full_x);
                    return Some(HeuristicResult { found: true, solution: full_x, objective: obj });
                }
                break;
            }
        };

        // Try rounding down first, then up
        let rounded_val = x[j].round().clamp(model.variables[j].lower, model.variables[j].upper);

        // Fix this variable
        fixed_values[j] = Some(rounded_val);
        current_model.variables[j].lower = rounded_val;
        current_model.variables[j].upper = rounded_val;
    }

    None
}

fn compute_objective(model: &Model, x: &[f64]) -> f64 {
    let mut obj = model.objective.constant;
    for (j, &c_j) in model.objective.coefficients.iter().enumerate() {
        if j < x.len() {
            obj += c_j * x[j];
        }
    }
    obj
}
