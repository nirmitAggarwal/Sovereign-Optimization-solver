//! Phase I of the two-phase revised simplex method.
//!
//! Converts general linear constraints into standard form with slack and artificial
//! variables, then finds a basic feasible solution (BFS) by minimizing artificials.
//!
//! When variable bounds cause the initial slack-based solution to be infeasible,
//! artificial variables are added for ALL rows to guarantee a feasible starting basis.
//! In Phase I, basic variables (artificials) are NOT bound-enforced in the ratio test
//! — they take whatever value the basis equations determine. Only nonbasic variables
//! respect their bounds.

use crate::pricing::{self, PricingResult};
use crate::revised_simplex::SimplexConfig;
use sovereign_core::{ConstraintSense, Model, SolverError, SolverResult};
use sovereign_linalg::dense::{self, DenseMatrix, LuFactorization};
use sovereign_sparse::{CscMatrix, TripletMatrix};

/// Standard LP formulation with slack and surplus variables.
#[derive(Debug, Clone)]
pub struct StandardLp {
    /// Number of original constraints (m).
    pub m: usize,
    /// Number of original structural variables (n).
    pub n_orig: usize,
    /// Total number of variables including slacks/surplus (N = n_orig + n_slacks).
    pub n_total: usize,
    /// Constraint matrix in standard equality form A_std * x = b.
    pub a_std: CscMatrix,
    /// Right-hand side vector (all entries >= 0).
    pub b: Vec<f64>,
    /// Objective cost vector for minimization (c_std).
    pub c_std: Vec<f64>,
    /// Variable lower bounds.
    pub lb: Vec<f64>,
    /// Variable upper bounds.
    pub ub: Vec<f64>,
    /// Initial feasible basis indices from Phase I.
    pub initial_basis: Vec<usize>,
}

/// Convert a Model to standard equality form and run Phase I to obtain an initial BFS.
pub fn run_phase_i(model: &Model, config: &SimplexConfig) -> SolverResult<StandardLp> {
    model.validate()?;
    let m = model.num_constraints();
    let n_orig = model.num_vars();

    if m == 0 {
        return Err(SolverError::EmptyModel);
    }

    // Step 1: Normalize RHS to be >= 0 and track row scaling
    let mut row_scales = vec![1.0f64; m];
    let mut adjusted_senses = Vec::with_capacity(m);
    let mut b_std = Vec::with_capacity(m);

    for (i, con) in model.constraints.iter().enumerate() {
        let mut rhs = con.rhs;
        let mut sense = con.sense;

        if rhs < -1e-12 {
            row_scales[i] = -1.0;
            rhs = -rhs;
            sense = match sense {
                ConstraintSense::LessEqual => ConstraintSense::GreaterEqual,
                ConstraintSense::GreaterEqual => ConstraintSense::LessEqual,
                ConstraintSense::Equal => ConstraintSense::Equal,
            };
        } else if rhs.abs() <= 1e-12 {
            rhs = 0.0;
        }

        adjusted_senses.push(sense);
        b_std.push(rhs);
    }

    // Step 2: Add slack/surplus columns for inequality constraints
    let mut slack_cols = Vec::new(); // (row_index, coefficient)
    let mut row_slack_idx = vec![None; m];

    for (i, &sense) in adjusted_senses.iter().enumerate() {
        match sense {
            ConstraintSense::LessEqual => {
                let slack_idx = n_orig + slack_cols.len();
                slack_cols.push((i, 1.0));
                row_slack_idx[i] = Some(slack_idx);
            }
            ConstraintSense::GreaterEqual => {
                let surplus_idx = n_orig + slack_cols.len();
                slack_cols.push((i, -1.0));
                row_slack_idx[i] = Some(surplus_idx);
            }
            ConstraintSense::Equal => {}
        }
    }

    let n_slacks = slack_cols.len();
    let n_std = n_orig + n_slacks;

    // Build standard form constraint matrix A_std (m x n_std)
    let mut std_triplets = TripletMatrix::new(m, n_std);

    for &(r, c, val) in &model.triplets {
        if r < m && c < n_orig {
            let scaled_val = val * row_scales[r];
            if scaled_val.abs() > 1e-15 {
                std_triplets.push(r, c, scaled_val);
            }
        }
    }

    for (offset, &(r, sign)) in slack_cols.iter().enumerate() {
        std_triplets.push(r, n_orig + offset, sign);
    }

    let a_std = std_triplets.to_csc(1e-15);

    // Bounds for standard form
    let mut lb_std = vec![0.0; n_std];
    let mut ub_std = vec![f64::INFINITY; n_std];

    for j in 0..n_orig {
        lb_std[j] = model.variables[j].lower;
        ub_std[j] = model.variables[j].upper;
    }
    for j in n_orig..n_std {
        lb_std[j] = 0.0;
        ub_std[j] = f64::INFINITY;
    }

    // Phase II cost vector
    let eff_costs = model.objective.effective_costs();
    let mut c_std = vec![0.0; n_std];
    for j in 0..n_orig {
        c_std[j] = eff_costs[j];
    }

    // Step 3: Determine which rows need artificial variables
    // A row needs an artificial if:
    //   - It's >= or = (no slack identity column available for basis)
    //   - The slack for a <= row would be infeasible due to variable bounds
    let mut needs_artificial = vec![false; m];

    for (i, &sense) in adjusted_senses.iter().enumerate() {
        match sense {
            ConstraintSense::GreaterEqual | ConstraintSense::Equal => {
                needs_artificial[i] = true;
            }
            ConstraintSense::LessEqual => {
                // Check if slack would be infeasible when nonbasic vars are at lower bounds
                let mut slack_val = b_std[i];
                for j in 0..n_orig {
                    let xj = lb_std[j];
                    if xj.abs() > 1e-15 {
                        let (start, end) = a_std.column_range(j);
                        for k in start..end {
                            if a_std.row_indices[k] == i {
                                slack_val -= a_std.values[k] * xj;
                            }
                        }
                    }
                }
                if slack_val < -1e-8 {
                    needs_artificial[i] = true;
                }
            }
        }
    }

    let num_art: usize = needs_artificial.iter().filter(|&&v| v).count();

    // If no artificials needed, slacks form a trivial feasible basis
    if num_art == 0 {
        let initial_basis: Vec<usize> = (0..m).map(|i| row_slack_idx[i].unwrap()).collect();
        return Ok(StandardLp {
            m,
            n_orig,
            n_total: n_std,
            a_std,
            b: b_std,
            c_std,
            lb: lb_std,
            ub: ub_std,
            initial_basis,
        });
    }

    // Step 4: Build Phase I LP with artificial variables
    let mut art_map = vec![None; m];
    let mut art_counter = 0;
    for i in 0..m {
        if needs_artificial[i] {
            art_map[i] = Some(n_std + art_counter);
            art_counter += 1;
        }
    }

    let n_phase1 = n_std + num_art;
    let mut p1_triplets = TripletMatrix::new(m, n_phase1);

    // Copy A_std entries
    for j in 0..n_std {
        let (start, end) = a_std.column_range(j);
        for k in start..end {
            p1_triplets.push(a_std.row_indices[k], j, a_std.values[k]);
        }
    }

    // Add artificial columns (identity in their row)
    let mut initial_basis = Vec::with_capacity(m);
    for i in 0..m {
        if let Some(art_col) = art_map[i] {
            p1_triplets.push(i, art_col, 1.0);
            initial_basis.push(art_col);
        } else {
            initial_basis.push(row_slack_idx[i].unwrap());
        }
    }

    let a_phase1 = p1_triplets.to_csc(1e-15);

    // Phase I objective: minimize sum of artificials
    let mut c_phase1 = vec![0.0; n_phase1];
    for art_col in n_std..n_phase1 {
        c_phase1[art_col] = 1.0;
    }

    let mut lb_phase1 = vec![0.0; n_phase1];
    let mut ub_phase1 = vec![f64::INFINITY; n_phase1];
    for j in 0..n_std {
        lb_phase1[j] = lb_std[j];
        ub_phase1[j] = ub_std[j];
    }

    // Solve Phase I
    let p1_result = solve_phase1_simplex(
        m,
        n_phase1,
        n_std,
        &a_phase1,
        &c_phase1,
        &b_std,
        &lb_phase1,
        &ub_phase1,
        initial_basis,
        config,
    )?;

    if p1_result.objective > 1e-5 {
        return Err(SolverError::Infeasible);
    }

    // Step 5: Drive remaining artificial variables out of the basis
    let feasible_basis = eliminate_artificial_variables(
        m,
        n_std,
        &a_phase1,
        p1_result.basis,
        &b_std,
    )?;

    Ok(StandardLp {
        m,
        n_orig,
        n_total: n_std,
        a_std,
        b: b_std,
        c_std,
        lb: lb_std,
        ub: ub_std,
        initial_basis: feasible_basis,
    })
}

struct Phase1SolveResult {
    basis: Vec<usize>,
    objective: f64,
}

/// Solve Phase I to find an initial BFS.
///
/// Key design: basic variables in Phase I are NOT bound-enforced in the ratio test.
/// Their values are determined by x_B = B^{-1} * b_eff and can be any value (including
/// negative for artificials). This is the standard simplex convention — bounds only apply
/// to nonbasic variables. When Phase I terminates with a positive objective, the problem
/// is infeasible.
fn solve_phase1_simplex(
    m: usize,
    n_vars: usize,
    _n_std: usize,
    a: &CscMatrix,
    c: &[f64],
    b: &[f64],
    lb: &[f64],
    ub: &[f64],
    mut basis: Vec<usize>,
    config: &SimplexConfig,
) -> SolverResult<Phase1SolveResult> {
    let mut basic_flags = vec![false; n_vars];
    for &j in &basis {
        basic_flags[j] = true;
    }

    // Start nonbasic variables at their lower bounds
    let mut x = vec![0.0; n_vars];
    for j in 0..n_vars {
        if !basic_flags[j] {
            x[j] = if lb[j].is_finite() { lb[j] } else { 0.0 };
        }
    }

    // Factorize initial basis
    let mut bm = extract_basis_dense(a, &basis);
    let mut lu = dense::lu_factor(&mut bm)
        .map_err(|e| SolverError::NumericalInstability(format!("Phase I initial LU failed: {}", e)))?;

    let mut iteration = 0;

    loop {
        iteration += 1;
        if iteration > config.max_iterations {
            break;
        }

        // Compute effective RHS: b_eff = b - N * x_N
        let mut b_eff = b.to_vec();
        for j in 0..n_vars {
            if !basic_flags[j] && x[j].abs() > 1e-15 {
                let (start, end) = a.column_range(j);
                for k in start..end {
                    b_eff[a.row_indices[k]] -= a.values[k] * x[j];
                }
            }
        }

        // Compute basic variable values: x_B = B^{-1} * b_eff
        // Note: x_B values are NOT enforced to be within bounds.
        // In Phase I, basic variables (artificials) take whatever value the basis determines.
        let x_b = lu.solve(&b_eff);
        for (i, &j) in basis.iter().enumerate() {
            x[j] = x_b[i];
        }

        // Compute dual prices: y = c_B^T * B^{-1}
        let c_b: Vec<f64> = basis.iter().map(|&j| c[j]).collect();
        let y = solve_basis_transpose(&lu, &c_b);

        // Compute reduced costs: c_bar_j = c_j - y^T * a_j
        let mut reduced_costs = c.to_vec();
        for j in 0..n_vars {
            if basic_flags[j] {
                reduced_costs[j] = 0.0;
            } else {
                let zj = a.dot_column(j, &y);
                reduced_costs[j] -= zj;
            }
        }

        // Select entering variable
        let entering = pricing::dantzig_pricing(&reduced_costs, &basic_flags, &x, lb, ub, 1e-7)
            .or_else(|| pricing::bland_pricing(&reduced_costs, &basic_flags, &x, lb, ub, 1e-7));

        let PricingResult { entering: q, move_up, .. } = match entering {
            None => break, // Optimality
            Some(res) => res,
        };

        // Compute simplex direction: d = B^{-1} * a_q
        let a_q = a.column_dense(q);
        let d = lu.solve(&a_q);

        // Bounded ratio test: ONLY check nonbasic variable bounds and entering variable bounds.
        // DO NOT check bounds on basic variables — in Phase I, they are free.
        let mut min_theta = if move_up {
            if ub[q].is_finite() { ub[q] - x[q] } else { f64::INFINITY }
        } else {
            if lb[q].is_finite() { x[q] - lb[q] } else { f64::INFINITY }
        };
        let mut leaving_row = None;

        for i in 0..m {
            let di = d[i];
            if di.abs() < 1e-12 {
                continue;
            }

            // Standard simplex ratio test: check all basic variables with finite bounds.
            // The entering variable changes basic variables as x_B[i] -= theta * d[i].
            // We need x_B[i] to stay within [lb[i], ub[i]].
            let bi = basis[i];

            let theta_i = if move_up {
                if di > 0.0 && lb[bi].is_finite() {
                    (x[bi] - lb[bi]) / di
                } else if di < 0.0 && ub[bi].is_finite() {
                    (ub[bi] - x[bi]) / (-di)
                } else {
                    continue;
                }
            } else {
                if di > 0.0 && ub[bi].is_finite() {
                    (ub[bi] - x[bi]) / di
                } else if di < 0.0 && lb[bi].is_finite() {
                    (x[bi] - lb[bi]) / (-di)
                } else {
                    continue;
                }
            };

            if theta_i >= -1e-12 && theta_i < min_theta - 1e-12 {
                min_theta = theta_i;
                leaving_row = Some(i);
            } else if (theta_i - min_theta).abs() < 1e-12 && leaving_row.is_some() {
                let current_leaving_var = basis[leaving_row.unwrap()];
                if bi < current_leaving_var {
                    leaving_row = Some(i);
                }
            }
        }

        if min_theta.is_infinite() {
            // In Phase I, unbounded step means we can't maintain feasibility.
            // Check if we can at least improve the Phase I objective.
            // If no basic variable at a bound restricts us, the entering variable
            // can go to infinity — check if this helps or hurts Phase I objective.

            // If the entering variable is at its lower bound and move_up=true,
            // but no ratio is found, the entering variable can increase without bound.
            // This means the LP is unbounded — which in Phase I means infeasible.
            return Ok(Phase1SolveResult {
                basis,
                objective: f64::INFINITY,
            });
        }

        // Perform pivot
        let step = if move_up { min_theta } else { -min_theta };
        x[q] += step;
        for i in 0..m {
            let bi = basis[i];
            x[bi] -= step * d[i];
        }

        if let Some(p) = leaving_row {
            let leaving_var = basis[p];
            basic_flags[leaving_var] = false;
            basic_flags[q] = true;
            basis[p] = q;

            bm = extract_basis_dense(a, &basis);
            lu = dense::lu_factor(&mut bm)
                .map_err(|e| SolverError::NumericalInstability(format!("Phase I pivot LU failed: {}", e)))?;
        }
        // If leaving_row is None, variable q flipped bounds without changing basis
    }

    // Compute Phase I objective: sum of artificial variable values
    // Artificials are columns n_std..n_phase1
    let mut obj = 0.0f64;
    for &j in &basis {
        obj += c[j] * x[j];
    }

    Ok(Phase1SolveResult { basis, objective: obj })
}

/// If any artificial variable remains basic, pivot it out with a non-basic structural variable.
fn eliminate_artificial_variables(
    m: usize,
    n_total: usize,
    a_phase1: &CscMatrix,
    mut basis: Vec<usize>,
    _b: &[f64],
) -> SolverResult<Vec<usize>> {
    let mut bm = extract_basis_dense(a_phase1, &basis);
    let mut lu = dense::lu_factor(&mut bm)
        .map_err(|e| SolverError::NumericalInstability(format!("Basis refactor failed: {}", e)))?;

    for i in 0..m {
        if basis[i] >= n_total {
            // Basic artificial variable — find replacement in 0..n_total
            let mut e_i = vec![0.0; m];
            e_i[i] = 1.0;
            let v = solve_basis_transpose(&lu, &e_i);

            let mut replacement = None;
            for j in 0..n_total {
                if !basis.contains(&j) {
                    let a_bar_ij = a_phase1.dot_column(j, &v);
                    if a_bar_ij.abs() > 1e-5 {
                        replacement = Some(j);
                        break;
                    }
                }
            }

            if let Some(rep) = replacement {
                basis[i] = rep;
                let mut new_bm = extract_basis_dense(a_phase1, &basis);
                if let Ok(new_lu) = dense::lu_factor(&mut new_bm) {
                    lu = new_lu;
                }
            }
        }
    }

    Ok(basis)
}

pub(crate) fn extract_basis_dense(a: &CscMatrix, basis: &[usize]) -> DenseMatrix {
    let m = a.nrows;
    let k = basis.len();
    let mut mat = DenseMatrix::zeros(m, k);
    for (j, &col_idx) in basis.iter().enumerate() {
        let (start, end) = a.column_range(col_idx);
        for kk in start..end {
            let r = a.row_indices[kk];
            if r < m {
                mat.set(r, j, a.values[kk]);
            }
        }
    }
    mat
}

pub(crate) fn solve_basis_transpose(lu: &LuFactorization, c: &[f64]) -> Vec<f64> {
    lu.solve_transpose(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sovereign_core::{Constraint, OptimizationSense, Variable};

    #[test]
    fn test_phase1_feasible() {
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

        let config = SimplexConfig::default();
        let std_lp = run_phase_i(&model, &config).unwrap();
        assert_eq!(std_lp.m, 2);
        assert_eq!(std_lp.initial_basis.len(), 2);
    }

    #[test]
    fn test_phase1_infeasible() {
        let mut model = Model::new(OptimizationSense::Minimize);
        model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
        model.set_objective_coeff(0, 1.0);
        model.add_constraint(Constraint::less_equal("c1", 1.0));
        model.add_constraint(Constraint::greater_equal("c2", 2.0));
        model.set_coefficient(0, 0, 1.0);
        model.set_coefficient(1, 0, 1.0);

        let config = SimplexConfig::default();
        let res = run_phase_i(&model, &config);
        assert!(res.is_err());
    }

    #[test]
    fn test_phase1_infeasible_bounds() {
        // 2x <= 7, x >= 4 => infeasible
        let mut model = Model::new(OptimizationSense::Minimize);
        model.add_variable(Variable::continuous("x").with_bounds(4.0, f64::INFINITY));
        model.set_objective_coeff(0, -1.0);
        model.add_constraint(Constraint::less_equal("c1", 7.0));
        model.set_coefficient(0, 0, 2.0);

        let config = SimplexConfig::default();
        let res = run_phase_i(&model, &config);
        assert!(res.is_err());
    }
}
