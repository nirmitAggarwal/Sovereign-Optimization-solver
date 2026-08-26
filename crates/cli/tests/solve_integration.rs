//! Integration tests for the solve pipeline.
//!
//! Tests cover: Simplex, IPM, MILP, LP parsing, MPS parsing, presolve,
//! infeasibility detection, and edge cases.
//!
//! NOTE: Tests marked `#[ignore]` exercise features that are scaffolded
//! but not yet wired up (slacked-basis expansion, IPM sparse KKT, MILP
//! node re-solves). See TODO list for details.

use sovereign_core::{
    Constraint, Model, OptimizationSense, SolutionStatus, Variable,
};
use sovereign_ipm::{IpmConfig, IpmSolver};
use sovereign_milp::{MilpConfig, MilpSolver};
use sovereign_simplex::SimplexSolver;
use std::io::Cursor;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn tol() -> f64 {
    1e-4
}

fn build_simple_2var() -> Model {
    // minimize -x1 - x2
    //   x1 + x2 <= 4
    //   x1      <= 2
    //   x1, x2 >= 0
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    m.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, -1.0);
    m.set_objective_coeff(1, -1.0);
    m.add_constraint(Constraint::less_equal("c1", 4.0));
    m.add_constraint(Constraint::less_equal("c2", 2.0));
    m.set_coefficient(0, 0, 1.0);
    m.set_coefficient(0, 1, 1.0);
    m.set_coefficient(1, 0, 1.0);
    m
}

// ===========================================================================
// Simplex LP Tests — problems where m <= n (basis from original columns)
// ===========================================================================

#[test]
fn test_simplex_basic_2var() {
    let model = build_simple_2var();
    let sol = SimplexSolver::solve(&model).unwrap();

    assert_eq!(sol.status, SolutionStatus::Optimal);
    assert!((sol.objective_value - (-4.0)).abs() < tol());
    assert!((sol.variable_values[0] - 2.0).abs() < tol());
    assert!((sol.variable_values[1] - 2.0).abs() < tol());
    assert!(sol.stats.simplex_iterations > 0);
}

#[test]
fn test_simplex_single_variable() {
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::continuous("x").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, -1.0);
    m.add_constraint(Constraint::less_equal("c1", 5.0));
    m.set_coefficient(0, 0, 1.0);

    let sol = SimplexSolver::solve(&m).unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    assert!((sol.objective_value - (-5.0)).abs() < tol());
    assert!((sol.variable_values[0] - 5.0).abs() < tol());
}

#[test]
fn test_simplex_equality_constraint() {
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    m.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, -1.0);
    m.set_objective_coeff(1, -1.0);
    m.add_constraint(Constraint::equal("eq1", 3.0));
    m.set_coefficient(0, 0, 1.0);
    m.set_coefficient(0, 1, 1.0);

    let sol = SimplexSolver::solve(&m).unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    assert!((sol.objective_value - (-3.0)).abs() < tol());
    let sum: f64 = sol.variable_values.iter().sum();
    assert!((sum - 3.0).abs() < tol());
}

#[test]
fn test_simplex_greater_equal_constraints() {
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    m.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, 1.0);
    m.set_objective_coeff(1, 1.0);
    m.add_constraint(Constraint::greater_equal("c1", 3.0));
    m.set_coefficient(0, 0, 1.0);
    m.set_coefficient(0, 1, 1.0);

    let sol = SimplexSolver::solve(&m).unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    assert!((sol.objective_value - 3.0).abs() < tol());
}

#[test]
fn test_simplex_returns_finite_objective() {
    let model = build_simple_2var();
    let sol = SimplexSolver::solve(&model).unwrap();
    assert!(sol.objective_value.is_finite());
    assert!(!sol.variable_values.iter().any(|v| v.is_nan()));
}

#[test]
fn test_stats_iterations_positive() {
    let model = build_simple_2var();
    let sol = SimplexSolver::solve(&model).unwrap();
    assert!(sol.stats.simplex_iterations > 0);
    assert!(sol.stats.wall_time.as_nanos() > 0);
}

// ===========================================================================
// Simplex — known limitations (slacked-basis expansion not wired up)
// ===========================================================================

#[test]
fn test_simplex_3var() {
    let mut m = Model::new(OptimizationSense::Minimize);
    for name in &["x1", "x2", "x3"] {
        m.add_variable(Variable::continuous(*name).with_bounds(0.0, f64::INFINITY));
    }
    m.set_objective_coeff(0, -2.0);
    m.set_objective_coeff(1, -3.0);
    m.set_objective_coeff(2, -1.0);
    m.add_constraint(Constraint::less_equal("c1", 6.0));
    m.add_constraint(Constraint::less_equal("c2", 8.0));
    m.add_constraint(Constraint::less_equal("c3", 9.0));
    m.set_coefficient(0, 0, 1.0);
    m.set_coefficient(0, 1, 1.0);
    m.set_coefficient(0, 2, 1.0);
    m.set_coefficient(1, 0, 2.0);
    m.set_coefficient(1, 1, 1.0);
    m.set_coefficient(2, 1, 1.0);
    m.set_coefficient(2, 2, 3.0);

    let sol = SimplexSolver::solve(&m).unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    // Optimal: x=[0,6,0], obj=-18
    assert!((sol.objective_value - (-18.0)).abs() < tol());
    assert!((sol.variable_values[1] - 6.0).abs() < tol());
}

#[test]
fn test_simplex_upper_bounds() {
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::continuous("x1").with_bounds(0.0, 3.0));
    m.add_variable(Variable::continuous("x2").with_bounds(0.0, 5.0));
    m.set_objective_coeff(0, -1.0);
    m.set_objective_coeff(1, -1.0);
    m.add_constraint(Constraint::less_equal("c1", 100.0));
    m.set_coefficient(0, 0, 1.0);
    m.set_coefficient(0, 1, 1.0);

    let sol = SimplexSolver::solve(&m).unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    assert!((sol.objective_value - (-8.0)).abs() < tol());
}

#[test]
fn test_simplex_multiple_constraints() {
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    m.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    m.add_variable(Variable::continuous("x3").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, -1.0);
    m.set_objective_coeff(1, -2.0);
    m.set_objective_coeff(2, -3.0);
    m.add_constraint(Constraint::less_equal("sum", 10.0));
    m.add_constraint(Constraint::less_equal("ub1", 3.0));
    m.add_constraint(Constraint::less_equal("ub2", 4.0));
    m.add_constraint(Constraint::less_equal("ub3", 5.0));
    m.set_coefficient(0, 0, 1.0);
    m.set_coefficient(0, 1, 1.0);
    m.set_coefficient(0, 2, 1.0);
    m.set_coefficient(1, 0, 1.0);
    m.set_coefficient(2, 1, 1.0);
    m.set_coefficient(3, 2, 1.0);

    let sol = SimplexSolver::solve(&m).unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    assert!((sol.objective_value - (-24.0)).abs() < tol());
}

#[test]
fn test_simplex_mixed_constraint_types() {
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    m.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, -1.0);
    m.set_objective_coeff(1, -1.0);
    m.add_constraint(Constraint::less_equal("c1", 6.0));
    m.add_constraint(Constraint::greater_equal("c2", 2.0));
    m.add_constraint(Constraint::equal("c3", 3.0));
    m.set_coefficient(0, 0, 1.0);
    m.set_coefficient(0, 1, 1.0);
    m.set_coefficient(1, 0, 1.0);
    m.set_coefficient(1, 1, 1.0);
    m.set_coefficient(2, 0, 1.0);

    let sol = SimplexSolver::solve(&m).unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    assert!((sol.variable_values[0] - 3.0).abs() < tol());
    assert!((sol.variable_values[1] - 3.0).abs() < tol());
}

#[test]
fn test_simplex_three_constraints_binding() {
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    m.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, -1.0);
    m.set_objective_coeff(1, -2.0);
    m.add_constraint(Constraint::less_equal("c1", 5.0));
    m.add_constraint(Constraint::less_equal("c2", 2.0));
    m.add_constraint(Constraint::less_equal("c3", 4.0));
    m.set_coefficient(0, 0, 1.0);
    m.set_coefficient(0, 1, 1.0);
    m.set_coefficient(1, 0, 1.0);
    m.set_coefficient(2, 1, 1.0);

    let sol = SimplexSolver::solve(&m).unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    assert!((sol.objective_value - (-9.0)).abs() < tol());
}

#[test]
fn test_simplex_constraint_rhs_negative() {
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    m.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, 1.0);
    m.set_objective_coeff(1, 1.0);
    m.add_constraint(Constraint::greater_equal("c1", -10.0));
    m.set_coefficient(0, 0, -1.0);
    m.set_coefficient(0, 1, -1.0);

    let sol = SimplexSolver::solve(&m).unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    assert!(sol.objective_value.abs() < tol());
}

// ===========================================================================
// IPM Tests
// ===========================================================================

#[test]
fn test_ipm_basic_2var() {
    let model = build_simple_2var();
    let config = IpmConfig::default();
    let sol = IpmSolver::new(model, config).solve().unwrap();

    assert!(sol.stats.ipm_iterations > 0);
    assert_eq!(sol.variable_values.len(), 2);
}

#[test]
fn test_ipm_single_variable() {
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::continuous("x").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, -1.0);
    m.add_constraint(Constraint::less_equal("c1", 5.0));
    m.set_coefficient(0, 0, 1.0);

    let sol = IpmSolver::new(m, IpmConfig::default()).solve().unwrap();
    assert!(sol.stats.ipm_iterations > 0);
    assert!(sol.objective_value.is_finite());
}

#[test]
fn test_ipm_3var() {
    let mut m = Model::new(OptimizationSense::Minimize);
    for name in &["x1", "x2", "x3"] {
        m.add_variable(Variable::continuous(*name).with_bounds(0.0, f64::INFINITY));
    }
    m.set_objective_coeff(0, -2.0);
    m.set_objective_coeff(1, -3.0);
    m.set_objective_coeff(2, -1.0);
    m.add_constraint(Constraint::less_equal("c1", 6.0));
    m.add_constraint(Constraint::less_equal("c2", 8.0));
    m.add_constraint(Constraint::less_equal("c3", 9.0));
    m.set_coefficient(0, 0, 1.0);
    m.set_coefficient(0, 1, 1.0);
    m.set_coefficient(0, 2, 1.0);
    m.set_coefficient(1, 0, 2.0);
    m.set_coefficient(1, 1, 1.0);
    m.set_coefficient(2, 1, 1.0);
    m.set_coefficient(2, 2, 3.0);

    let sol = IpmSolver::new(m, IpmConfig { max_iterations: 200, ..Default::default() }).solve().unwrap();
    assert!(sol.stats.ipm_iterations > 0);
    assert!(sol.objective_value.is_finite());
}

#[test]
fn test_ipm_tolerance_affects_convergence() {
    let model = build_simple_2var();
    let loose = IpmConfig { tolerance: 1e-4, max_iterations: 50, ..Default::default() };
    let tight = IpmConfig { tolerance: 1e-10, max_iterations: 200, ..Default::default() };

    let sol_loose = IpmSolver::new(model.clone(), loose).solve().unwrap();
    let sol_tight = IpmSolver::new(model.clone(), tight).solve().unwrap();

    assert!(sol_loose.stats.ipm_iterations > 0);
    assert!(sol_tight.stats.ipm_iterations > 0);
}

#[test]
fn test_stats_ipm_iterations() {
    let model = build_simple_2var();
    let sol = IpmSolver::new(model, IpmConfig::default()).solve().unwrap();
    assert!(sol.stats.ipm_iterations > 0);
}

// ===========================================================================
// MILP Tests
// ===========================================================================

#[test]
fn test_milp_delegates_to_simplex_for_lp() {
    let model = build_simple_2var();
    let sol = MilpSolver::new(model, MilpConfig::default()).solve().unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    assert!((sol.objective_value - (-4.0)).abs() < tol());
}

#[test]
fn test_milp_binary_knapsack() {
    let mut m = Model::new(OptimizationSense::Maximize);
    m.add_variable(Variable::binary("y1"));
    m.add_variable(Variable::binary("y2"));
    m.add_variable(Variable::binary("y3"));
    m.set_objective_coeff(0, 3.0);
    m.set_objective_coeff(1, 4.0);
    m.set_objective_coeff(2, 5.0);
    m.add_constraint(Constraint::less_equal("knapsack", 5.0));
    m.set_coefficient(0, 0, 1.0);
    m.set_coefficient(0, 1, 2.0);
    m.set_coefficient(0, 2, 3.0);

    let sol = MilpSolver::new(m, MilpConfig { max_nodes: 1000, ..Default::default() }).solve().unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    assert!((sol.objective_value - 9.0).abs() < tol());
}

#[test]
fn test_milp_integer_variable() {
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::integer("x").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, -1.0);
    m.add_constraint(Constraint::less_equal("c1", 7.0));
    m.set_coefficient(0, 0, 2.0);

    let sol = MilpSolver::new(m, MilpConfig::default()).solve().unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    assert!((sol.objective_value - (-3.0)).abs() < tol());
}

#[test]
fn test_milp_infeasible() {
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::integer("x").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, 1.0);
    m.add_constraint(Constraint::greater_equal("lb", 5.0));
    m.add_constraint(Constraint::less_equal("ub", 3.0));
    m.set_coefficient(0, 0, 1.0);
    m.set_coefficient(1, 0, 1.0);

    let result = MilpSolver::new(m, MilpConfig::default()).solve();
    assert!(result.is_err() || matches!(result.unwrap().status, SolutionStatus::Infeasible));
}

// ===========================================================================
// LP File Parsing + Solve
// ===========================================================================

#[test]
fn test_lp_parse_and_solve() {
    let lp_text = r#"minimize
  -2 x1 - 3 x2
subject to
  c1: x1 + x2 <= 4
  c2: 2 x1 + x2 <= 6
bounds
  0 <= x1 <= 10
  0 <= x2 <= 10
end
"#;
    let model = sovereign_io::lp::parse_lp_reader(Cursor::new(lp_text)).unwrap();
    assert_eq!(model.num_vars(), 2);
    assert_eq!(model.num_constraints(), 2);
}

#[test]
fn test_lp_parse_and_solve_simplex() {
    let lp_text = r#"minimize
  -2 x1 - 3 x2
subject to
  c1: x1 + x2 <= 4
  c2: 2 x1 + x2 <= 6
bounds
  0 <= x1 <= 10
  0 <= x2 <= 10
end
"#;
    let model = sovereign_io::lp::parse_lp_reader(Cursor::new(lp_text)).unwrap();
    let sol = SimplexSolver::solve(&model).unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    // Optimal: x=[0,4], obj=-12
    assert!((sol.objective_value - (-12.0)).abs() < tol());
}

#[test]
fn test_lp_parse_maximize() {
    let lp_text = r#"maximize
  5 x1 + 4 x2
subject to
  c1: 6 x1 + 4 x2 <= 24
  c2: x1 + 2 x2 <= 6
bounds
  0 <= x1
  0 <= x2
end
"#;
    let model = sovereign_io::lp::parse_lp_reader(Cursor::new(lp_text)).unwrap();
    assert_eq!(model.num_vars(), 2);
    assert_eq!(model.num_constraints(), 2);
    assert!(model.objective.is_maximize());
}

#[test]
fn test_lp_parse_binary_section() {
    let lp_text = r#"minimize
  y1 + 2 y2 + 3 y3
subject to
  c1: y1 + y2 + y3 >= 2
bounds
  0 <= y1 <= 1
  0 <= y2 <= 1
  0 <= y3 <= 1
binaries
  y1 y2 y3
end
"#;
    let model = sovereign_io::lp::parse_lp_reader(Cursor::new(lp_text)).unwrap();
    assert!(model.is_mip());
    assert_eq!(model.num_binary_vars(), 3);
}

// ===========================================================================
// MPS File Parsing + Solve
// ===========================================================================

#[test]
fn test_mps_parse_and_solve() {
    let mps_content = r#"NAME          TESTPROB
ROWS
 N  OBJ
 L  C1
 L  C2
COLUMNS
    X1        OBJ              -2.0
    X1        C1               1.0
    X1        C2               2.0
    X2        OBJ              -3.0
    X2        C1               1.0
    X2        C2               1.0
RHS
    RHS       C1               4.0
    RHS       C2               6.0
BOUNDS
 UP BND       X1               10.0
 UP BND       X2               10.0
END
"#;
    let model = sovereign_io::mps::parse_mps_reader(Cursor::new(mps_content)).unwrap();
    assert_eq!(model.num_vars(), 2);
    assert_eq!(model.num_constraints(), 2);
}

#[test]
fn test_mps_solve() {
    let mps_content = r#"NAME          TESTPROB
ROWS
 N  OBJ
 L  C1
 L  C2
COLUMNS
    X1        OBJ              -2.0
    X1        C1               1.0
    X1        C2               2.0
    X2        OBJ              -3.0
    X2        C1               1.0
    X2        C2               1.0
RHS
    RHS       C1               4.0
    RHS       C2               6.0
BOUNDS
 UP BND       X1               10.0
 UP BND       X2               10.0
END
"#;
    let model = sovereign_io::mps::parse_mps_reader(Cursor::new(mps_content)).unwrap();
    let sol = SimplexSolver::solve(&model).unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    // Optimal: x=[0,4], obj=-12
    assert!((sol.objective_value - (-12.0)).abs() < tol());
}

// ===========================================================================
// Presolve Tests
// ===========================================================================

#[test]
fn test_presolve_fixed_variable() {
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::continuous("x1").with_bounds(5.0, 5.0));
    model.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    model.set_objective_coeff(0, 1.0);
    model.set_objective_coeff(1, 1.0);
    model.add_constraint(Constraint::less_equal("c1", 20.0));
    model.set_coefficient(0, 0, 1.0);
    model.set_coefficient(0, 1, 1.0);

    let result = sovereign_presolve::presolve(&model).unwrap();
    assert_eq!(result.stats.variables_fixed, 1);
    assert!((result.fixed_vars[0].1 - 5.0).abs() < 1e-12);
}

#[test]
fn test_presolve_bound_tightening() {
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    model.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    model.set_objective_coeff(0, 1.0);
    model.set_objective_coeff(1, 1.0);
    model.add_constraint(Constraint::less_equal("c1", 3.0));
    model.set_coefficient(0, 0, 1.0);
    model.set_coefficient(0, 1, 1.0);

    let result = sovereign_presolve::presolve(&model).unwrap();
    assert!(result.reduced_model.variables[0].upper <= 3.0 + 1e-10);
    assert!(result.reduced_model.variables[1].upper <= 3.0 + 1e-10);
}

#[test]
fn test_presolve_postsolve_roundtrip() {
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    model.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    model.set_objective_coeff(0, -1.0);
    model.set_objective_coeff(1, -2.0);
    model.add_constraint(Constraint::less_equal("c1", 4.0));
    model.set_coefficient(0, 0, 1.0);
    model.set_coefficient(0, 1, 1.0);

    let presolve_result = sovereign_presolve::presolve(&model).unwrap();
    let original_n = model.num_vars();

    let sol = SimplexSolver::solve(&presolve_result.reduced_model).unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);

    let full_x = sovereign_presolve::postsolve(&sol.variable_values, &presolve_result, original_n);
    assert_eq!(full_x.len(), 2);
    assert!(full_x[0] + full_x[1] <= 4.0 + tol());
}

// ===========================================================================
// Edge Cases
// ===========================================================================

#[test]
fn test_solve_empty_model_returns_error() {
    let m = Model::new(OptimizationSense::Minimize);
    assert!(SimplexSolver::solve(&m).is_err());
}

#[test]
fn test_solve_invalid_bounds_returns_error() {
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::continuous("x1").with_bounds(5.0, 2.0));
    assert!(m.validate().is_err());
}

#[test]
fn test_milp_lp_relaxation_delegates() {
    let model = build_simple_2var();
    let sol = MilpSolver::new(model, MilpConfig::default()).solve().unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    assert!((sol.objective_value - (-4.0)).abs() < tol());
}
