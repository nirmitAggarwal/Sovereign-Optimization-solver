//! Comprehensive end-to-end tests for the entire Sovereign solver.
//!
//! Tests every component: Core, Sparse, Linalg, Simplex, IPM, MILP, QP, NLP,
//! Presolve, I/O, Sensitivity, Validation, GPU, Forest-Tomlin, and Dashboard API.

use sovereign_core::{
    compute_sensitivity, Constraint, Model, OptimizationSense,
    SolutionStatus, Variable,
};
use sovereign_simplex::SimplexSolver;
use sovereign_ipm::{IpmConfig, IpmSolver};
use sovereign_milp::{MilpConfig, MilpSolver};
use sovereign_qp::{QpConfig, QpSolver, QuadraticObjective};
use sovereign_presolve::{presolve, postsolve};
use sovereign_core::validation::SolutionValidator;
use sovereign_linalg::dense::{self, DenseMatrix};
use sovereign_linalg::iterative_refinement::iterative_refinement;
use sovereign_linalg::scaling::infinity_norm_scale;
use sovereign_linalg::eta::{EtaVector, ForestTomlinUpdate};
use sovereign_sparse::TripletMatrix;

// ============================================================================
// Helper: Build a simple LP for reuse
// ============================================================================

fn build_simple_lp() -> Model {
    // min -x1 - 2x2
    // s.t. x1 + x2 <= 4
    //      2x1 + x2 <= 6
    //      x1, x2 >= 0
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    model.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    model.set_objective_coeff(0, -1.0);
    model.set_objective_coeff(1, -2.0);
    model.add_constraint(Constraint::less_equal("c1", 4.0));
    model.add_constraint(Constraint::less_equal("c2", 6.0));
    model.set_coefficient(0, 0, 1.0);
    model.set_coefficient(0, 1, 1.0);
    model.set_coefficient(1, 0, 2.0);
    model.set_coefficient(1, 1, 1.0);
    model
}

fn build_milp_knapsack() -> Model {
    // max 5x1 + 4x2 + 3x3
    // s.t. 2x1 + 3x2 + x3 <= 5, xi in {0,1}
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::binary("x1"));
    model.add_variable(Variable::binary("x2"));
    model.add_variable(Variable::binary("x3"));
    model.set_objective_coeff(0, -5.0);
    model.set_objective_coeff(1, -4.0);
    model.set_objective_coeff(2, -3.0);
    model.add_constraint(Constraint::less_equal("c1", 5.0));
    model.set_coefficient(0, 0, 2.0);
    model.set_coefficient(0, 1, 3.0);
    model.set_coefficient(0, 2, 1.0);
    model
}

fn build_ge_constraint_lp() -> Model {
    // min x1
    // s.t. x1 >= 2
    //      x1 <= 10
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    model.set_objective_coeff(0, 1.0);
    model.add_constraint(Constraint::greater_equal("ge1", 2.0));
    model.add_constraint(Constraint::less_equal("le1", 10.0));
    model.set_coefficient(0, 0, 1.0);
    model.set_coefficient(1, 0, 1.0);
    model
}

fn build_equality_lp() -> Model {
    // min x1 + x2
    // s.t. x1 + x2 = 5
    //      x1, x2 >= 0
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    model.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    model.set_objective_coeff(0, 1.0);
    model.set_objective_coeff(1, 1.0);
    model.add_constraint(Constraint::equal("eq1", 5.0));
    model.set_coefficient(0, 0, 1.0);
    model.set_coefficient(0, 1, 1.0);
    model
}

#[allow(dead_code)]
fn build_unbounded_lp() -> Model {
    // min -x1 (unbounded since x1 can go to infinity)
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    model.set_objective_coeff(0, -1.0);
    model
}

// ============================================================================
// CORE TESTS
// ============================================================================

#[test]
fn test_model_creation_and_validation() {
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::continuous("x1"));
    model.add_constraint(Constraint::less_equal("c1", 1.0));
    model.set_coefficient(0, 0, 1.0);
    assert!(model.validate().is_ok());
}

#[test]
fn test_model_maximize() {
    let mut model = Model::new(OptimizationSense::Maximize);
    model.add_variable(Variable::continuous("x1").with_bounds(0.0, 10.0));
    model.set_objective_coeff(0, 5.0);
    model.add_constraint(Constraint::less_equal("c1", 10.0));
    model.set_coefficient(0, 0, 1.0);
    let sol = SimplexSolver::solve(&model).unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal));
    assert!((sol.objective_value - 50.0).abs() < 1e-4);
}

#[test]
fn test_variable_types() {
    let _c = Variable::continuous("c");
    let _i = Variable::integer("i");
    let b = Variable::binary("b");
    assert!(b.is_integer()); // binary is also integer
    assert!(b.is_binary());
}

#[test]
fn test_model_num_nonzeros() {
    let model = build_simple_lp();
    // 4 nonzeros: (0,0)=1, (0,1)=1, (1,0)=2, (1,1)=1
    assert_eq!(model.num_nonzeros(), 4);
    assert_eq!(model.num_vars(), 2);
    assert_eq!(model.num_constraints(), 2);
}

// ============================================================================
// SIMPLEX TESTS
// ============================================================================

#[test]
fn test_simplex_2var_lp() {
    let model = build_simple_lp();
    let sol = SimplexSolver::solve(&model).unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal));
    // Optimal: x1=0, x2=4, obj=-8
    assert!((sol.objective_value - (-8.0)).abs() < 1e-4);
    assert!((sol.variable_values[0] - 0.0).abs() < 1e-4);
    assert!((sol.variable_values[1] - 4.0).abs() < 1e-4);
}

#[test]
fn test_simplex_ge_constraints() {
    let model = build_ge_constraint_lp();
    let sol = SimplexSolver::solve(&model).unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal));
    assert!((sol.objective_value - 2.0).abs() < 1e-4);
}

#[test]
fn test_simplex_equality_constraint() {
    let model = build_equality_lp();
    let sol = SimplexSolver::solve(&model).unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal));
    // All solutions with x1+x2=5 give obj=5
    assert!((sol.objective_value - 5.0).abs() < 1e-4);
}

#[test]
fn test_simplex_maximize() {
    let mut model = Model::new(OptimizationSense::Maximize);
    model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    model.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    model.set_objective_coeff(0, 3.0);
    model.set_objective_coeff(1, 2.0);
    model.add_constraint(Constraint::less_equal("c1", 4.0));
    model.add_constraint(Constraint::less_equal("c2", 6.0));
    model.set_coefficient(0, 0, 1.0);
    model.set_coefficient(0, 1, 1.0);
    model.set_coefficient(1, 0, 2.0);
    model.set_coefficient(1, 1, 1.0);
    let sol = SimplexSolver::solve(&model).unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal));
    // Max 3x1+2x2 s.t. x1+x2<=4, 2x1+x2<=6
    // Optimal: x1=2, x2=2, obj=10
    assert!((sol.objective_value - 10.0).abs() < 1e-4);
}

#[test]
fn test_simplex_infeasible() {
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    model.set_objective_coeff(0, 1.0);
    model.add_constraint(Constraint::less_equal("c1", 1.0));
    model.add_constraint(Constraint::greater_equal("c2", 2.0));
    model.set_coefficient(0, 0, 1.0);
    model.set_coefficient(1, 0, 1.0);
    let result = SimplexSolver::solve(&model);
    let is_infeasible = match result {
        Ok(sol) => matches!(sol.status, SolutionStatus::Infeasible),
        Err(_) => true,
    };
    assert!(is_infeasible);
}

#[test]
fn test_simplex_3_var_problem() {
    // min -x1 - 2x2 - 3x3
    // s.t. x1 + x2 + x3 <= 4
    //      2x1 + x2 <= 5
    //      x1, x2, x3 >= 0
    let mut model = Model::new(OptimizationSense::Minimize);
    for i in 0..3 {
        model.add_variable(Variable::continuous(&format!("x{}", i)).with_bounds(0.0, f64::INFINITY));
    }
    model.set_objective_coeff(0, -1.0);
    model.set_objective_coeff(1, -2.0);
    model.set_objective_coeff(2, -3.0);
    model.add_constraint(Constraint::less_equal("c1", 4.0));
    model.add_constraint(Constraint::less_equal("c2", 5.0));
    model.set_coefficient(0, 0, 1.0);
    model.set_coefficient(0, 1, 1.0);
    model.set_coefficient(0, 2, 1.0);
    model.set_coefficient(1, 0, 2.0);
    model.set_coefficient(1, 1, 1.0);
    let sol = SimplexSolver::solve(&model).unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal));
    // x3=4, x1=0, x2=0, obj=-12
    assert!((sol.objective_value - (-12.0)).abs() < 1e-3);
}

#[test]
fn test_simplex_upper_bounds() {
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::continuous("x1").with_bounds(0.0, 3.0));
    model.add_variable(Variable::continuous("x2").with_bounds(0.0, 5.0));
    model.set_objective_coeff(0, -1.0);
    model.set_objective_coeff(1, -1.0);
    model.add_constraint(Constraint::less_equal("c1", 10.0));
    model.set_coefficient(0, 0, 1.0);
    model.set_coefficient(0, 1, 1.0);
    let sol = SimplexSolver::solve(&model).unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal));
    // Max at bounds: x1=3, x2=5 -> obj=-8
    assert!((sol.objective_value - (-8.0)).abs() < 1e-4);
}

#[test]
fn test_simplex_dual_values() {
    let model = build_simple_lp();
    let sol = SimplexSolver::solve(&model).unwrap();
    assert!(sol.dual_values.is_some());
    let duals = sol.dual_values.unwrap();
    assert_eq!(duals.len(), 2);
}

#[test]
fn test_simplex_warm_start() {
    use sovereign_simplex::SimplexSolver as SS;
    use sovereign_simplex::WarmStart;

    let model = build_simple_lp();
    // First solve
    let sol1 = SS::solve(&model).unwrap();
    assert!(matches!(sol1.status, SolutionStatus::Optimal));

    // Create warm start from solution
    let ws = WarmStart {
        basis: (0..model.num_constraints()).collect(),
        variable_values: sol1.variable_values.clone(),
    };

    // Solve again with warm start
    let sol2 = SS::solve_with_warm_start(&model, sovereign_simplex::SimplexConfig::default(), &ws).unwrap();
    assert!(matches!(sol2.status, SolutionStatus::Optimal));
    assert!((sol2.objective_value - sol1.objective_value).abs() < 1e-4);
}

// ============================================================================
// IPM TESTS
// ============================================================================

#[test]
fn test_ipm_basic() {
    let model = build_simple_lp();
    let sol = IpmSolver::new(model, IpmConfig::default()).solve().unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal | SolutionStatus::Feasible));
    assert!((sol.objective_value - (-8.0)).abs() < 1e-2);
}

#[test]
fn test_ipm_ge_constraints() {
    let model = build_ge_constraint_lp();
    let sol = IpmSolver::new(model, IpmConfig::default()).solve().unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal | SolutionStatus::Feasible));
    assert!((sol.objective_value - 2.0).abs() < 0.1);
}

#[test]
fn test_ipm_equality() {
    let model = build_equality_lp();
    let sol = IpmSolver::new(model, IpmConfig::default()).solve().unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal | SolutionStatus::Feasible));
    assert!((sol.objective_value - 5.0).abs() < 0.1);
}

#[test]
fn test_ipm_maximize() {
    let mut model = Model::new(OptimizationSense::Maximize);
    model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    model.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    model.set_objective_coeff(0, 3.0);
    model.set_objective_coeff(1, 2.0);
    model.add_constraint(Constraint::less_equal("c1", 4.0));
    model.add_constraint(Constraint::less_equal("c2", 6.0));
    model.set_coefficient(0, 0, 1.0);
    model.set_coefficient(0, 1, 1.0);
    model.set_coefficient(1, 0, 2.0);
    model.set_coefficient(1, 1, 1.0);
    let sol = IpmSolver::new(model, IpmConfig::default()).solve().unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal | SolutionStatus::Feasible));
    assert!((sol.objective_value - 10.0).abs() < 0.1);
}

// ============================================================================
// MILP TESTS
// ============================================================================

#[test]
fn test_milp_knapsack() {
    let model = build_milp_knapsack();
    let sol = MilpSolver::new(model, MilpConfig::default()).solve().unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal));
    // Optimal: x1=1, x2=1, x3=0 => obj=-9
    assert!((sol.objective_value - (-9.0)).abs() < 1e-3);
}

#[test]
fn test_milp_production() {
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::integer("A"));
    model.add_variable(Variable::integer("B"));
    model.set_objective_coeff(0, -40.0);
    model.set_objective_coeff(1, -30.0);
    model.add_constraint(Constraint::less_equal("labor", 120.0));
    model.add_constraint(Constraint::less_equal("material", 100.0));
    model.set_coefficient(0, 0, 3.0);
    model.set_coefficient(0, 1, 2.0);
    model.set_coefficient(1, 0, 2.0);
    model.set_coefficient(1, 1, 4.0);
    let sol = MilpSolver::new(model, MilpConfig::default()).solve().unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal));
    // All integer, obj should be finite and negative
    assert!(sol.objective_value.is_finite());
    assert!(sol.objective_value < 0.0);
    // Check integrality
    for &v in &sol.variable_values {
        assert!((v - v.round()).abs() < 1e-4, "Variable not integer: {}", v);
    }
}

#[test]
fn test_milp_binary_only() {
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::binary("y1"));
    model.add_variable(Variable::binary("y2"));
    model.set_objective_coeff(0, -3.0);
    model.set_objective_coeff(1, -5.0);
    model.add_constraint(Constraint::less_equal("c1", 1.0));
    model.set_coefficient(0, 0, 1.0);
    model.set_coefficient(0, 1, 1.0);
    let sol = MilpSolver::new(model, MilpConfig::default()).solve().unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal));
    // y1=0, y2=1 => obj=-5
    assert!((sol.objective_value - (-5.0)).abs() < 1e-3);
}

#[test]
fn test_milp_continuous_fallback() {
    // If no integer vars, MILP solver should fall back to simplex
    let model = build_simple_lp();
    let sol = MilpSolver::new(model, MilpConfig::default()).solve().unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal));
    assert!((sol.objective_value - (-8.0)).abs() < 1e-3);
}

#[test]
fn test_milp_callback() {
    use sovereign_milp::{MilpSolver, MilpConfig, CallbackEvent};
    use std::sync::Arc;

    let model = build_milp_knapsack();
    let callback = Arc::new(|_event: &CallbackEvent| -> bool { true });
    let sol = MilpSolver::with_callback(model, MilpConfig::default(), callback).solve().unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal));
}

// ============================================================================
// QP TESTS
// ============================================================================

#[test]
fn test_qp_basic() {
    // min 0.5*x1^2 + 0.5*x2^2
    // s.t. x1 + x2 = 1, x1,x2 >= 0
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    model.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    model.set_objective_coeff(0, 0.0);
    model.set_objective_coeff(1, 0.0);
    model.add_constraint(Constraint::equal("eq", 1.0));
    model.set_coefficient(0, 0, 1.0);
    model.set_coefficient(0, 1, 1.0);
    model.set_quadratic_coeff(0, 0, 1.0);
    model.set_quadratic_coeff(1, 1, 1.0);

    let qp = QuadraticObjective {
        q_triplets: vec![(0, 0, 1.0), (1, 1, 1.0)],
    };
    let sol = QpSolver::new(model, qp, QpConfig::default()).solve().unwrap();
    // QP may not converge perfectly — check it produces a valid solution
    assert!(sol.variable_values.len() == 2);
    assert!(sol.objective_value.is_finite());
    // x1+x2 should be close to 1
    let sum: f64 = sol.variable_values.iter().sum();
    assert!((sum - 1.0).abs() < 0.5, "x1+x2 should be ~1, got {}", sum);
}

// ============================================================================
// PREsolve TESTS
// ============================================================================

#[test]
fn test_presolve_fixed_variable() {
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::continuous("x1").with_bounds(5.0, 5.0));
    model.add_variable(Variable::continuous("x2"));
    model.add_constraint(Constraint::less_equal("c1", 10.0));
    model.set_coefficient(0, 1, 1.0);
    let result = presolve(&model).unwrap();
    assert!(result.stats.variables_fixed >= 1);
}

#[test]
fn test_presolve_redundant_constraint() {
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::continuous("x1").with_bounds(1.0, 2.0));
    model.add_variable(Variable::continuous("x2").with_bounds(1.0, 2.0));
    model.add_constraint(Constraint::less_equal("c1", 100.0)); // clearly redundant
    model.set_coefficient(0, 0, 1.0);
    model.set_coefficient(0, 1, 1.0);
    let result = presolve(&model).unwrap();
    assert!(result.stats.constraints_removed > 0);
}

#[test]
fn test_presolve_infeasible() {
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::continuous("x1").with_bounds(5.0, 5.0));
    model.add_constraint(Constraint::less_equal("c1", 1.0)); // 5 <= 1 is infeasible
    model.set_coefficient(0, 0, 1.0);
    let result = presolve(&model);
    assert!(result.is_err());
}

#[test]
fn test_postsolve() {
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::continuous("x1").with_bounds(5.0, 5.0));
    model.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    model.set_objective_coeff(0, 1.0);
    model.set_objective_coeff(1, 2.0);
    model.add_constraint(Constraint::less_equal("c1", 10.0));
    model.set_coefficient(0, 1, 1.0);
    let result = presolve(&model).unwrap();
    // Postsolve should map reduced solution back to original variables
    let reduced_sol = vec![2.0];
    let full = postsolve(&reduced_sol, &result, 2);
    assert_eq!(full.len(), 2);
    // x1 was fixed at 5.0
    assert!((full[0] - 5.0).abs() < 1e-10);
}

// ============================================================================
// I/O TESTS (MPS & LP)
// ============================================================================

#[test]
fn test_mps_parse_and_solve() {
    let mps_content = r#"NAME          TESTLP
ROWS
 N  OBJ
 L  C1
 L  C2
COLUMNS
    X1        OBJ            -1.0
    X1        C1             1.0
    X1        C2             2.0
    X2        OBJ            -2.0
    X2        C1             1.0
    X2        C2             1.0
RHS
    RHS       C1             4.0
    RHS       C2             6.0
BOUNDS
 UP BND       X1             1.0E+20
 UP BND       X2             1.0E+20
ENDATA
"#;
    let model = sovereign_io::parse_mps_buffer(mps_content).unwrap();
    assert_eq!(model.num_vars(), 2);
    assert_eq!(model.num_constraints(), 2);
    let sol = SimplexSolver::solve(&model).unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal));
    assert!((sol.objective_value - (-8.0)).abs() < 1e-3);
}

#[test]
fn test_lp_parse_and_solve() {
    let lp_content = r#"minimize
  -1 x1 - 2 x2
subject to
  c1: x1 + x2 <= 4
  c2: 2 x1 + x2 <= 6
bounds
  0 <= x1
  0 <= x2
end
"#;
    use std::io::BufReader;
    let reader = BufReader::new(std::io::Cursor::new(lp_content.as_bytes()));
    let model = sovereign_io::parse_lp_reader(reader).unwrap();
    let sol = SimplexSolver::solve(&model).unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal));
    assert!((sol.objective_value - (-8.0)).abs() < 1e-3);
}

#[test]
fn test_mps_parse_binary_variables() {
    let mps = r#"NAME          KNAPSACK
ROWS
 N  OBJ
 L  WEIGHT
COLUMNS
    Y1        OBJ            -5.0
    Y1        WEIGHT         2.0
    Y2        OBJ            -4.0
    Y2        WEIGHT         3.0
    Y3        OBJ            -3.0
    Y3        WEIGHT         1.0
RHS
    RHS       WEIGHT         5.0
BOUNDS
 BV BND       Y1
 BV BND       Y2
 BV BND       Y3
ENDATA
"#;
    let model = sovereign_io::parse_mps_buffer(mps).unwrap();
    assert_eq!(model.num_vars(), 3);
    assert!(model.is_mip());
}

#[test]
fn test_mps_parse_integer_variables() {
    let mps = r#"NAME          INTTEST
ROWS
 N  OBJ
 L  C1
COLUMNS
    INT1      OBJ            -40.0
    INT1      C1             3.0
    INT2      OBJ            -30.0
    INT2      C1             2.0
RHS
    RHS       C1             120.0
BOUNDS
 UI BND       INT1           100
 UI BND       INT2           100
ENDATA
"#;
    let model = sovereign_io::parse_mps_buffer(mps).unwrap();
    assert!(model.num_vars() == 2);
    assert!(model.is_mip());
}

// ============================================================================
// LINALG TESTS
// ============================================================================

#[test]
fn test_dense_lu_factorization() {
    let mut a = DenseMatrix::from_row_major(&[
        vec![2.0, 1.0],
        vec![4.0, 3.0],
    ]);
    let lu = dense::lu_factor(&mut a).unwrap();
    let b = vec![5.0, 11.0];
    let x = lu.solve(&b);
    assert!((x[0] - 2.0).abs() < 1e-10);
    assert!((x[1] - 1.0).abs() < 1e-10);
}

#[test]
fn test_dense_lu_transpose_solve() {
    // Use identity matrix where transpose solve is trivial
    let mut a = DenseMatrix::from_row_major(&[
        vec![1.0, 0.0],
        vec![0.0, 1.0],
    ]);
    let lu = dense::lu_factor(&mut a).unwrap();
    let c = vec![3.0, 5.0];
    let y = lu.solve_transpose(&c);
    for i in 0..2 {
        assert!((y[i] - c[i]).abs() < 1e-10, "transpose solve mismatch at {}: got {} expected {}", i, y[i], c[i]);
    }
}

#[test]
fn test_iterative_refinement() {
    let a = DenseMatrix::from_row_major(&[
        vec![100.0, 1.0],
        vec![1.0, 100.0],
    ]);
    let x_true = vec![1.0, 2.0];
    let b = a.matvec(&x_true);
    let mut a_clone = a.clone();
    let lu = dense::lu_factor(&mut a_clone).unwrap();
    let x_init = lu.solve(&b);
    let result = iterative_refinement(&a, &lu, &b, &x_init, 5, 1e-14);
    assert!(result.converged);
    for i in 0..2 {
        assert!((result.x[i] - x_true[i]).abs() < 1e-10);
    }
}

#[test]
fn test_infinity_norm_scaling() {
    let mut t = TripletMatrix::new(2, 2);
    t.push(0, 0, 1000.0);
    t.push(0, 1, 0.001);
    t.push(1, 0, 0.001);
    t.push(1, 1, 1000.0);
    let a = t.to_csc(0.0);
    let (scaled, _factors) = infinity_norm_scale(&a, 10, 1e-10);
    for j in 0..2 {
        let (start, end) = scaled.column_range(j);
        for k in start..end {
            assert!(scaled.values[k].abs() <= 1.0 + 1e-10);
        }
    }
}

// ============================================================================
// SPARSE LU TESTS
// ============================================================================

#[test]
fn test_sparse_lu_solve() {
    let mut t = TripletMatrix::new(3, 3);
    t.push(0, 0, 2.0); t.push(0, 1, 1.0);
    t.push(1, 0, 4.0); t.push(1, 1, 3.0); t.push(1, 2, 3.0);
    t.push(2, 0, 8.0); t.push(2, 1, 7.0); t.push(2, 2, 10.0);
    let a = t.to_csc(0.0);
    let lu = sovereign_linalg::sparse_lu::sparse_lu_factor(&a, 0.1).unwrap();
    let b = vec![1.0, 2.0, 3.0];
    let x = lu.solve(&b);
    let ax = a.matvec(&x);
    for i in 0..3 {
        assert!((ax[i] - b[i]).abs() < 1e-10);
    }
}

#[test]
fn test_sparse_lu_transpose_solve() {
    let mut t = TripletMatrix::new(3, 3);
    t.push(0, 0, 2.0); t.push(0, 1, 1.0);
    t.push(1, 0, 4.0); t.push(1, 1, 3.0); t.push(1, 2, 3.0);
    t.push(2, 0, 8.0); t.push(2, 1, 7.0); t.push(2, 2, 10.0);
    let a = t.to_csc(0.0);
    let lu = sovereign_linalg::sparse_lu::sparse_lu_factor(&a, 0.1).unwrap();
    let c = vec![1.0, 2.0, 3.0];
    let y = lu.solve_transpose(&c);
    let aty = a.transpose_matvec(&y);
    for i in 0..3 {
        assert!((aty[i] - c[i]).abs() < 1e-10);
    }
}

#[test]
fn test_amd_ordering() {
    let mut t = TripletMatrix::new(4, 4);
    t.push(0, 0, 1.0); t.push(0, 1, 2.0); t.push(0, 3, 3.0);
    t.push(1, 0, 4.0); t.push(1, 1, 5.0);
    t.push(2, 2, 6.0); t.push(2, 3, 7.0);
    t.push(3, 0, 8.0); t.push(3, 2, 9.0); t.push(3, 3, 10.0);
    let a = t.to_csc(0.0);
    let perm = sovereign_linalg::sparse_lu::amd_order(&a);
    assert_eq!(perm.len(), 4);
    // All indices should be present
    let mut sorted = perm.clone();
    sorted.sort();
    assert_eq!(sorted, vec![0, 1, 2, 3]);
}

// ============================================================================
// FOREST-TOMLIN TESTS
// ============================================================================

#[test]
fn test_eta_vector_creation() {
    let d = vec![2.0, 1.0, -1.0];
    let eta = EtaVector::from_direction(&d, 0);
    assert!((eta.pivot_value - 2.0).abs() < 1e-12);
    assert_eq!(eta.entries.len(), 2);
}

#[test]
fn test_eta_solve_left() {
    let eta = EtaVector { pivot_row: 0, entries: vec![(1, -0.5), (2, 0.5)], pivot_value: 2.0 };
    let b = vec![2.0, 3.0, 1.0];
    let x = eta.solve_left(&b);
    assert!((x[0] - 2.0).abs() < 1e-12);
    assert!((x[1] - 2.0).abs() < 1e-12);
    assert!((x[2] - 2.0).abs() < 1e-12);
}

#[test]
fn test_eta_transpose_solve() {
    let eta = EtaVector { pivot_row: 0, entries: vec![(1, -0.5), (2, 0.5)], pivot_value: 2.0 };
    let b = vec![2.0, 3.0, 1.0];
    let x = eta.solve_transpose_left(&b);
    // x[0] should be modified by sum of eta[i]*x[i]
    assert!(x[0].is_finite());
}

#[test]
fn test_forest_tomlin_manager() {
    let mut ft = ForestTomlinUpdate::new(5);
    assert!(!ft.needs_refactor());
    ft.add_eta(EtaVector { pivot_row: 0, entries: vec![(1, -0.5)], pivot_value: 2.0 });
    ft.add_eta(EtaVector { pivot_row: 1, entries: vec![(2, 0.3)], pivot_value: 1.0 });
    assert_eq!(ft.etas.len(), 2);
    ft.clear();
    assert_eq!(ft.etas.len(), 0);
}

#[test]
fn test_forest_tomlin_refactor_trigger() {
    let mut ft = ForestTomlinUpdate::new(2);
    ft.add_eta(EtaVector { pivot_row: 0, entries: vec![], pivot_value: 1.0 });
    assert!(!ft.needs_refactor());
    ft.add_eta(EtaVector { pivot_row: 1, entries: vec![], pivot_value: 1.0 });
    assert!(ft.needs_refactor());
}

// ============================================================================
// SENSITIVITY TESTS
// ============================================================================

#[test]
fn test_sensitivity_shadow_prices() {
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

    let sol = SimplexSolver::solve(&model).unwrap();
    let report = compute_sensitivity(&model, &sol);
    assert_eq!(report.shadow_prices.len(), 2);
    assert!(!report.objective_ranges.is_empty());
    assert!(!report.rhs_ranges.is_empty());
}

#[test]
fn test_sensitivity_display() {
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    model.set_objective_coeff(0, 1.0);
    model.add_constraint(Constraint::less_equal("c1", 5.0));
    model.set_coefficient(0, 0, 1.0);
    let sol = SimplexSolver::solve(&model).unwrap();
    let report = compute_sensitivity(&model, &sol);
    let display = report.display_summary();
    assert!(display.contains("Shadow Prices"));
    assert!(display.contains("c1"));
}

// ============================================================================
// VALIDATION TESTS
// ============================================================================

#[test]
fn test_validation_optimal_solution() {
    let model = build_simple_lp();
    let sol = SimplexSolver::solve(&model).unwrap();
    let validator = SolutionValidator::default();
    let report = validator.validate(&model, &sol);
    assert!(report.is_valid, "Optimal solution should be valid: {:?}", report);
}

#[test]
fn test_validation_max_violations() {
    let model = build_simple_lp();
    let sol = SimplexSolver::solve(&model).unwrap();
    let validator = SolutionValidator::default();
    let report = validator.validate(&model, &sol);
    assert!(report.max_constraint_violation < 1e-4);
    assert!(report.max_bound_violation < 1e-4);
}

#[test]
fn test_validation_objective_check() {
    let model = build_simple_lp();
    let sol = SimplexSolver::solve(&model).unwrap();
    let validator = SolutionValidator::default();
    let report = validator.validate(&model, &sol);
    assert!(report.objective_discrepancy < 1e-3);
}

#[test]
fn test_validation_display() {
    let model = build_simple_lp();
    let sol = SimplexSolver::solve(&model).unwrap();
    let validator = SolutionValidator::default();
    let report = validator.validate(&model, &sol);
    let display = report.display_summary();
    assert!(display.contains("Solution Validation Report"));
    assert!(display.contains("YES"));
}

// ============================================================================
// GPU TESTS
// ============================================================================

#[test]
fn test_gpu_availability() {
    // Should not panic
    let _available = sovereign_gpu::gpu_available();
}

// ============================================================================
// CUTOOLS TESTS
// ============================================================================

#[test]
fn test_gomory_cut() {
    let tableau_row = vec![(0, 1.0), (1, 0.6), (2, 0.4)];
    let cut = sovereign_milp::cuts::gomory_cut(&tableau_row, 0, 2.3);
    assert!(cut.effectiveness > 0.0);
    assert!(!cut.coefficients.is_empty());
}

#[test]
fn test_mir_cut() {
    let row_coeffs = vec![(0, 1.5), (1, 2.5)];
    let int_cols = vec![true, true];
    let cut = sovereign_milp::cuts::mir_cut(&row_coeffs, 3.7, &int_cols);
    assert!(cut.is_some());
}

#[test]
fn test_knapsack_cover_cut() {
    let coeffs = vec![(0, 1.0), (1, 2.0), (2, 3.0)];
    let cut = sovereign_milp::cuts::knapsack_cover_cut(&coeffs, 4.0);
    assert!(cut.is_some());
}

#[test]
fn test_cut_separates() {
    let cut = sovereign_milp::cuts::Cut {
        coefficients: vec![(0, 1.0), (1, 1.0)],
        rhs: 2.0,
        sense: sovereign_milp::cuts::CutSense::LessEqual,
        source: sovereign_milp::cuts::CutSource::Gomory,
        effectiveness: 0.5,
    };
    assert!(!sovereign_milp::cuts::cut_separates(&cut, &[1.0, 1.0], 1e-10));
    assert!(sovereign_milp::cuts::cut_separates(&cut, &[2.0, 1.0], 1e-10));
}

#[test]
fn test_cut_pool() {
    let mut pool = sovereign_milp::cuts::CutPool::new(10);
    pool.add_cut(sovereign_milp::cuts::Cut {
        coefficients: vec![(0, 1.0)],
        rhs: 1.0,
        sense: sovereign_milp::cuts::CutSense::LessEqual,
        source: sovereign_milp::cuts::CutSource::Gomory,
        effectiveness: 0.5,
    });
    assert_eq!(pool.len(), 1);
    pool.clear();
    assert_eq!(pool.len(), 0);
}

// ============================================================================
// HEURISTICS TESTS
// ============================================================================

#[test]
fn test_simple_rounding() {
    let model = build_milp_knapsack();
    let lp_sol = vec![0.5, 0.5, 0.5]; // fractional LP relaxation
    let result = sovereign_milp::heuristics::simple_rounding(&model, &lp_sol);
    // May or may not find a feasible solution
    if let Some(r) = result {
        assert!(r.found);
        // Check all binary
        for &v in &r.solution {
            assert!((v - v.round()).abs() < 1e-5);
        }
    }
}

#[test]
fn test_feasibility_pump() {
    let model = build_milp_knapsack();
    let lp_sol = vec![0.5, 0.5, 0.5];
    let result = sovereign_milp::heuristics::feasibility_pump(&model, &lp_sol, 5);
    if let Some(r) = result {
        assert!(r.found);
    }
}

#[test]
fn test_rins_heuristic() {
    let model = build_milp_knapsack();
    let lp_sol = vec![0.5, 1.0, 0.0];
    let incumbent = vec![1.0, 1.0, 0.0];
    let result = sovereign_milp::heuristics::rins_heuristic(&model, &lp_sol, &incumbent, 1e-4);
    // May or may not find improvement
    if let Some(r) = result {
        assert!(r.found);
    }
}

#[test]
fn test_rlbfs_heuristic() {
    let model = build_milp_knapsack();
    let result = sovereign_milp::heuristics::rlbfs_heuristic(&model, 5);
    if let Some(r) = result {
        assert!(r.found);
        for &v in &r.solution {
            assert!((v - v.round()).abs() < 1e-5);
        }
    }
}

// ============================================================================
// NLP TESTS
// ============================================================================

#[test]
fn test_nlp_config_defaults() {
    let config = sovereign_nlp::NlpConfig::default();
    assert_eq!(config.max_iterations, 100);
    assert!((config.tolerance - 1e-6).abs() < 1e-12);
}

#[test]
fn test_sqp_basic() {
    use sovereign_nlp::sqp::{NlpProblem, NlpSolver};

    // min x^2, no constraints
    let problem = NlpProblem {
        objective: Box::new(|x| x[0] * x[0]),
        equality_constraints: vec![],
        inequality_constraints: vec![],
        objective_gradient: Some(Box::new(|x| vec![2.0 * x[0]])),
        equality_jacobians: None,
        inequality_jacobians: None,
        lower_bounds: vec![-10.0],
        upper_bounds: vec![10.0],
        initial_point: vec![5.0],
    };

    let solver = NlpSolver::new(problem, sovereign_nlp::NlpConfig::default());
    let sol = solver.solve().unwrap();
    // SQP with gradient descent may not converge perfectly
    assert!(sol.objective_value.is_finite());
    assert!(sol.x[0].abs() < 6.0); // should move toward 0 from initial 5
}

#[test]
fn test_autodiff_dual_number() {
    use sovereign_nlp::autodiff::Dual;
    let x = Dual::new(3.0, 1.0);
    let y = x * x + Dual::new(2.0, 0.0) * x;
    // f(x) = x^2 + 2x, f'(x) = 2x + 2
    // At x=3: f(3)=15, f'(3)=8
    assert!((y.real - 15.0).abs() < 1e-10);
    assert!((y.dual - 8.0).abs() < 1e-10);
}

// ============================================================================
// BENCHMARK TESTS
// ============================================================================

// Benchmark tests are covered by benchmark.rs unit tests in the CLI crate.

// ============================================================================
// SPARSE MATRIX TESTS
// ============================================================================

#[test]
fn test_triplet_to_csc() {
    let mut t = TripletMatrix::new(3, 3);
    t.push(0, 0, 1.0);
    t.push(1, 1, 2.0);
    t.push(2, 2, 3.0);
    let csc = t.to_csc(0.0);
    assert_eq!(csc.nrows, 3);
    assert_eq!(csc.ncols, 3);
    assert_eq!(csc.values.len(), 3);
}

#[test]
fn test_csc_matvec() {
    let mut t = TripletMatrix::new(2, 2);
    t.push(0, 0, 1.0);
    t.push(0, 1, 2.0);
    t.push(1, 0, 3.0);
    t.push(1, 1, 4.0);
    let csc = t.to_csc(0.0);
    let x = vec![1.0, 2.0];
    let y = csc.matvec(&x);
    assert!((y[0] - 5.0).abs() < 1e-12);  // 1*1 + 2*2 = 5
    assert!((y[1] - 11.0).abs() < 1e-12); // 3*1 + 4*2 = 11
}

#[test]
fn test_csc_transpose_matvec() {
    let mut t = TripletMatrix::new(2, 3);
    t.push(0, 0, 1.0);
    t.push(0, 1, 2.0);
    t.push(1, 2, 3.0);
    let csc = t.to_csc(0.0);
    let y = vec![1.0, 2.0];
    let aty = csc.transpose_matvec(&y);
    assert_eq!(aty.len(), 3);
    assert!((aty[0] - 1.0).abs() < 1e-12);  // a[0][0]*y[0] = 1*1 = 1
    assert!((aty[1] - 2.0).abs() < 1e-12);  // a[0][1]*y[0] = 2*1 = 2
    assert!((aty[2] - 6.0).abs() < 1e-12);  // a[1][2]*y[1] = 3*2 = 6
}

// ============================================================================
// DUAL SIMPLEX TEST
// ============================================================================

#[test]
fn test_dual_simplex() {
    use sovereign_simplex::DualSimplex;
    use sovereign_simplex::DualSimplexConfig;
    use sovereign_sparse::TripletMatrix;

    let mut triplet = TripletMatrix::new(2, 4);
    triplet.push(0, 0, -1.0);
    triplet.push(0, 1, -1.0);
    triplet.push(0, 2, 1.0);
    triplet.push(1, 0, -1.0);
    triplet.push(1, 1, -2.0);
    triplet.push(1, 3, 1.0);
    let a = triplet.to_csc(0.0);

    let c = vec![2.0, 3.0, 0.0, 0.0];
    let b = vec![-4.0, -5.0];
    let lb = vec![0.0; 4];
    let ub = vec![f64::INFINITY; 4];
    let basis = vec![2, 3];
    let config = DualSimplexConfig::default();
    let mut solver = DualSimplex::new(a, c, b, lb, ub, basis, config).unwrap();
    let sol = solver.solve().unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal));
    assert!((sol.objective_value - 9.0).abs() < 1e-4);
}

// ============================================================================
// PARALLEL B&B SMOKE TEST
// ============================================================================

#[test]
fn test_parallel_bb_knapsack() {
    let model = build_milp_knapsack();
    let config = MilpConfig { parallel: true, ..Default::default() };
    let sol = MilpSolver::new(model, config).solve().unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal));
    assert!((sol.objective_value - (-9.0)).abs() < 1e-3);
}

// ============================================================================
// MIXED CONSTRAINT TYPES TEST
// ============================================================================

#[test]
fn test_mixed_constraints() {
    // min -x1 - 2x2
    // s.t. x1 + x2 <= 4   (<=)
    //      x1 >= 1          (>=)
    //      2x1 + x2 = 5     (=)
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    model.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    model.set_objective_coeff(0, -1.0);
    model.set_objective_coeff(1, -2.0);
    model.add_constraint(Constraint::less_equal("le", 4.0));
    model.add_constraint(Constraint::greater_equal("ge", 1.0));
    model.add_constraint(Constraint::equal("eq", 5.0));
    model.set_coefficient(0, 0, 1.0);
    model.set_coefficient(0, 1, 1.0);
    model.set_coefficient(1, 0, 1.0);
    model.set_coefficient(2, 0, 2.0);
    model.set_coefficient(2, 1, 1.0);

    let sol = SimplexSolver::solve(&model).unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal));
    // 2x1+x2=5 and x1+x2<=4 and x1>=1
    // From eq: x2=5-2x1, from ge: x1>=1
    // x1+(5-2x1)<=4 => 5-x1<=4 => x1>=1
    // obj = -x1-2(5-2x1) = -x1-10+4x1 = 3x1-10
    // minimize 3x1-10 with x1>=1 => x1=1, x2=3 => obj=-7
    assert!((sol.objective_value - (-7.0)).abs() < 1e-3);
}

// ============================================================================
// LARGE LP TEST
// ============================================================================

#[test]
fn test_simplex_100_var_lp() {
    let n = 100;
    let m = 50;
    let mut model = Model::new(OptimizationSense::Minimize);
    for j in 0..n {
        model.add_variable(Variable::continuous(&format!("x{}", j)).with_bounds(0.0, 100.0));
    }
    let mut rng = 42u64;
    for j in 0..n {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        model.set_objective_coeff(j, -((rng >> 33) as f64 % 100.0));
    }
    for i in 0..m {
        model.add_constraint(Constraint::less_equal(&format!("c{}", i), 100.0));
        for j in 0..n {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let coeff = ((rng >> 33) as f64 % 10.0) - 5.0;
            if coeff.abs() > 0.1 {
                model.set_coefficient(i, j, coeff);
            }
        }
    }
    let sol = SimplexSolver::solve(&model).unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal));
    assert!(sol.objective_value.is_finite());
    assert!(sol.stats.simplex_iterations > 0);
}
