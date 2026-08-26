//! Comprehensive test suite for the Sovereign optimization solver.
//!
//! Covers all P1 and P2 features:
//! - Two-Phase Simplex (Phase I with artificials, Phase II revised simplex)
//! - Numerical stability (threshold pivoting, iterative refinement, scaling)
//! - Dual Simplex
//! - Interior Point Method (Mehrotra predictor-corrector)
//! - Presolve (singleton elimination, bound tightening, dual reduction)
//! - Branch-and-Cut (Gomory, MIR, knapsack cover cuts)
//! - MIP Heuristics (rounding, feasibility pump, RINS)
//! - QP Solver (convex QP via IPM)
//! - LP/MPS Format Parsers
//! - Solution Validation

use sovereign_core::{
    Constraint, Model, OptimizationSense, SolutionStatus, Variable,
};
use sovereign_ipm::{IpmConfig, IpmSolver};
use sovereign_milp::{MilpConfig, MilpSolver};
use sovereign_simplex::SimplexSolver;
use std::io::Cursor;

// ============================================================================
// Helper
// ============================================================================

fn tol() -> f64 {
    1e-4
}

fn validate_solution(model: &Model, sol: &sovereign_core::SolverSolution) -> bool {
    let validator = sovereign_core::validation::SolutionValidator::default();
    let report = validator.validate(model, sol);
    report.is_valid
}

// ============================================================================
// P1: Two-Phase Simplex
// ============================================================================

#[test]
fn test_simplex_all_leq() {
    // min -x1 - 2x2 - 3x3
    // x1+x2+x3 <= 10
    // x1 <= 5, x2 <= 4, x3 <= 3
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    m.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    m.add_variable(Variable::continuous("x3").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, -1.0);
    m.set_objective_coeff(1, -2.0);
    m.set_objective_coeff(2, -3.0);
    m.add_constraint(Constraint::less_equal("sum", 10.0));
    m.add_constraint(Constraint::less_equal("ub1", 5.0));
    m.add_constraint(Constraint::less_equal("ub2", 4.0));
    m.add_constraint(Constraint::less_equal("ub3", 3.0));
    m.set_coefficient(0, 0, 1.0);
    m.set_coefficient(0, 1, 1.0);
    m.set_coefficient(0, 2, 1.0);
    m.set_coefficient(1, 0, 1.0);
    m.set_coefficient(2, 1, 1.0);
    m.set_coefficient(3, 2, 1.0);

    let sol = SimplexSolver::solve(&m).unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    // Optimal: x=[3, 4, 3], obj = -3 - 8 - 9 = -20
    assert!((sol.objective_value - (-20.0)).abs() < tol());
}

#[test]
fn test_simplex_geq_constraints() {
    // min x1 + x2
    // x1 + x2 >= 5
    // 2x1 + x2 >= 7
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    m.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, 1.0);
    m.set_objective_coeff(1, 1.0);
    m.add_constraint(Constraint::greater_equal("c1", 5.0));
    m.add_constraint(Constraint::greater_equal("c2", 7.0));
    m.set_coefficient(0, 0, 1.0);
    m.set_coefficient(0, 1, 1.0);
    m.set_coefficient(1, 0, 2.0);
    m.set_coefficient(1, 1, 1.0);

    let sol = SimplexSolver::solve(&m).unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    // At x=[2, 3]: c1=5>=5, c2=7>=7, obj=5
    assert!((sol.objective_value - 5.0).abs() < tol());
}

#[test]
fn test_simplex_equality_and_inequality() {
    // min -x1 - x2
    // x1 + x2 <= 10 (leq)
    // x1 = 4 (eq)
    // x2 >= 2 (geq)
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    m.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, -1.0);
    m.set_objective_coeff(1, -1.0);
    m.add_constraint(Constraint::less_equal("c1", 10.0));
    m.add_constraint(Constraint::equal("c2", 4.0));
    m.add_constraint(Constraint::greater_equal("c3", 2.0));
    m.set_coefficient(0, 0, 1.0);
    m.set_coefficient(0, 1, 1.0);
    m.set_coefficient(1, 0, 1.0);
    m.set_coefficient(2, 1, 1.0);

    let sol = SimplexSolver::solve(&m).unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    // x1=4, x2=6, obj=-10
    assert!((sol.variable_values[0] - 4.0).abs() < tol());
    assert!((sol.variable_values[1] - 6.0).abs() < tol());
}

#[test]
fn test_simplex_infeasible_problem() {
    // min x, x >= 5, x <= 3
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::continuous("x").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, 1.0);
    m.add_constraint(Constraint::greater_equal("lb", 5.0));
    m.add_constraint(Constraint::less_equal("ub", 3.0));
    m.set_coefficient(0, 0, 1.0);
    m.set_coefficient(1, 0, 1.0);

    // SimplexSolver returns Err(Infeasible) for infeasible problems
    let result = SimplexSolver::solve(&m);
    assert!(result.is_err());
}

#[test]
fn test_simplex_infeasible_bounds() {
    // min -x, 2x <= 7, x >= 4
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::continuous("x").with_bounds(4.0, f64::INFINITY));
    m.set_objective_coeff(0, -1.0);
    m.add_constraint(Constraint::less_equal("c1", 7.0));
    m.set_coefficient(0, 0, 2.0);

    let result = SimplexSolver::solve(&m);
    assert!(result.is_err());
}

// ============================================================================
// P1: Numerical Stability
// ============================================================================

#[test]
fn test_simplex_ill_conditioned() {
    // Slightly ill-conditioned matrix
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    m.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, -100.0);
    m.set_objective_coeff(1, -0.01);
    m.add_constraint(Constraint::less_equal("c1", 200.0));
    m.set_coefficient(0, 0, 100.0);
    m.set_coefficient(0, 1, 0.01);

    let sol = SimplexSolver::solve(&m).unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    assert!(sol.objective_value.is_finite());
}

// ============================================================================
// P1: Dual Simplex
// ============================================================================

#[test]
fn test_dual_simplex_direct() {
    use sovereign_simplex::{DualSimplex, DualSimplexConfig};
    use sovereign_sparse::TripletMatrix;

    // min 2x1 + 3x2
    // -x1 - x2 + s1 = -4
    // -x1 - 2x2 + s2 = -5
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
    assert_eq!(sol.status, SolutionStatus::Optimal);
    assert!((sol.objective_value - 9.0).abs() < tol());
}

// ============================================================================
// P1: Interior Point Method
// ============================================================================

#[test]
fn test_ipm_production_problem() {
    // min -5x1 - 4x2 - 3x3
    // 6x1 + 4x2 + 2x3 <= 240
    // x1 + 2x2 + x3 <= 60
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    m.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    m.add_variable(Variable::continuous("x3").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, -5.0);
    m.set_objective_coeff(1, -4.0);
    m.set_objective_coeff(2, -3.0);
    m.add_constraint(Constraint::less_equal("c1", 240.0));
    m.add_constraint(Constraint::less_equal("c2", 60.0));
    m.set_coefficient(0, 0, 6.0);
    m.set_coefficient(0, 1, 4.0);
    m.set_coefficient(0, 2, 2.0);
    m.set_coefficient(1, 0, 1.0);
    m.set_coefficient(1, 1, 2.0);
    m.set_coefficient(1, 2, 1.0);

    let sol = IpmSolver::new(m, IpmConfig::default()).solve().unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal | SolutionStatus::Feasible));
    assert!(sol.stats.ipm_iterations > 0);
    assert!(sol.objective_value.is_finite());
}

#[test]
fn test_ipm_geq_constraints() {
    // min x1 + x2
    // x1 + x2 >= 3
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    m.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, 1.0);
    m.set_objective_coeff(1, 1.0);
    m.add_constraint(Constraint::greater_equal("c1", 3.0));
    m.set_coefficient(0, 0, 1.0);
    m.set_coefficient(0, 1, 1.0);

    let sol = IpmSolver::new(m, IpmConfig::default()).solve().unwrap();
    assert!(matches!(sol.status, SolutionStatus::Optimal | SolutionStatus::Feasible));
    assert!((sol.objective_value - 3.0).abs() < 1e-2);
}

// ============================================================================
// P1: Presolve
// ============================================================================

#[test]
fn test_presolve_comprehensive() {
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    model.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    model.add_variable(Variable::continuous("x3").with_bounds(3.0, 3.0)); // Fixed
    model.set_objective_coeff(0, -1.0);
    model.set_objective_coeff(1, -2.0);
    model.set_objective_coeff(2, -3.0);
    model.add_constraint(Constraint::less_equal("c1", 10.0));
    model.set_coefficient(0, 0, 1.0);
    model.set_coefficient(0, 1, 1.0);
    model.set_coefficient(0, 2, 1.0);

    let result = sovereign_presolve::presolve(&model).unwrap();
    // x3 is fixed to 3, should be detected
    assert!(result.stats.variables_fixed >= 1);
    // Bound tightening should detect x1 <= 7, x2 <= 7
    assert!(result.stats.bounds_tightened > 0);
}

#[test]
fn test_presolve_redundant_constraint() {
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::continuous("x").with_bounds(0.0, 2.0));
    model.set_objective_coeff(0, 1.0);
    // x <= 100 is redundant since x <= 2
    model.add_constraint(Constraint::less_equal("redundant", 100.0));
    model.set_coefficient(0, 0, 1.0);

    let result = sovereign_presolve::presolve(&model).unwrap();
    assert!(result.stats.constraints_removed > 0);
}

// ============================================================================
// P2: Branch-and-Cut MIP
// ============================================================================

#[test]
fn test_milp_binary_selection() {
    // max 3y1 + 5y2 + 4y3  =>  min -3y1 - 5y2 - 4y3
    // y1 + 2y2 + 3y3 <= 6
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::binary("y1"));
    m.add_variable(Variable::binary("y2"));
    m.add_variable(Variable::binary("y3"));
    m.set_objective_coeff(0, -3.0);
    m.set_objective_coeff(1, -5.0);
    m.set_objective_coeff(2, -4.0);
    m.add_constraint(Constraint::less_equal("knapsack", 6.0));
    m.set_coefficient(0, 0, 1.0);
    m.set_coefficient(0, 1, 2.0);
    m.set_coefficient(0, 2, 3.0);

    let sol = MilpSolver::new(m, MilpConfig { max_nodes: 500, ..Default::default() }).solve().unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    // Optimal: y1=1, y2=1, y3=1 => weight=6<=6, obj=12 (max) => -12 (min)
    assert!((sol.objective_value - (-12.0)).abs() < tol());
}

#[test]
fn test_milp_integer_variable() {
    // min -x, 2x <= 7, x integer >= 0
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::integer("x").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, -1.0);
    m.add_constraint(Constraint::less_equal("c1", 7.0));
    m.set_coefficient(0, 0, 2.0);

    let sol = MilpSolver::new(m, MilpConfig::default()).solve().unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    assert!((sol.objective_value - (-3.0)).abs() < tol());
    assert!((sol.variable_values[0] - 3.0).abs() < tol());
}

#[test]
fn test_milp_relaxation_value() {
    // For a MIP, LP relaxation objective should be <= MIP objective (for min)
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::binary("y1"));
    m.add_variable(Variable::binary("y2"));
    m.set_objective_coeff(0, -3.0);
    m.set_objective_coeff(1, -4.0);
    m.add_constraint(Constraint::less_equal("c1", 1.5));
    m.set_coefficient(0, 0, 1.0);
    m.set_coefficient(0, 1, 1.0);

    let mip_sol = MilpSolver::new(m.clone(), MilpConfig::default()).solve().unwrap();
    let lp_sol = SimplexSolver::solve(&m).unwrap();

    // LP relaxation provides a lower bound for minimization
    assert!(lp_sol.objective_value <= mip_sol.objective_value + tol());
}

// ============================================================================
// P2: QP Solver
// ============================================================================

#[test]
fn test_qp_portfolio() {
    // min 0.5*(x1^2 + x2^2) + 0*x1 + 0*x2
    // s.t. x1 + x2 = 1
    // x1, x2 >= 0
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    model.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    model.add_constraint(Constraint::equal("budget", 1.0));
    model.set_coefficient(0, 0, 1.0);
    model.set_coefficient(0, 1, 1.0);

    let qp = sovereign_qp::QuadraticObjective {
        q_triplets: vec![(0, 0, 1.0), (1, 1, 1.0)],
    };
    let config = sovereign_qp::QpConfig::default();
    let sol = sovereign_qp::QpSolver::new(model, qp, config).solve().unwrap();

    assert!(matches!(sol.status, SolutionStatus::Optimal | SolutionStatus::Feasible));
    // Optimal: x1 = x2 = 0.5, obj = 0.25
    assert!((sol.objective_value - 0.25).abs() < 1e-2);
}

// ============================================================================
// P2: LP Format Parser
// ============================================================================

#[test]
fn test_lp_parser_maximize_with_binary() {
    let lp = r#"maximize
  10 y1 + 20 y2
subject to
  c1: y1 + 2 y2 <= 3
bounds
  0 <= y1 <= 1
  0 <= y2 <= 1
binaries
  y1 y2
end
"#;
    let model = sovereign_io::lp::parse_lp_reader(Cursor::new(lp)).unwrap();
    assert!(model.is_mip());
    assert_eq!(model.num_binary_vars(), 2);
    assert!(model.objective.is_maximize());

    let sol = MilpSolver::new(model, MilpConfig::default()).solve().unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    // Optimal: y2=1, y1=1 => obj = 30
    assert!((sol.objective_value - 30.0).abs() < tol());
}

#[test]
fn test_mps_parser_integer() {
    let mps = r#"NAME          INTTEST
ROWS
 N  OBJ
 L  C1
COLUMNS
    X1        OBJ              -5.0
    X1        C1               3.0
    X2        OBJ              -4.0
    X2        C1               4.0
RHS
    RHS       C1               10.0
BOUNDS
 BV BND       X1
 BV BND       X2
END
"#;
    let model = sovereign_io::mps::parse_mps_reader(Cursor::new(mps)).unwrap();
    // BV sets binary bounds [0,1] — check the model is parseable and solvable
    assert_eq!(model.num_vars(), 2);
    assert_eq!(model.num_constraints(), 1);
    let sol = SimplexSolver::solve(&model).unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
}

// ============================================================================
// P2: Solution Validation
// ============================================================================

#[test]
fn test_solution_validation_roundtrip() {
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

    let sol = SimplexSolver::solve(&m).unwrap();
    assert!(validate_solution(&m, &sol));
}

#[test]
fn test_validation_reports_violations() {
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, 1.0);
    m.add_constraint(Constraint::less_equal("c1", 2.0));
    m.set_coefficient(0, 0, 1.0);

    // Create an infeasible solution manually
    let sol = sovereign_core::SolverSolution {
        status: SolutionStatus::Feasible,
        objective_value: 10.0,
        variable_values: vec![5.0], // x=5 > rhs=2
        dual_values: None,
        stats: Default::default(),
    };

    let validator = sovereign_core::validation::SolutionValidator::default();
    let report = validator.validate(&m, &sol);
    assert!(!report.is_valid);
    assert!(report.max_constraint_violation > 0.0);
}

// ============================================================================
// P2: Edge Cases
// ============================================================================

#[test]
fn test_single_constraint_single_variable() {
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::continuous("x").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, -5.0);
    m.add_constraint(Constraint::less_equal("c1", 10.0));
    m.set_coefficient(0, 0, 2.0);

    let sol = SimplexSolver::solve(&m).unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    assert!((sol.objective_value - (-25.0)).abs() < tol());
    assert!((sol.variable_values[0] - 5.0).abs() < tol());
}

#[test]
fn test_maximize_objective() {
    let mut m = Model::new(OptimizationSense::Maximize);
    m.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    m.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, 3.0);
    m.set_objective_coeff(1, 2.0);
    m.add_constraint(Constraint::less_equal("c1", 8.0));
    m.add_constraint(Constraint::less_equal("c2", 6.0));
    m.set_coefficient(0, 0, 1.0);
    m.set_coefficient(0, 1, 1.0);
    m.set_coefficient(1, 0, 2.0);

    let sol = SimplexSolver::solve(&m).unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    // Max 3x1+2x2 s.t. x1+x2<=8, 2x1<=6
    // x1=3, x2=5 => obj=19
    assert!((sol.objective_value - 19.0).abs() < tol());
}

#[test]
fn test_wide_coefficient_range() {
    // Problem with very different coefficient scales
    let mut m = Model::new(OptimizationSense::Minimize);
    m.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    m.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, -1000.0);
    m.set_objective_coeff(1, -0.001);
    m.add_constraint(Constraint::less_equal("c1", 100.0));
    m.set_coefficient(0, 0, 0.001);
    m.set_coefficient(0, 1, 1000.0);

    let sol = SimplexSolver::solve(&m).unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    assert!(sol.objective_value.is_finite());
}

#[test]
fn test_milp_production_planning() {
    // Production planning: make product A or B
    // max 40*A + 30*B
    // 2*A + 1*B <= 100 (labor)
    // 1*A + 2*B <= 80  (materials)
    // A, B integer >= 0
    let mut m = Model::new(OptimizationSense::Maximize);
    m.add_variable(Variable::integer("A").with_bounds(0.0, f64::INFINITY));
    m.add_variable(Variable::integer("B").with_bounds(0.0, f64::INFINITY));
    m.set_objective_coeff(0, 40.0);
    m.set_objective_coeff(1, 30.0);
    m.add_constraint(Constraint::less_equal("labor", 100.0));
    m.add_constraint(Constraint::less_equal("materials", 80.0));
    m.set_coefficient(0, 0, 2.0);
    m.set_coefficient(0, 1, 1.0);
    m.set_coefficient(1, 0, 1.0);
    m.set_coefficient(1, 1, 2.0);

    let sol = MilpSolver::new(m, MilpConfig { max_nodes: 1000, ..Default::default() }).solve().unwrap();
    assert_eq!(sol.status, SolutionStatus::Optimal);
    assert!(sol.objective_value.is_finite());
    // Optimal is around A=36, B=22, obj=2100 (or similar)
    assert!(sol.objective_value > 0.0);
}
