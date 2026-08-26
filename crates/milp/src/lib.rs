//! # Sovereign MILP
//!
//! Mixed-Integer Linear Programming solver using Branch-and-Cut,
//! cutting planes, primal heuristics, and advanced node selection.

pub mod cuts;
pub mod heuristics;
pub mod parallel_bb;

use cuts::{knapsack_cover_cut, mir_cut, CutPool};
use heuristics::{feasibility_pump, rins_heuristic, simple_rounding};
use sovereign_core::{Constraint, ConstraintSense, Model, SolutionStatus, SolverResult, SolverSolution, SolverStats};
use sovereign_simplex::SimplexSolver;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::Arc;
use std::time::Instant;

/// Callback event during MILP solve.
pub enum CallbackEvent {
    /// A new integer feasible solution was found.
    IncumbentFound { objective: f64, solution: Vec<f64> },
    /// A node was explored.
    NodeExplored { node_count: usize, lower_bound: f64, upper_bound: f64 },
    /// Cuts were generated.
    CutsGenerated { num_cuts: usize },
    /// Solve is about to terminate.
    SolveComplete { status: SolutionStatus, objective: f64 },
}

/// Callback function type: called with the event and can return false to abort.
pub type SolveCallback = dyn Fn(&CallbackEvent) -> bool + Send + Sync;

/// Configuration for the MIP solver.
#[derive(Debug, Clone)]
pub struct MilpConfig {
    /// Maximum number of B&B nodes.
    pub max_nodes: usize,
    /// Maximum wall-clock time in seconds.
    pub time_limit_secs: u64,
    /// Absolute gap tolerance for termination.
    pub absolute_gap: f64,
    /// Relative gap tolerance for termination.
    pub relative_gap: f64,
    /// Enable cutting planes.
    pub enable_cuts: bool,
    /// Maximum number of cuts per round.
    pub max_cuts_per_round: usize,
    /// Enable primal heuristics.
    pub enable_heuristics: bool,
    /// Use parallel branch-and-bound.
    pub parallel: bool,
}

impl Default for MilpConfig {
    fn default() -> Self {
        Self {
            max_nodes: 50_000,
            time_limit_secs: 3600,
            absolute_gap: 1e-6,
            relative_gap: 1e-4,
            enable_cuts: true,
            max_cuts_per_round: 50,
            enable_heuristics: true,
            parallel: false,
        }
    }
}

/// Node in the B&B tree.
#[derive(Debug, Clone)]
struct BbNode {
    /// Node index.
    #[allow(dead_code)]
    index: usize,
    /// Variable bounds (lower, upper) at this node.
    bounds: Vec<(f64, f64)>,
    /// LP relaxation objective value (lower bound for min).
    lp_objective: f64,
    /// Depth in the tree.
    depth: usize,
}

impl PartialEq for BbNode {
    fn eq(&self, other: &Self) -> bool {
        self.lp_objective == other.lp_objective
    }
}

impl Eq for BbNode {}

impl PartialOrd for BbNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for BbNode {
    // Best-first: lowest LP objective first (for minimization)
    fn cmp(&self, other: &Self) -> Ordering {
        other.lp_objective.partial_cmp(&self.lp_objective).unwrap_or(Ordering::Equal)
    }
}

/// Branch-and-Cut MIP solver.
pub struct MilpSolver {
    model: Model,
    config: MilpConfig,
    #[allow(dead_code)]
    callback: Option<Arc<SolveCallback>>,
}

impl MilpSolver {
    /// Create a new MIP solver.
    pub fn new(model: Model, config: MilpConfig) -> Self {
        Self { model, config, callback: None }
    }

    /// Create a new MIP solver with a callback.
    pub fn with_callback(model: Model, config: MilpConfig, callback: Arc<SolveCallback>) -> Self {
        Self { model, config, callback: Some(callback) }
    }

    /// Solve the MIP.
    pub fn solve(&self) -> SolverResult<SolverSolution> {
        let start = Instant::now();

        if !self.model.is_mip() {
            // No integer variables — solve as continuous LP
            return SimplexSolver::solve(&self.model);
        }

        // Use parallel B&B if configured
        if self.config.parallel {
            return parallel_bb::solve_parallel(&self.model, &self.config);
        }

        let n = self.model.num_vars();
        let m = self.model.num_constraints();

        log::info!(
            "Starting B&C: {} vars ({} integer), {} constraints",
            n,
            self.model.num_integer_vars(),
            m
        );

        // --- 1. Root Node LP Solve & Cutting Plane Rounds ---
        let mut root_model = self.model.clone();
        let mut cut_pool = CutPool::new(self.config.max_cuts_per_round * 4);

        let mut root_lp = SimplexSolver::solve(&root_model)?;
        if matches!(root_lp.status, SolutionStatus::Infeasible) {
            return Ok(SolverSolution::infeasible(SolverStats {
                wall_time: start.elapsed(),
                ..Default::default()
            }));
        }

        let mut root_obj = root_lp.objective_value;

        // Cutting plane loop at root node
        if self.config.enable_cuts {
            for _round in 0..3 {
                let x = &root_lp.variable_values;
                let mut cuts_added = 0;

                // 1. Knapsack cover cuts
                for (i, con) in root_model.constraints.iter().enumerate() {
                    if con.sense == ConstraintSense::LessEqual {
                        let row_coeffs: Vec<(usize, f64)> = root_model.triplets.iter()
                            .filter(|&&(r, _, _)| r == i)
                            .map(|&(_, c, val)| (c, val))
                            .collect();

                        if let Some(cut) = knapsack_cover_cut(&row_coeffs, con.rhs) {
                            if cuts::cut_separates(&cut, x, 1e-4) {
                                cut_pool.add_cut(cut);
                                cuts_added += 1;
                            }
                        }
                    }
                }

                // 2. MIR cuts
                let int_cols: Vec<bool> = root_model.variables.iter().map(|v| v.is_integer()).collect();
                for (i, con) in root_model.constraints.iter().enumerate() {
                    let row_coeffs: Vec<(usize, f64)> = root_model.triplets.iter()
                        .filter(|&&(r, _, _)| r == i)
                        .map(|&(_, c, val)| (c, val))
                        .collect();

                    if let Some(cut) = mir_cut(&row_coeffs, con.rhs, &int_cols) {
                        if cuts::cut_separates(&cut, x, 1e-4) {
                            cut_pool.add_cut(cut);
                            cuts_added += 1;
                        }
                    }
                }

                if cuts_added == 0 {
                    break;
                }

                // Add cuts to root model
                let current_con_count = root_model.num_constraints();
                for (k, cut) in cut_pool.cuts().iter().enumerate() {
                    let con_name = format!("cut_{}_{}", current_con_count, k);
                    root_model.add_constraint(Constraint::less_equal(con_name, cut.rhs));
                    let new_con_idx = root_model.num_constraints() - 1;
                    for &(col, coeff) in &cut.coefficients {
                        root_model.set_coefficient(new_con_idx, col, coeff);
                    }
                }

                // Re-solve strengthened LP
                if let Ok(new_lp) = SimplexSolver::solve(&root_model) {
                    if matches!(new_lp.status, SolutionStatus::Optimal) {
                        root_lp = new_lp;
                        root_obj = root_lp.objective_value;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
        }

        let mut upper_bound = f64::INFINITY;
        let lower_bound = root_obj;
        let mut best_integer_solution: Option<Vec<f64>> = None;

        // Check if root LP solution is already integer-feasible
        if self.check_integrality(&root_lp.variable_values) {
            return Ok(SolverSolution {
                status: SolutionStatus::Optimal,
                objective_value: root_obj,
                variable_values: root_lp.variable_values,
                dual_values: None,
                stats: SolverStats {
                    wall_time: start.elapsed(),
                    bb_nodes_explored: 1,
                    ..Default::default()
                },
            });
        }

        // --- 2. Root Primal Heuristics ---
        if self.config.enable_heuristics {
            if let Some(heur) = simple_rounding(&root_model, &root_lp.variable_values) {
                if heur.objective < upper_bound {
                    upper_bound = heur.objective;
                    best_integer_solution = Some(heur.solution);
                }
            }

            if let Some(heur) = feasibility_pump(&root_model, &root_lp.variable_values, 10) {
                if heur.objective < upper_bound {
                    upper_bound = heur.objective;
                    best_integer_solution = Some(heur.solution);
                }
            }
        }

        // --- 3. Branch-and-Bound Tree Search ---
        let initial_bounds: Vec<(f64, f64)> = root_model.variables.iter()
            .map(|v| (v.lower, v.upper))
            .collect();

        let mut queue = BinaryHeap::new();
        queue.push(BbNode {
            index: 0,
            bounds: initial_bounds,
            lp_objective: root_obj,
            depth: 0,
        });

        let mut nodes_explored = 0;

        while let Some(node) = queue.pop() {
            nodes_explored += 1;

            if nodes_explored > self.config.max_nodes {
                log::warn!("Max B&B nodes reached: {}", self.config.max_nodes);
                break;
            }
            if start.elapsed().as_secs() > self.config.time_limit_secs {
                log::warn!("B&B time limit reached");
                break;
            }

            // Pruning by bound
            if node.lp_objective >= upper_bound - self.config.absolute_gap {
                continue;
            }

            // Build node model with current bounds
            let mut node_model = root_model.clone();
            for (j, &(lb, ub)) in node.bounds.iter().enumerate() {
                if j < node_model.variables.len() {
                    node_model.variables[j].lower = lb;
                    node_model.variables[j].upper = ub;
                }
            }

            // Solve node LP relaxation
            let node_lp = match SimplexSolver::solve(&node_model) {
                Ok(sol) => sol,
                Err(_) => continue, // Infeasible node -> Prune by infeasibility
            };

            if matches!(node_lp.status, SolutionStatus::Infeasible) {
                continue; // Prune by infeasibility
            }

            let node_obj = node_lp.objective_value;
            if node_obj >= upper_bound - self.config.absolute_gap {
                continue; // Prune by bound
            }

            let x = &node_lp.variable_values;

            // Check integrality
            if self.check_integrality(x) {
                if node_obj < upper_bound {
                    upper_bound = node_obj;
                    best_integer_solution = Some(x.clone());
                    log::info!("New best integer solution: obj={:.6}", upper_bound);
                }
                continue; // Prune by integrality
            }

            // Heuristics periodically
            if self.config.enable_heuristics && nodes_explored % 20 == 0 {
                if let Some(ref inc) = best_integer_solution {
                    if let Some(heur) = rins_heuristic(&node_model, x, inc, 1e-4) {
                        if heur.objective < upper_bound {
                            upper_bound = heur.objective;
                            best_integer_solution = Some(heur.solution);
                        }
                    }
                }
            }

            // Select branching variable (most fractional integer variable)
            if let Some(branch_var) = self.select_branching_variable(x) {
                let frac_val = x[branch_var];
                let (current_lb, current_ub) = node.bounds[branch_var];

                // Left child: x[branch_var] <= floor(frac_val)
                let left_upper = frac_val.floor();
                if left_upper >= current_lb - 1e-8 {
                    let mut left_bounds = node.bounds.clone();
                    left_bounds[branch_var].1 = left_upper.min(current_ub);

                    queue.push(BbNode {
                        index: nodes_explored * 2,
                        bounds: left_bounds,
                        lp_objective: node_obj,
                        depth: node.depth + 1,
                    });
                }

                // Right child: x[branch_var] >= ceil(frac_val)
                let right_lower = frac_val.ceil();
                if right_lower <= current_ub + 1e-8 {
                    let mut right_bounds = node.bounds.clone();
                    right_bounds[branch_var].0 = right_lower.max(current_lb);

                    queue.push(BbNode {
                        index: nodes_explored * 2 + 1,
                        bounds: right_bounds,
                        lp_objective: node_obj,
                        depth: node.depth + 1,
                    });
                }
            }
        }

        let elapsed = start.elapsed();
        let (status, objective, values) = if let Some(sol) = best_integer_solution {
            (SolutionStatus::Optimal, upper_bound, sol)
        } else if root_lp.status == SolutionStatus::Infeasible {
            (SolutionStatus::Infeasible, f64::NAN, vec![])
        } else {
            (SolutionStatus::Feasible, lower_bound, root_lp.variable_values)
        };

        Ok(SolverSolution {
            status,
            objective_value: objective,
            variable_values: values,
            dual_values: None,
            stats: SolverStats {
                wall_time: elapsed,
                bb_nodes_explored: nodes_explored,
                ..Default::default()
            },
        })
    }

    /// Check if all integer variables have integer values.
    fn check_integrality(&self, x: &[f64]) -> bool {
        for (j, var) in self.model.variables.iter().enumerate() {
            if var.is_integer() && j < x.len() {
                let val = x[j];
                let dist = (val - val.round()).abs();
                if dist > 1e-5 {
                    return false;
                }
            }
        }
        true
    }

    /// Select branching variable: choose integer variable closest to 0.5 (most fractional).
    fn select_branching_variable(&self, x: &[f64]) -> Option<usize> {
        let mut best_var = None;
        let mut best_dist = 0.0f64;

        for (j, var) in self.model.variables.iter().enumerate() {
            if var.is_integer() && j < x.len() {
                let val = x[j];
                let frac = val - val.floor();
                let dist = frac.min(1.0 - frac);

                if dist > 1e-4 && dist > best_dist {
                    best_dist = dist;
                    best_var = Some(j);
                }
            }
        }

        best_var
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sovereign_core::{OptimizationSense, Variable};

    #[test]
    fn test_milp_knapsack() {
        // max 5 x1 + 4 x2 + 3 x3  =>  min -5 x1 - 4 x2 - 3 x3
        // s.t. 2 x1 + 3 x2 + x3 <= 5
        //      x1, x2, x3 in {0, 1}
        // Optimal: x1 = 1, x3 = 1, x2 = 0 => obj = -8.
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

        let solver = MilpSolver::new(model, MilpConfig::default());
        let sol = solver.solve().unwrap();
        println!("MILP knapsack test: status={:?}, obj={}, x={:?}", sol.status, sol.objective_value, sol.variable_values);

        assert!(matches!(sol.status, SolutionStatus::Optimal));
        assert!((sol.objective_value - (-9.0)).abs() < 1e-4);
        assert!((sol.variable_values[0] - 1.0).abs() < 1e-4);
        assert!((sol.variable_values[1] - 1.0).abs() < 1e-4);
        assert!((sol.variable_values[2] - 0.0).abs() < 1e-4);
    }
}
