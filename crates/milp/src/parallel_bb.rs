//! Parallel Branch-and-Bound with Rayon work-stealing.
//!
//! Explores the B&B tree using multiple threads with automatic work stealing.
//! Uses atomic operations for thread-safe upper bound tracking.

use crate::cuts::{knapsack_cover_cut, mir_cut, CutPool};
use crate::heuristics::{feasibility_pump, rins_heuristic, simple_rounding};
use crate::MilpConfig;
use rayon::prelude::*;
use sovereign_core::{Constraint, ConstraintSense, Model, SolutionStatus, SolverResult, SolverSolution, SolverStats};
use sovereign_simplex::SimplexSolver;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Thread-safe upper bound tracker using atomic u64 bits.
struct UpperBound {
    value: AtomicUsize,
}

impl UpperBound {
    fn new(initial: f64) -> Self {
        Self {
            value: AtomicUsize::new(initial.to_bits() as usize),
        }
    }

    fn load(&self) -> f64 {
        f64::from_bits(self.value.load(Ordering::Relaxed) as u64)
    }

    /// Try to update the upper bound. Returns true if this thread won.
    fn try_update(&self, new_val: f64) -> bool {
        let new_bits = new_val.to_bits() as usize;
        let mut current = self.value.load(Ordering::Relaxed);
        loop {
            let current_val = f64::from_bits(current as u64);
            if new_val >= current_val {
                return false;
            }
            match self.value.compare_exchange_weak(
                current,
                new_bits,
                Ordering::SeqCst,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(actual) => current = actual,
            }
        }
    }
}

/// A B&B node for parallel exploration.
#[derive(Debug, Clone)]
struct ParBbNode {
    bounds: Vec<(f64, f64)>,
    lp_objective: f64,
    depth: usize,
}

impl PartialEq for ParBbNode {
    fn eq(&self, other: &Self) -> bool {
        self.lp_objective == other.lp_objective
    }
}

impl Eq for ParBbNode {}

impl PartialOrd for ParBbNode {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ParBbNode {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other.lp_objective.partial_cmp(&self.lp_objective).unwrap_or(std::cmp::Ordering::Equal)
    }
}

/// Shared state for parallel B&B.
struct ParBbState {
    upper_bound: UpperBound,
    best_solution: Mutex<Option<Vec<f64>>>,
    nodes_explored: AtomicUsize,
    config: MilpConfig,
    start_time: Instant,
    stop_flag: AtomicBool,
}

impl ParBbState {
    fn should_stop(&self) -> bool {
        if self.stop_flag.load(Ordering::Relaxed) {
            return true;
        }
        if self.nodes_explored.load(Ordering::Relaxed) > self.config.max_nodes {
            return true;
        }
        if self.start_time.elapsed().as_secs() > self.config.time_limit_secs {
            return true;
        }
        false
    }
}

/// Solve the MIP using parallel Branch-and-Bound with rayon work-stealing.
pub fn solve_parallel(
    model: &Model,
    config: &MilpConfig,
) -> SolverResult<SolverSolution> {
    let start = Instant::now();

    if !model.is_mip() {
        return SimplexSolver::solve(model);
    }

    // --- Root node solve ---
    let mut root_model = model.clone();
    let mut cut_pool = CutPool::new(config.max_cuts_per_round * 4);

    let mut root_lp = SimplexSolver::solve(&root_model)?;
    if matches!(root_lp.status, SolutionStatus::Infeasible) {
        return Ok(SolverSolution::infeasible(SolverStats {
            wall_time: start.elapsed(),
            ..Default::default()
        }));
    }

    let mut root_obj = root_lp.objective_value;

    // Root cutting plane rounds
    if config.enable_cuts {
        for _round in 0..3 {
            let x = &root_lp.variable_values;
            let mut cuts_added = 0;

            for (i, con) in root_model.constraints.iter().enumerate() {
                if con.sense == ConstraintSense::LessEqual {
                    let row_coeffs: Vec<(usize, f64)> = root_model.triplets.iter()
                        .filter(|&&(r, _, _)| r == i)
                        .map(|&(_, c, val)| (c, val))
                        .collect();
                    if let Some(cut) = knapsack_cover_cut(&row_coeffs, con.rhs) {
                        if crate::cuts::cut_separates(&cut, x, 1e-4) {
                            cut_pool.add_cut(cut);
                            cuts_added += 1;
                        }
                    }
                }
            }

            let int_cols: Vec<bool> = root_model.variables.iter().map(|v| v.is_integer()).collect();
            for (i, con) in root_model.constraints.iter().enumerate() {
                let row_coeffs: Vec<(usize, f64)> = root_model.triplets.iter()
                    .filter(|&&(r, _, _)| r == i)
                    .map(|&(_, c, val)| (c, val))
                    .collect();
                if let Some(cut) = mir_cut(&row_coeffs, con.rhs, &int_cols) {
                    if crate::cuts::cut_separates(&cut, x, 1e-4) {
                        cut_pool.add_cut(cut);
                        cuts_added += 1;
                    }
                }
            }

            if cuts_added == 0 { break; }

            let current_con_count = root_model.num_constraints();
            for (k, cut) in cut_pool.cuts().iter().enumerate() {
                let con_name = format!("cut_{}_{}", current_con_count, k);
                root_model.add_constraint(Constraint::less_equal(con_name, cut.rhs));
                let new_idx = root_model.num_constraints() - 1;
                for &(col, coeff) in &cut.coefficients {
                    root_model.set_coefficient(new_idx, col, coeff);
                }
            }

            if let Ok(new_lp) = SimplexSolver::solve(&root_model) {
                if matches!(new_lp.status, SolutionStatus::Optimal) {
                    root_lp = new_lp;
                    root_obj = root_lp.objective_value;
                } else { break; }
            } else { break; }
        }
    }

    let mut upper_bound = f64::INFINITY;
    let lower_bound = root_obj;
    let mut best_solution: Option<Vec<f64>> = None;

    if check_integrality(model, &root_lp.variable_values) {
        return Ok(SolverSolution {
            status: SolutionStatus::Optimal,
            objective_value: root_obj,
            variable_values: root_lp.variable_values,
            dual_values: None,
            stats: SolverStats { wall_time: start.elapsed(), bb_nodes_explored: 1, ..Default::default() },
        });
    }

    // Root heuristics
    if config.enable_heuristics {
        if let Some(heur) = simple_rounding(&root_model, &root_lp.variable_values) {
            if heur.objective < upper_bound {
                upper_bound = heur.objective;
                best_solution = Some(heur.solution);
            }
        }
        if let Some(heur) = feasibility_pump(&root_model, &root_lp.variable_values, 10) {
            if heur.objective < upper_bound {
                upper_bound = heur.objective;
                best_solution = Some(heur.solution);
            }
        }
    }

    let state = Arc::new(ParBbState {
        upper_bound: UpperBound::new(upper_bound),
        best_solution: Mutex::new(best_solution),
        nodes_explored: AtomicUsize::new(0),
        config: config.clone(),
        start_time: start,
        stop_flag: AtomicBool::new(false),
    });

    // --- Parallel BFS exploration ---
    let initial_bounds: Vec<(f64, f64)> = root_model.variables.iter()
        .map(|v| (v.lower, v.upper))
        .collect();

    let mut frontier = BinaryHeap::new();
    frontier.push(ParBbNode { bounds: initial_bounds, lp_objective: root_obj, depth: 0 });

    // Process nodes in batches using rayon
    let batch_size = 64; // Process this many nodes per parallel batch
    let mut total_nodes = 0usize;

    while !frontier.is_empty() && !state.should_stop() {
        // Collect a batch of nodes to process
        let mut batch = Vec::new();
        for _ in 0..batch_size {
            if let Some(node) = frontier.pop() {
                if node.lp_objective < state.upper_bound.load() - config.absolute_gap {
                    batch.push(node);
                }
            } else {
                break;
            }
        }

        if batch.is_empty() { break; }

        // Process batch in parallel
        let results: Vec<Vec<ParBbNode>> = batch.par_iter().filter_map(|node| {
            if state.should_stop() { return None; }

            let ub = state.upper_bound.load();
            if node.lp_objective >= ub - config.absolute_gap { return None; }

            let mut node_model = root_model.clone();
            for (j, &(lb, ub)) in node.bounds.iter().enumerate() {
                if j < node_model.variables.len() {
                    node_model.variables[j].lower = lb;
                    node_model.variables[j].upper = ub;
                }
            }

            let node_lp = match SimplexSolver::solve(&node_model) {
                Ok(sol) => sol,
                Err(_) => return None,
            };

            if matches!(node_lp.status, SolutionStatus::Infeasible) { return None; }
            let node_obj = node_lp.objective_value;
            if node_obj >= state.upper_bound.load() - config.absolute_gap { return None; }

            let x = &node_lp.variable_values;

            state.nodes_explored.fetch_add(1, Ordering::Relaxed);

            // Check integrality
            if check_integrality(model, x) {
                if state.upper_bound.try_update(node_obj) {
                    *state.best_solution.lock().unwrap() = Some(x.to_vec());
                }
                return Some(Vec::new());
            }

            // Heuristics
            if config.enable_heuristics && total_nodes % 20 == 0 {
                if let Some(ref incumbent) = *state.best_solution.lock().unwrap() {
                    if let Some(heur) = rins_heuristic(&node_model, x, incumbent, 1e-4) {
                        state.upper_bound.try_update(heur.objective);
                        *state.best_solution.lock().unwrap() = Some(heur.solution);
                    }
                }
            }

            // Branch
            if let Some(branch_var) = select_branching_variable(model, x) {
                let frac_val = x[branch_var];
                let (current_lb, current_ub) = node.bounds[branch_var];
                let mut children = Vec::new();

                let left_upper = frac_val.floor();
                if left_upper >= current_lb - 1e-8 {
                    let mut left_bounds = node.bounds.clone();
                    left_bounds[branch_var].1 = left_upper.min(current_ub);
                    children.push(ParBbNode { bounds: left_bounds, lp_objective: node_obj, depth: node.depth + 1 });
                }

                let right_lower = frac_val.ceil();
                if right_lower <= current_ub + 1e-8 {
                    let mut right_bounds = node.bounds.clone();
                    right_bounds[branch_var].0 = right_lower.max(current_lb);
                    children.push(ParBbNode { bounds: right_bounds, lp_objective: node_obj, depth: node.depth + 1 });
                }

                Some(children)
            } else {
                Some(Vec::new())
            }
        }).collect();

        for children in results {
            for child in children {
                frontier.push(child);
            }
            total_nodes += 1;
        }
    }

    let elapsed = start.elapsed();
    let final_ub = state.upper_bound.load();
    let final_sol = state.best_solution.lock().unwrap().clone();
    let nodes_explored = state.nodes_explored.load(Ordering::Relaxed);

    let (status, objective, values) = if let Some(sol) = final_sol {
        (SolutionStatus::Optimal, final_ub, sol)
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

fn check_integrality(model: &Model, x: &[f64]) -> bool {
    for (j, var) in model.variables.iter().enumerate() {
        if var.is_integer() && j < x.len() {
            let dist = (x[j] - x[j].round()).abs();
            if dist > 1e-5 { return false; }
        }
    }
    true
}

fn select_branching_variable(model: &Model, x: &[f64]) -> Option<usize> {
    let mut best_var = None;
    let mut best_dist = 0.0f64;
    for (j, var) in model.variables.iter().enumerate() {
        if var.is_integer() && j < x.len() {
            let frac = x[j] - x[j].floor();
            let dist = frac.min(1.0 - frac);
            if dist > 1e-4 && dist > best_dist {
                best_dist = dist;
                best_var = Some(j);
            }
        }
    }
    best_var
}
