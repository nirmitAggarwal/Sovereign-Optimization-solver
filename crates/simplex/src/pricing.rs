//! Pricing strategies for the revised simplex method.
//!
//! Pricing selects the entering variable by computing the reduced cost
//! vector and choosing an eligible non-basic variable.

/// Pricing strategy selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PricingStrategy {
    /// Dantzig's rule: largest-magnitude violating reduced cost.
    Dantzig,
    /// Steepest edge pricing.
    SteepestEdge,
    /// Bland's rule: smallest index with violating reduced cost (anti-cycling).
    Bland,
}

impl Default for PricingStrategy {
    fn default() -> Self {
        Self::Dantzig
    }
}

/// Result of a pricing step.
#[derive(Debug, Clone)]
pub struct PricingResult {
    /// Index of the entering variable.
    pub entering: usize,
    /// Reduced cost of the entering variable.
    pub reduced_cost: f64,
    /// Direction the variable should move: true = increase (from lower bound), false = decrease (from upper bound).
    pub move_up: bool,
}

/// Select entering variable using Dantzig's rule.
///
/// For variable at lower bound: moves up if c_bar < -tol.
/// For variable at upper bound: moves down if c_bar > tol.
pub fn dantzig_pricing(
    reduced_costs: &[f64],
    basic_flags: &[bool],
    x: &[f64],
    var_lower: &[f64],
    var_upper: &[f64],
    tol: f64,
) -> Option<PricingResult> {
    let mut best_idx = None;
    let mut best_violation = 0.0;
    let mut best_move_up = true;
    let mut best_rc = 0.0;

    for j in 0..reduced_costs.len() {
        if basic_flags[j] {
            continue; // Basic variables cannot enter
        }
        if (var_upper[j] - var_lower[j]).abs() < 1e-12 {
            continue; // Fixed variable cannot move
        }

        let rc = reduced_costs[j];
        let val = x[j];
        let at_lb = (val - var_lower[j]).abs() <= 1e-8;
        let at_ub = (val - var_upper[j]).abs() <= 1e-8;

        if at_lb && rc < -tol {
            let viol = -rc;
            if viol > best_violation {
                best_violation = viol;
                best_idx = Some(j);
                best_move_up = true;
                best_rc = rc;
            }
        } else if at_ub && rc > tol {
            let viol = rc;
            if viol > best_violation {
                best_violation = viol;
                best_idx = Some(j);
                best_move_up = false;
                best_rc = rc;
            }
        } else if !at_lb && !at_ub {
            // Free or interior variable: can move in either direction
            if rc < -tol && (-rc) > best_violation {
                best_violation = -rc;
                best_idx = Some(j);
                best_move_up = true;
                best_rc = rc;
            } else if rc > tol && rc > best_violation {
                best_violation = rc;
                best_idx = Some(j);
                best_move_up = false;
                best_rc = rc;
            }
        }
    }

    best_idx.map(|entering| PricingResult {
        entering,
        reduced_cost: best_rc,
        move_up: best_move_up,
    })
}

/// Select entering variable using Bland's rule (smallest index first for anti-cycling).
pub fn bland_pricing(
    reduced_costs: &[f64],
    basic_flags: &[bool],
    x: &[f64],
    var_lower: &[f64],
    var_upper: &[f64],
    tol: f64,
) -> Option<PricingResult> {
    for j in 0..reduced_costs.len() {
        if basic_flags[j] {
            continue;
        }
        if (var_upper[j] - var_lower[j]).abs() < 1e-12 {
            continue;
        }

        let rc = reduced_costs[j];
        let val = x[j];
        let at_lb = (val - var_lower[j]).abs() <= 1e-8;
        let at_ub = (val - var_upper[j]).abs() <= 1e-8;

        if at_lb && rc < -tol {
            return Some(PricingResult { entering: j, reduced_cost: rc, move_up: true });
        } else if at_ub && rc > tol {
            return Some(PricingResult { entering: j, reduced_cost: rc, move_up: false });
        } else if !at_lb && !at_ub {
            if rc < -tol {
                return Some(PricingResult { entering: j, reduced_cost: rc, move_up: true });
            } else if rc > tol {
                return Some(PricingResult { entering: j, reduced_cost: rc, move_up: false });
            }
        }
    }
    None
}

/// Select entering variable using Steepest Edge pricing.
///
/// Evaluates reduced cost scaled by the norm of the simplex direction:
/// score_j = (c_bar_j)^2 / gamma_j where gamma_j = 1 + ||B^{-1} a_j||^2.
pub fn steepest_edge_pricing(
    reduced_costs: &[f64],
    basic_flags: &[bool],
    x: &[f64],
    var_lower: &[f64],
    var_upper: &[f64],
    edge_weights: &[f64],
    tol: f64,
) -> Option<PricingResult> {
    let mut best_idx = None;
    let mut best_score = 0.0;
    let mut best_move_up = true;
    let mut best_rc = 0.0;

    for j in 0..reduced_costs.len() {
        if basic_flags[j] {
            continue;
        }
        if (var_upper[j] - var_lower[j]).abs() < 1e-12 {
            continue;
        }

        let rc = reduced_costs[j];
        let val = x[j];
        let at_lb = (val - var_lower[j]).abs() <= 1e-8;
        let at_ub = (val - var_upper[j]).abs() <= 1e-8;
        let weight = edge_weights.get(j).copied().unwrap_or(1.0).max(1e-4);

        if at_lb && rc < -tol {
            let score = (rc * rc) / weight;
            if score > best_score {
                best_score = score;
                best_idx = Some(j);
                best_move_up = true;
                best_rc = rc;
            }
        } else if at_ub && rc > tol {
            let score = (rc * rc) / weight;
            if score > best_score {
                best_score = score;
                best_idx = Some(j);
                best_move_up = false;
                best_rc = rc;
            }
        } else if !at_lb && !at_ub {
            if rc.abs() > tol {
                let score = (rc * rc) / weight;
                if score > best_score {
                    best_score = score;
                    best_idx = Some(j);
                    best_move_up = rc < 0.0;
                    best_rc = rc;
                }
            }
        }
    }

    best_idx.map(|entering| PricingResult {
        entering,
        reduced_cost: best_rc,
        move_up: best_move_up,
    })
}
