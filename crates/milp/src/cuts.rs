//! Cutting plane generation for branch-and-cut.
//!
//! Implements Gomory fractional cutting planes and cut pool management.
//! Cuts are added to strengthen the LP relaxation of MIP problems.

/// A cutting plane (linear constraint).
#[derive(Debug, Clone)]
pub struct Cut {
    /// Coefficients of the cut (sparse: column_index → coefficient).
    pub coefficients: Vec<(usize, f64)>,
    /// Right-hand side.
    pub rhs: f64,
    /// Cut sense (always <= for Gomory cuts).
    pub sense: CutSense,
    /// Source of the cut (for debugging/logging).
    pub source: CutSource,
    /// Effectiveness score (higher = more useful).
    pub effectiveness: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutSense {
    LessEqual,
    GreaterEqual,
    Equal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutSource {
    Gomory,
    MIR,
    KnapsackCover,
    FlowCover,
    User,
}

/// Cut pool manager — stores and manages generated cuts.
pub struct CutPool {
    /// All cuts in the pool.
    cuts: Vec<Cut>,
    /// Maximum cuts to keep.
    max_cuts: usize,
    /// Minimum effectiveness to keep a cut.
    min_effectiveness: f64,
}

impl CutPool {
    /// Create a new cut pool.
    pub fn new(max_cuts: usize) -> Self {
        Self {
            cuts: Vec::new(),
            max_cuts,
            min_effectiveness: 1e-6,
        }
    }

    /// Add a cut to the pool.
    pub fn add_cut(&mut self, cut: Cut) {
        if cut.effectiveness >= self.min_effectiveness {
            self.cuts.push(cut);
        }

        // If too many cuts, remove least effective
        if self.cuts.len() > self.max_cuts {
            self.cuts.sort_by(|a, b| {
                b.effectiveness.partial_cmp(&a.effectiveness).unwrap()
            });
            self.cuts.truncate(self.max_cuts);
        }
    }

    /// Get all cuts.
    pub fn cuts(&self) -> &[Cut] {
        &self.cuts
    }

    /// Get cuts as triplet entries for adding to the constraint matrix.
    pub fn to_triplets(&self, row_offset: usize) -> Vec<(usize, usize, f64)> {
        let mut triplets = Vec::new();
        for (i, cut) in self.cuts.iter().enumerate() {
            for &(col, coeff) in &cut.coefficients {
                if coeff.abs() > 1e-15 {
                    triplets.push((row_offset + i, col, coeff));
                }
            }
        }
        triplets
    }

    /// Get RHS values for cuts.
    pub fn rhs_values(&self) -> Vec<f64> {
        self.cuts.iter().map(|c| c.rhs).collect()
    }

    /// Number of cuts.
    pub fn len(&self) -> usize {
        self.cuts.len()
    }

    /// Clear all cuts.
    pub fn clear(&mut self) {
        self.cuts.clear();
    }
}

/// Generate Gomory fractional cutting planes from a simplex tableau.
///
/// Given a basic solution where some integer variable x_i has fractional value,
/// generates a cut that cuts off the current fractional solution.
///
/// # Arguments
/// * `tableau_row` - The row of the simplex tableau corresponding to the fractional variable
/// * `frac_var` - Index of the fractional integer variable
/// * `frac_val` - Fractional value of the variable
///
/// # Returns
/// A Gomory cut: sum_j f_j * x_j >= f_0
pub fn gomory_cut(tableau_row: &[(usize, f64)], frac_var: usize, frac_val: f64) -> Cut {
    let f0 = frac_val - frac_val.floor(); // fractional part of RHS

    let mut coefficients = Vec::new();

    for &(col, val) in tableau_row {
        if col == frac_var {
            continue; // Skip the basic variable itself
        }
        let f_j = val - val.floor(); // fractional part of coefficient
        if f_j > 1e-10 {
            coefficients.push((col, -f_j));
        }
    }

    // Cut: -sum f_j * x_j <= -f_0
    // Or equivalently: sum f_j * x_j >= f_0
    let effectiveness = f0 * (1.0 - f0); // Maximum at f0 = 0.5

    Cut {
        coefficients,
        rhs: -f0,
        sense: CutSense::LessEqual,
        source: CutSource::Gomory,
        effectiveness,
    }
}

/// Generate MIR (Mixed Integer Rounding) cuts.
///
/// MIR cuts generalize Gomory cuts for more general integer structures.
///
/// # Arguments
/// * `row_coeffs` - Coefficients of the row
/// * `row_rhs` - Right-hand side
/// * `integer_cols` - Which columns are integer
pub fn mir_cut(
    row_coeffs: &[(usize, f64)],
    row_rhs: f64,
    integer_cols: &[bool],
) -> Option<Cut> {
    // Simple MIR: if the row has the form a^T x <= b where x is integer
    // and b is fractional, generate the cut

    let f0 = row_rhs - row_rhs.floor();
    if f0 < 1e-10 || f0 > 1.0 - 1e-10 {
        return None; // No cut needed
    }

    let mut coefficients = Vec::new();

    for &(col, val) in row_coeffs {
        if !integer_cols.get(col).unwrap_or(&false) {
            // Continuous variable: use scaled coefficient
            let f_j = val - val.floor();
            if f_j > 1e-10 {
                coefficients.push((col, -f_j / f0));
            }
        } else {
            // Integer variable: standard Gomory
            let f_j = val - val.floor();
            if f_j > 1e-10 {
                coefficients.push((col, -f_j));
            }
        }
    }

    let effectiveness = f0 * (1.0 - f0);

    Some(Cut {
        coefficients,
        rhs: -f0,
        sense: CutSense::LessEqual,
        source: CutSource::MIR,
        effectiveness,
    })
}

/// Generate knapsack cover cuts.
///
/// Given a knapsack constraint sum(a_i * x_i) <= b where x_i are binary,
/// find a minimal cover and generate a cut.
pub fn knapsack_cover_cut(
    coeffs: &[(usize, f64)],
    rhs: f64,
) -> Option<Cut> {
    if coeffs.is_empty() {
        return None;
    }

    // Simple cover: find subset where sum of coeffs > rhs
    // For now, use a greedy approach
    let mut sorted: Vec<(usize, f64)> = coeffs.to_vec();
    sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    let mut cover_sum = 0.0;
    let mut cover = Vec::new();

    for &(col, val) in &sorted {
        cover_sum += val;
        cover.push((col, val));
        if cover_sum > rhs {
            break;
        }
    }

    if cover_sum <= rhs {
        return None; // No cover found
    }

    // Cover cut: sum_{i in cover} x_i <= |cover| - 1
    let coefficients: Vec<(usize, f64)> = cover.iter().map(|&(col, _)| (col, 1.0)).collect();
    let rhs_val = (cover.len() as f64) - 1.0;

    Some(Cut {
        coefficients,
        rhs: rhs_val,
        sense: CutSense::LessEqual,
        source: CutSource::KnapsackCover,
        effectiveness: 0.5, // Default effectiveness
    })
}

/// Check if a cut separates the current solution (i.e., cuts it off).
pub fn cut_separates(cut: &Cut, solution: &[f64], tol: f64) -> bool {
    let mut lhs = 0.0;
    for &(col, coeff) in &cut.coefficients {
        if col < solution.len() {
            lhs += coeff * solution[col];
        }
    }

    match cut.sense {
        CutSense::LessEqual => lhs > cut.rhs + tol,
        CutSense::GreaterEqual => lhs < cut.rhs - tol,
        CutSense::Equal => (lhs - cut.rhs).abs() > tol,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gomory_cut() {
        // Fractional solution: x1 = 0.3 (should be integer)
        let tableau_row = vec![(0, 1.0), (1, 0.6), (2, 0.4)];
        let cut = gomory_cut(&tableau_row, 0, 2.3);

        // f0 = 0.3, f_1 = 0.6, f_2 = 0.4
        assert!((cut.rhs - (-0.3)).abs() < 1e-10);
        assert!(cut.coefficients.len() > 0);
        assert!(cut.effectiveness > 0.0);
    }

    #[test]
    fn test_cut_separates() {
        let cut = Cut {
            coefficients: vec![(0, 1.0), (1, 1.0)],
            rhs: 2.0,
            sense: CutSense::LessEqual,
            source: CutSource::Gomory,
            effectiveness: 0.5,
        };

        // x = [1, 1] → lhs = 2, not separated
        assert!(!cut_separates(&cut, &[1.0, 1.0], 1e-10));

        // x = [2, 1] → lhs = 3, separated
        assert!(cut_separates(&cut, &[2.0, 1.0], 1e-10));
    }

    #[test]
    fn test_knapsack_cover() {
        // x1 + 2*x2 + 3*x3 <= 4
        let coeffs = vec![(0, 1.0), (1, 2.0), (2, 3.0)];
        let cut = knapsack_cover_cut(&coeffs, 4.0);

        assert!(cut.is_some());
        let cut = cut.unwrap();
        // Cover: {x2, x3} with sum=5 > 4, so x2 + x3 <= 1
        assert_eq!(cut.coefficients.len(), 2);
        assert!((cut.rhs - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_cut_pool() {
        let mut pool = CutPool::new(10);

        pool.add_cut(Cut {
            coefficients: vec![(0, 1.0)],
            rhs: 1.0,
            sense: CutSense::LessEqual,
            source: CutSource::Gomory,
            effectiveness: 0.5,
        });

        assert_eq!(pool.len(), 1);
        assert_eq!(pool.cuts()[0].source, CutSource::Gomory);
    }
}
