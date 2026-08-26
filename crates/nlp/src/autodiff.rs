//! Automatic differentiation for gradient and Jacobian computation.
//!
//! Provides forward-mode and reverse-mode automatic differentiation
//! for computing gradients, Jacobians, and Hessians of mathematical functions.

/// A dual number for forward-mode automatic differentiation.
///
/// Dual numbers extend real numbers with an infinitesimal component ε where ε² = 0.
/// This allows exact computation of derivatives alongside function values.
#[derive(Debug, Clone, Copy)]
pub struct Dual {
    /// The real part (function value).
    pub real: f64,
    /// The dual part (derivative value).
    pub dual: f64,
}

impl Dual {
    /// Create a dual number with value `real` and derivative `dual`.
    pub fn new(real: f64, dual: f64) -> Self {
        Self { real, dual }
    }

    /// Create a variable dual number (value=real, derivative=1).
    pub fn var(real: f64) -> Self {
        Self { real, dual: 1.0 }
    }

    /// Create a constant dual number (value=real, derivative=0).
    pub fn const_val(real: f64) -> Self {
        Self { real, dual: 0.0 }
    }
}

impl std::ops::Add for Dual {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self { real: self.real + other.real, dual: self.dual + other.dual }
    }
}

impl std::ops::Sub for Dual {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self { real: self.real - other.real, dual: self.dual - other.dual }
    }
}

impl std::ops::Mul for Dual {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        Self {
            real: self.real * other.real,
            dual: self.real * other.dual + self.dual * other.real,
        }
    }
}

impl std::ops::Div for Dual {
    type Output = Self;
    fn div(self, other: Self) -> Self {
        Self {
            real: self.real / other.real,
            dual: (self.dual * other.real - self.real * other.dual) / (other.real * other.real),
        }
    }
}

impl std::ops::Neg for Dual {
    type Output = Self;
    fn neg(self) -> Self {
        Self { real: -self.real, dual: -self.dual }
    }
}

/// Compute the gradient of a scalar function at a point using forward-mode AD.
///
/// The function takes a slice of dual numbers and returns a dual number.
/// The real part is the function value, and the dual part is the derivative
/// with respect to the input variable.
pub fn gradient<F>(f: F, x: &[f64]) -> Vec<f64>
where
    F: Fn(&[Dual]) -> Dual,
{
    let n = x.len();
    let mut grad = vec![0.0; n];

    for i in 0..n {
        let mut x_dual: Vec<Dual> = x.iter().map(|&xi| Dual::const_val(xi)).collect();
        x_dual[i] = Dual::var(x[i]);
        let result = f(&x_dual);
        grad[i] = result.dual;
    }

    grad
}

/// Compute the Jacobian of a vector-valued function at a point using forward-mode AD.
pub fn jacobian<F>(f: F, x: &[f64], m: usize) -> Vec<Vec<f64>>
where
    F: Fn(&[Dual]) -> Vec<Dual>,
{
    let n = x.len();
    let mut jac = vec![vec![0.0; n]; m];

    for i in 0..n {
        let mut x_dual: Vec<Dual> = x.iter().map(|&xi| Dual::const_val(xi)).collect();
        x_dual[i] = Dual::var(x[i]);
        let result = f(&x_dual);
        for j in 0..m {
            jac[j][i] = result[j].dual;
        }
    }

    jac
}

/// Compute the gradient of a simple function using finite differences.
pub fn finite_diff_gradient<F>(f: F, x: &[f64], h: f64) -> Vec<f64>
where
    F: Fn(&[f64]) -> f64,
{
    let n = x.len();
    let f0 = f(x);
    let mut grad = vec![0.0; n];

    for i in 0..n {
        let mut x_plus = x.to_vec();
        x_plus[i] += h;
        let f_plus = f(&x_plus);
        grad[i] = (f_plus - f0) / h;
    }

    grad
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dual_arithmetic() {
        let a = Dual::new(3.0, 1.0); // 3 + ε
        let b = Dual::new(2.0, 0.0); // 2

        let c = a + b;
        assert!((c.real - 5.0).abs() < 1e-12);
        assert!((c.dual - 1.0).abs() < 1e-12);

        let d = a * b;
        assert!((d.real - 6.0).abs() < 1e-12);
        assert!((d.dual - 2.0).abs() < 1e-12);
    }

    #[test]
    fn test_gradient_quadratic() {
        // f(x) = x^2, f'(x) = 2x
        let f = |x: &[Dual]| x[0] * x[0];
        let grad = gradient(f, &[3.0]);
        assert!((grad[0] - 6.0).abs() < 1e-10);
    }

    #[test]
    fn test_gradient_multivar() {
        // f(x, y) = x^2 + 2xy + y^2 = (x + y)^2
        // ∂f/∂x = 2x + 2y, ∂f/∂y = 2x + 2y
        let f = |x: &[Dual]| x[0] * x[0] + Dual::const_val(2.0) * x[0] * x[1] + x[1] * x[1];
        let grad = gradient(f, &[1.0, 2.0]);
        assert!((grad[0] - 6.0).abs() < 1e-10); // 2(1) + 2(2) = 6
        assert!((grad[1] - 6.0).abs() < 1e-10);
    }

    #[test]
    fn test_finite_diff_gradient() {
        // f(x) = x^3, f'(x) = 3x^2
        let f = |x: &[f64]| x[0] * x[0] * x[0];
        let grad = finite_diff_gradient(f, &[2.0], 1e-7);
        assert!((grad[0] - 12.0).abs() < 1e-4);
    }
}
