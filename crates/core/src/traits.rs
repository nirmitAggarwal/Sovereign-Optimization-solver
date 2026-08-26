//! Numeric trait for solver arithmetic.

/// Trait abstracting numeric operations used throughout the solver.
///
/// This is intentionally minimal — we default to `f64` everywhere, but the
/// trait allows future experimentation with fixed-point or higher-precision types.
pub trait Numeric:
    Copy
    + PartialOrd
    + PartialEq
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + std::ops::Neg<Output = Self>
    + std::ops::AddAssign
    + std::ops::SubAssign
    + std::ops::MulAssign
    + std::fmt::Debug
    + std::fmt::Display
    + Send
    + Sync
{
    /// Additive identity (0.0).
    fn zero() -> Self;
    /// Multiplicative identity (1.0).
    fn one() -> Self;
    /// Positive infinity.
    fn infinity() -> Self;
    /// Negative infinity.
    fn neg_infinity() -> Self;
    /// Absolute value.
    fn abs(self) -> Self;
    /// Fused multiply-add: self * a + b.
    fn mul_add(self, a: Self, b: Self) -> Self;
    /// Returns true if the value is NaN.
    fn is_nan(self) -> bool;
    /// Returns true if the value is infinite.
    fn is_infinite(self) -> bool;
    /// Returns true if the value is finite.
    fn is_finite(self) -> bool;
    /// Clamp to [low, high].
    fn clamp(self, low: Self, high: Self) -> Self;
    /// Machine epsilon.
    fn epsilon() -> Self;
    /// Square root.
    fn sqrt(self) -> Self;
}

impl Numeric for f64 {
    #[inline]
    fn zero() -> Self { 0.0 }
    #[inline]
    fn one() -> Self { 1.0 }
    #[inline]
    fn infinity() -> Self { f64::INFINITY }
    #[inline]
    fn neg_infinity() -> Self { f64::NEG_INFINITY }
    #[inline]
    fn abs(self) -> Self { f64::abs(self) }
    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self { f64::mul_add(self, a, b) }
    #[inline]
    fn is_nan(self) -> bool { f64::is_nan(self) }
    #[inline]
    fn is_infinite(self) -> bool { f64::is_infinite(self) }
    #[inline]
    fn is_finite(self) -> bool { f64::is_finite(self) }
    #[inline]
    fn clamp(self, low: Self, high: Self) -> Self { f64::clamp(self, low, high) }
    #[inline]
    fn epsilon() -> Self { f64::EPSILON }
    #[inline]
    fn sqrt(self) -> Self { f64::sqrt(self) }
}
