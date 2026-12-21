// `crate::` refers to the root of your own package (`src/lib.rs`),
// similar to an absolute import from the project root in Python or JS.
use crate::linalg::error::LinalgError;

/// A 1-dimensional mathematical vector of 64-bit floating-point numbers (`f64`).
///
/// `f64` is the standard double-precision float—same as Java's `double`,
/// Python's `float`, R's `numeric`, and JavaScript's `number`.
///
/// `#[derive(...)]` auto-generates common traits (interfaces):
/// - `Debug`: enables `{:?}` formatting for debugging and test failures.
/// - `Clone`: enables `.clone()` for making an explicit deep copy of the data.
/// - `PartialEq`: enables `==` and `!=` comparisons between two `Vector`s.
#[derive(Debug, Clone, PartialEq)]
pub struct Vector {
    // `data` has no `pub` keyword, so it is private to this module
    // (like a `private` field in Java).
    // `Vec<f64>` is a heap-allocated, growable array—like Java's `ArrayList<Double>`
    // or a Python `list` restricted to `f64` values.
    data: Vec<f64>,
}

// Rust separates data (`struct`) from behavior (`impl`).
// Everything inside `impl Vector` is a method or constructor attached to `Vector`.
impl Vector {
    /// Creates a new `Vector` from an existing `Vec<f64>`.
    ///
    /// Notice there is no `&self` parameter—this is an "associated function",
    /// equivalent to a `static` factory method in Java (called as `Vector::new(...)`).
    ///
    /// Passing `data: Vec<f64>` (without `&`) *moves* ownership of the `Vec` into
    /// the `Vector` struct with zero copying.
    pub fn new(data: Vec<f64>) -> Self {
        // `Self` is an alias for `Vector` inside `impl Vector`.
        // `Self { data }` is shorthand for `Self { data: data }` (just like JS object shorthand).
        // Notice there is no semicolon: in Rust, the last expression without a semicolon
        // is automatically returned.
        Self { data }
    }

    /// Creates a `Vector` of length `len` filled with `0.0`.
    pub fn zeros(len: usize) -> Self {
        // `vec![value; count]` is a macro (note the `!`) that creates a `Vec`
        // repeating `0.0` `len` times—similar to `[0.0] * len` in Python or `rep(0, len)` in R.
        Self {
            data: vec![0.0; len],
        }
    }

    /// Returns the number of elements in the vector.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if the vector contains no elements.
    /// (Rust's linter, Clippy, recommends always pairing `is_empty()` with `len()`.)
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Computes the dot product of `self` and `other`: sum of `self[i] * other[i]`.
    ///
    /// # Arguments
    /// * `other` - A shared (read-only) reference `&Vector` so the caller keeps ownership.
    ///
    /// # Returns
    /// * `Ok(f64)` containing the dot product if both vectors have the same length.
    /// * `Err(LinalgError::DimensionMismatch)` if their lengths differ.
    pub fn dot(&self, other: &Vector) -> Result<f64, LinalgError> {
        // Guard clause: validate dimensions before doing math.
        if self.len() != other.len() {
            // `return` exits early, wrapping our error variant inside `Err(...)`.
            return Err(LinalgError::DimensionMismatch {
                expected: self.len(),
                got: other.len(),
            });
        }

        // Functional iterator pipeline (zero intermediate arrays allocated—compiled to a tight loop):
        // 1. `.iter()` borrows each `&f64` from `self.data`.
        // 2. `.zip(other.data.iter())` pairs them up as `(&a, &b)`, like Python's `zip()`.
        // 3. `.map(|(a, b)| a * b)` is a closure (like JS `(a, b) => a * b` or Python `lambda`).
        // 4. `.sum()` adds all products into a single `f64`.
        let sum: f64 = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| a * b)
            .sum();

        // Wrap the final value in `Ok(...)` to satisfy the `Result<f64, LinalgError>` return type.
        Ok(sum)
    }
}


// `#[cfg(test)]` tells the compiler to ONLY compile this module when running `cargo test`.
// It is completely stripped out of normal builds, so tests have zero runtime overhead.
#[cfg(test)]
mod tests {
    // `super` refers to the parent module (`vector.rs` above).
    // `use super::*;` imports everything from `vector.rs`—including private items—into `tests`.
    use super::*;

    // `#[test]` marks a function as a unit test (like `@Test` in JUnit).
    #[test]
    fn test_dot_product() {
        // Variables are immutable by default in Rust (like `const` in JS or `final` in Java).
        let a = Vector::new(vec![1.0, 2.0, 3.0]);
        let b = Vector::new(vec![4.0, 5.0, 6.0]);

        // `&b` passes a read-only reference to `b` so `dot` borrows it instead of moving it.
        // Because `dot` returns a `Result`, we compare against `Ok(32.0)`.
        assert_eq!(a.dot(&b), Ok(32.0));
    }

    #[test]
    fn test_dot_dimension_mismatch() {
        let a = Vector::new(vec![1.0, 2.0]);
        let b = Vector::new(vec![1.0, 2.0, 3.0]);

        // Verify that mismatched lengths return the exact error variant we expect.
        assert_eq!(
            a.dot(&b),
            Err(LinalgError::DimensionMismatch {
                expected: 2,
                got: 3
            })
        );
    }
}