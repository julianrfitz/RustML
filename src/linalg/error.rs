/// Represents errors that can occur during linear algebra operations.
///
/// Unlike Java or Python, Rust does not have try/catch exceptions.
/// Instead, functions that can fail return a `Result<T, E>` where `E` is
/// an error type like this enum.
///
/// `#[derive(Debug, PartialEq)]` tells the compiler to auto-generate:
/// - `Debug`: allows printing the error with `{:?}` (like Java's `toString()`).
/// - `PartialEq`: allows comparing errors with `==` and `assert_eq!()` (like Java's `.equals()`)
#[derive(Debug, PartialEq)]
pub enum LinalgError {
    /// Raised when two vectors (or a matrix and vector) have incompatible lengths.
    ///
    /// Unlike Java enums, Rust enum variants can carry structured data (fields).
    /// `usize` is an unsigned integer sized for memory indexing (64-bit on 64-bit CPUs),
    /// which Rust uses for all lengths and array indices.
    DimensionMismatch { expected: usize, got: usize },

    /// Raised when two matrices have incompatible `(rows, cols)` shapes.
    /// `(usize, usize)` is a tuple, just like in Python.
    ShapeMismatch { left: (usize, usize), right: (usize, usize) },

    /// Raised when an operation (like `mean`) receives an empty vector or matrix.
    EmptyInput,
}

