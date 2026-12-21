use crate::linalg::error::LinalgError;
use crate::linalg::vector::Vector;

/// a 2 dimensional matrix of `f64` values stored in a flat, row-major `Vec<f64>`
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Matrix {
    /// Creates a new `Matrix` from a flat row-major `Vec<f64>`.
    ///
    /// Returns `Err(LinalgError::DimensionMismatch)` if `data.len() != rows * cols`
    pub fn new(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self, LinalgError> {
        let expected = rows * cols;
        if data.len() != expected {
            return Err(LinalgError::DimensionMismatch {
                expected,
                got: data.len(),
            });
        }

        Ok(Self { rows, cols, data })
    }

    /// create a row * col matrix filled with 0.0s
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Returns `(rows, cols)`
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }


    /// Safely reads the element at `(row, col)`.
    ///
    /// Returns `Option<f64>`—Rust's safe alternative to `null`:
    /// - `Some(value)` if `(row, col)` is in bounds.
    /// - `None` if either index is out of bounds.
    pub fn get(&self, row: usize, col: usize) -> Option<f64> {
        if row < self.rows && col < self.cols {
            Some(self.data[row * self.cols + col])
        } else {
            None
        }
    }

    /// Mutates the element at `(row, col)` in place.
    ///
    /// Notice `&mut self`: the caller must declare `let mut m = ...` to call this.
    /// Returns `true` if updated, or `false` if `(row, col)` is out of bounds.
    pub fn set(&mut self, row: usize, col: usize, value: f64) -> bool {
        if row < self.rows && col < self.cols {
            self.data[row * self.cols + col] = value;
            true
        } else {
            false
        }
    }

    /// flip a rows × cols matrix into a cols × rows matrix
    /// so that element (r, c) in the original moves to (c, r) in the result
    pub fn transpose(&self) -> Self {
        let mut result = Matrix::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                // move element (r, c) from self into (c, r) of result
                let val = self.data[r * self.cols + c];
                result.data[c * self.rows + r] = val;
            }
        }
        result
    }

    /// Multiplies this `rows x cols` matrix by a length-`cols` vector (`X * v`).
    ///
    /// Returns a length-`rows` `Vector`, or `Err(LinalgError::DimensionMismatch)`
    /// if `self.cols != v.len()`.
    pub fn mat_vec_mul(&self, v: &Vector) -> Result<Vector, LinalgError> {
        if self.cols != v.len() {
            return Err(LinalgError::DimensionMismatch {
                expected: self.cols,
                got: v.len(),
            });
        }

        let v_data = v.as_slice();
        let mut result = vec![0.0; self.rows];

        for row in 0..self.rows {
            let mut sum = 0.0;
            for col in 0..self.cols {
                sum += self.data[row * self.cols + col] * v_data[col];
            }
            result[row] = sum;
        }

        Ok(Vector::new(result))

    }

    /// Multiplies this `m x k` matrix by a `k x n` matrix, producing an `m x n` matrix.
    ///
    /// Returns `Err(LinalgError::ShapeMismatch)` if `self.cols != other.rows`.
    pub fn mat_mul(&self, other: &Matrix) -> Result<Matrix, LinalgError> {
        if self.cols != other.rows {
            return Err(LinalgError::ShapeMismatch {
                left: self.shape(),
                right: other.shape(),
            });
        }

        let mut result = Matrix::zeros(self.rows, other.cols);

        for row in 0..self.rows {
            for col in 0..other.cols {
                let mut sum = 0.0;
                for k in 0..self.cols {
                    sum += self.data[row * self.cols + k] * other.data[k * other.cols + col];
                }
                result.data[row * other.cols + col] = sum;
            }
        }
        
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_and_get() {
        // .unwrap() extracts the `Matrix` from `Ok(...)` (panics if `Err`—great in tests).
        let m = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(m.shape(), (2, 3));
        assert_eq!(m.get(0, 2), Some(3.0));
        assert_eq!(m.get(1, 0), Some(4.0));
        assert_eq!(m.get(2, 0), None); // out of bounds
    }

    #[test]
    fn test_new_dimension_mismatch() {
        let res = Matrix::new(2, 3, vec![1.0, 2.0, 3.0]);
        assert_eq!(
            res,
            Err(LinalgError::DimensionMismatch {
                expected: 6,
                got: 3
            })
        );
    }

    #[test]
    fn test_set() {
        let mut m = Matrix::zeros(2, 2);
        assert!(m.set(1, 0, 9.5));
        assert_eq!(m.get(1, 0), Some(9.5));
        assert!(!m.set(5, 5, 1.0)); // out of bounds
    }

    #[test]
    fn test_transpose() {
        // 2x3 matrix:
        // [1.0, 2.0, 3.0]
        // [4.0, 5.0, 6.0]
        let m = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();

        // Expected 3x2 transpose:
        // [1.0, 4.0]
        // [2.0, 5.0]
        // [3.0, 6.0]
        let expected = Matrix::new(3, 2, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]).unwrap();

        let t = m.transpose();
        assert_eq!(t.shape(), (3, 2));
        assert_eq!(t, expected);
        assert_eq!(t.transpose(), m); // transposing twice returns the original
    }

    #[test]
    fn test_mat_vec_mul() {
        // [1, 2, 3]   [1]   [1*1 + 2*0 + 3*2]   [ 7]
        // [4, 5, 6] * [0] = [4*1 + 5*0 + 6*2] = [16]
        //             [2]
        let m = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let v = Vector::new(vec![1.0, 0.0, 2.0]);
        assert_eq!(m.mat_vec_mul(&v), Ok(Vector::new(vec![7.0, 16.0])));
    }

    #[test]
    fn test_mat_vec_mul_mismatch() {
        let m = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let v = Vector::new(vec![1.0, 2.0]);
        assert_eq!(
            m.mat_vec_mul(&v),
            Err(LinalgError::DimensionMismatch {
                expected: 3,
                got: 2
            })
        );
    }

    #[test]
    fn test_mat_mul() {
        // [1, 2, 3]   [ 7,  8]   [ 58,  64]
        // [4, 5, 6] * [ 9, 10] = [139, 154]
        //             [11, 12]
        let a = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b = Matrix::new(3, 2, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();
        let expected = Matrix::new(2, 2, vec![58.0, 64.0, 139.0, 154.0]).unwrap();

        assert_eq!(a.mat_mul(&b), Ok(expected));
    }

    #[test]
    fn test_mat_mul_shape_mismatch() {
        let a = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();

        assert_eq!(
            a.mat_mul(&b),
            Err(LinalgError::ShapeMismatch {
                left: (2, 3),
                right: (2, 3),
            })
        );
    }
}